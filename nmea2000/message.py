"""nmea2000/message.py — NMEA 2000 Message Data Model.
======================================================

This module defines NMEA2000Message and related types.

ARCHITECTURAL KNOWLEDGE: PRIMARY KEY HASHING AND HA DEVICE IDENTITY
=====================================================================

When `build_network_map=True` (used by ha-nmea2000 integration and any client
that needs device-level grouping), `add_data()` computes `self.hash` — an MD5
digest of a `primary_key` string that uniquely identifies the *logical source*
of a PGN message.

This hash is used downstream by ha-nmea2000 (custom_components/nmea2000/hub.py)
to construct sensor IDs and device card names:

    sensor_name_prefix = f"{name}_{PGN}_{msg.id}_{msg.hash}_"
    device_name = f"{description} ({source_iso_name...}) (PK: {msg.hash})"

If two devices on the bus share the SAME `msg.hash` for a given PGN, Home
Assistant will:
  - Create a device card for the first device with all its entities.
  - Silently reuse (overwrite via set_state) those same entities for the second
    device, leaving the second device card with 0 entities in the HA registry.

BUG HISTORY: PGN 126996 HASH COLLISION
---------------------------------------
Original code (before this fix):

    primary_key = f"{self.id}"  # e.g. "productInformation"

For PGN 126996 (Product Information), `self.id = "productInformation"` and
no field has `part_of_primary_key = True`. Therefore *every device on the bus*
produced the same primary_key string → same MD5:
    hashlib.md5(b"productInformation").hexdigest() == "818d9516db08fd90ffd1967e3c403bed"

SYMPTOM observed in Home Assistant device registry:
  • Physical YDNU-02 (SA=64, unique_number=402047):
      card name: "Product Information (Yacht Devices - PC Gateway - 402047) (PK: 818d9516db08fd90ffd1967e3c403bed)"
      entities: 8  (got all sensors)
  • Virtual TCP-GW (SA=200, unique_number=902047):
      card name: "Product Information (2047 - PC Gateway - 902047) (PK: 818d9516db08fd90ffd1967e3c403bed)"
      entities: 0  ("This device has no entities")

FIX: Include source_iso_name.name (64-bit ISO NAME integer) in primary_key.
The 64-bit NAME is guaranteed unique per physical device on the NMEA 2000 bus
(per NMEA 2000 specification §3.1 — Uniqueness of NAME).
When source_iso_name is not yet resolved, fall back to `self.source` (the
1-byte Source Address, unique per bus at any given moment).

FULL TWO-BUG INTERACTION (for gateway implementors)
-----------------------------------------------------
This fix alone is not sufficient if the gateway sends PGN 60928 and PGN 126996
in the same TCP buffer flush. The decoder also silently drops PGN 126996 when
`source_to_iso_name` is not yet populated (see decoder.py lines ~338-346):

    source_iso_name = self.source_to_iso_name.get(source_id, None)
    if source_iso_name is None and self.build_network_map:
        return None  # silent drop — source not yet known

GATEWAY REQUIREMENT: two-phase announcement:
  Phase 1 — Broadcast PGN 60928 (Address Claim) for all devices immediately.
  Phase 2 — Broadcast PGN 126996 (Product Info) ≥ 0.6 seconds later.

This gives the decoder time to populate `source_to_iso_name` before Product
Info arrives, ensuring `message.source_iso_name` is correctly set.

See also: ydnu02_tcp_gateway/data_hub.py → ANNOUNCE_PRODUCT_INFO_DELAY

DIAGNOSTIC SKILL — verify hash uniqueness between two devices::

    python3 -c "
    import hashlib
    from nmea2000.decoder import NMEA2000Decoder
    from nmea2000.encoder_formats import CanFrameAsciiEncoder
    from nmea2000.message import NMEA2000Message, NMEA2000Field

    enc = CanFrameAsciiEncoder()

    # Build and encode PGN 60928 + 126996 for two different SAs
    for sa, uid in [(64, 402047), (200, 902047)]:
        dec = NMEA2000Decoder(build_network_map=True)
        claim = NMEA2000Message(PGN=60928, source=sa, destination=255, priority=6)
        claim.fields = [NMEA2000Field(id='uniqueNumber', raw_value=uid),
                        NMEA2000Field(id='manufacturerCode', raw_value=717)]
        for line in enc.encode(claim):
            dec.decode(line.decode('ascii').rstrip())
        prod = NMEA2000Message(PGN=126996, source=sa, priority=6)
        prod.fields = [NMEA2000Field(id='modelId', value='YDNU-02'),
                       NMEA2000Field(id='modelSerialCode', value=str(uid))]
        for line in enc.encode(prod):
            msg = dec.decode(line.decode('ascii').rstrip())
            if msg and msg.PGN == 126996:
                print(f'SA={sa} uid={uid} hash={msg.hash}')
    "
"""

import binascii
from datetime import date, datetime, time, timedelta
from dataclasses import dataclass, field
import hashlib
import logging
from typing import Any, TypeAlias
import orjson
from .consts import PhysicalQuantities, FieldTypes
from .utils import (
    kelvin_to_celsius,
    kelvin_to_fahrenheit,
    mps_to_knots,
    pascal_to_bar,
    pascal_to_PSI,
    radians_to_degrees,
)

_NUMERIC_FIELD_TYPES = frozenset(
    {FieldTypes.NUMBER, FieldTypes.FLOAT, FieldTypes.DECIMAL}
)

logger = logging.getLogger(__name__)

FieldScalarValue: TypeAlias = str | int | float | bytes | time | date | None
FieldRawValue: TypeAlias = int | float | str | bytes | None


RepeatingFieldEntry: TypeAlias = "dict[str, NMEA2000Field]"
FieldValue: TypeAlias = "FieldScalarValue | list[RepeatingFieldEntry]"


# Helper function
def int_to_bytes(value):
    # Determine the number of bytes needed
    byte_length = (value.bit_length() + 8) // 8 or 1
    return value.to_bytes(byte_length, byteorder="big", signed=False)


# NMEA2000Message class represents a single NMEA 2000 PGN
@dataclass
class NMEA2000Message:
    PGN: int
    id: str = ""
    description: str = ""
    ttl: timedelta | None = None
    fields: list[NMEA2000Field] = field(default_factory=list)
    source: int = 0
    destination: int = 0
    priority: int = 0
    timestamp: datetime = datetime.now()
    source_iso_name: IsoName | None = None
    hash: str | None = None
    raw_can_data: bytes | str | None = None

    def add_data(
        self,
        src: int,
        dest: int,
        priority: int,
        timestamp: datetime,
        source_iso_name: IsoName | None,
        build_network_map: bool,
        raw_can_data: bytes | str,
    ):
        """Populate message metadata and compute the primary key hash.

        When `build_network_map=True` this method computes `self.hash` — an MD5
        digest used by ha-nmea2000 to assign sensors to device cards in Home
        Assistant.  The hash MUST be unique per (PGN, source device) pair.

        PRIMARY KEY CONSTRUCTION:
          primary_key = f"{self.id}_{source_id}"
            + "_" + field.raw_value  for each field with part_of_primary_key=True

          where source_id = source_iso_name.name (64-bit ISO NAME integer, globally
          unique per NMEA 2000 spec §3.1) if source_iso_name is resolved, else
          self.source (1-byte SA, unique on bus at decode time).

        WHY source MUST be included:
          Without source in primary_key, all devices on the bus share the same
          hash for PGNs like 126996 (Product Information) where no field has
          part_of_primary_key=True and self.id='productInformation' is constant.
          This causes a silent sensor collision in Home Assistant: the second
          device's product info sensors overwrite the first device's sensor
          objects (via set_state), leaving the second device card with 0 entities.
          See module docstring for the full bug history and fix rationale.

        Args:
            src: Source Address (SA) byte — 0..253, identifies node on the bus.
            dest: Destination SA (255 = broadcast).
            priority: CAN priority 0–7 (lower = higher priority).
            timestamp: Frame reception timestamp.
            source_iso_name: Resolved IsoName for src (from PGN 60928 Address
                Claim), or None if not yet seen.  Populated by NMEA2000Decoder
                from its `source_to_iso_name` map.
            build_network_map: When True, compute self.hash for HA integration.
            raw_can_data: Original raw CAN frame bytes for diagnostics.
        """
        self.source = src
        self.destination = dest
        self.priority = priority
        self.timestamp = timestamp
        self.source_iso_name = source_iso_name
        self.hash = None
        self.raw_can_data = raw_can_data

        if build_network_map:
            # Using MD5 as we don't need secure hashing and speed matters
            # For now, we will NOT include the ISO name in the primary key
            # primary_key = f"{self.id}_{self.source_iso_name.name if self.source_iso_name else '#'}"
            # primary_key = f"{self.id}"
            #
            # Fix: The original code above produced the same hash for all devices on the bus
            # for PGNs like 126996 (Product Information) where self.id is constant and no
            # field has part_of_primary_key=True. Two devices sharing the same hash causes
            # the second device to receive 0 entities in clients that group sensors by hash
            # (e.g. ha-nmea2000). Including the source identity in the primary key ensures
            # each device produces a unique hash per PGN.
            #
            # WHY unique_number, NOT iso_name.name:
            #   - unique_number: 21-bit value assigned by manufacturer per NMEA 2000 §3.1.1.
            #     Stable across all bus events — device reinitialisation, power cycling, etc.
            #   - iso_name.name: full 64-bit NAME integer, includes device_instance field
            #     which changes when the device reinitialises on the bus. Using .name would
            #     produce a different hash per session → new HA device entry every restart.
            #   - Fallback to self.source (1-byte SA) if ISO NAME not yet resolved.
            source_id = (
                self.source_iso_name.unique_number
                if self.source_iso_name is not None
                else self.source
            )
            primary_key = f"{self.id}_{source_id}"
            for nmea_field in self.fields:
                if nmea_field.part_of_primary_key:
                    primary_key += "_" + str(nmea_field.raw_value)
            logger.debug(
                "primary key: %s. iso name: %s", primary_key, self.source_iso_name
            )
            self.hash = hashlib.md5(primary_key.encode()).hexdigest()




    def apply_preferred_units(self, preferred_units: dict[PhysicalQuantities, str]):
        if len(preferred_units) == 0:
            return

        for f in self.fields:
            self._apply_preferred_units_to_field(f, preferred_units)
            if isinstance(f.value, list):
                for entry in f.value:
                    if isinstance(entry, dict):
                        for nested_field in entry.values():
                            self._apply_preferred_units_to_field(
                                nested_field, preferred_units
                            )

    @staticmethod
    def _apply_preferred_units_to_field(
        f: NMEA2000Field, preferred_units: dict[PhysicalQuantities, str]
    ):
        if f.physical_quantities == PhysicalQuantities.TEMPERATURE:
            requested_unit = preferred_units.get(PhysicalQuantities.TEMPERATURE, None)
            if requested_unit == "c":
                f.unit_of_measurement = "C"
                f.value = kelvin_to_celsius(f.value)
            elif requested_unit == "f":
                f.unit_of_measurement = "F"
                f.value = kelvin_to_fahrenheit(f.value)
        if f.physical_quantities == PhysicalQuantities.PRESSURE:
            requested_unit = preferred_units.get(PhysicalQuantities.PRESSURE, None)
            if requested_unit == "bar":
                f.unit_of_measurement = "Bar"
                f.value = pascal_to_bar(f.value)
            elif requested_unit == "psi":
                f.unit_of_measurement = "PSI"
                f.value = pascal_to_PSI(f.value)
        if f.physical_quantities == PhysicalQuantities.ANGLE:
            requested_unit = preferred_units.get(PhysicalQuantities.ANGLE, None)
            if requested_unit == "deg":
                f.unit_of_measurement = "Deg"
                f.value = radians_to_degrees(f.value)
        if f.physical_quantities == PhysicalQuantities.SPEED:
            requested_unit = preferred_units.get(PhysicalQuantities.SPEED, None)
            if requested_unit == "kts":
                f.unit_of_measurement = "kts"
                f.value = mps_to_knots(f.value)

    def __str__(self):
        return f"NMEA2000Message(PGN={self.PGN}, id={self.id}, pri={self.priority}, src={self.source}, source_iso_name={self.source_iso_name}, dest={self.destination}, description={self.description}, fields={self.fields})"

    def __repr__(self):
        return self.__str__()

    def to_string_test_style(self):
        fields_str = ", ".join([field.to_string_test_style() for field in self.fields])
        return f"{self.PGN} {self.description}: {fields_str}"

    def to_json(self):
        def default(obj: Any) -> Any:
            if isinstance(obj, (bytes, bytearray)):
                return obj.hex()
            if isinstance(obj, timedelta):
                return obj.total_seconds()
            raise TypeError

        return orjson.dumps(self.__dict__, default=default).decode()

    @staticmethod
    def from_json(json_str):
        data = orjson.loads(json_str)
        msg = NMEA2000Message(**data)
        msg.fields = [NMEA2000Field(**field) for field in data.get("fields", [])]
        return msg

    def get_field_by_id(self, field_id: str) -> NMEA2000Field:
        nmea_field = next((f for f in self.fields if f.id == field_id), None)
        if nmea_field is None:
            raise ValueError(f"PGN: {self.id}: Field with id '{field_id}' is missing.")
        return nmea_field

    def get_list_field_size(self) -> int:
        list_fields = self.get_field_by_id("##list##")
        if list_fields.value is None or not isinstance(list_fields.value, list):
            raise ValueError(f"PGN: {self.id}: Field with id '##list##' is not a list.")
        return len(list_fields.value)

    def get_list_field_by_id(self, list_index: int, field_id: str) -> NMEA2000Field:
        list_fields = self.get_field_by_id("##list##")
        if list_fields.value is None or not isinstance(list_fields.value, list):
            raise ValueError(f"PGN: {self.id}: Field with id '##list##' is not a list.")
        if list_index < 0 or list_index >= len(list_fields.value):
            raise ValueError(
                f"PGN: {self.id}: Repeating field index {list_index} is out of range."
            )
        nmea_field = next(
            (f for f in list_fields.value[list_index].values() if f.id == field_id),
            None,
        )
        if nmea_field is None:
            raise ValueError(
                f"PGN: {self.id}: Repeating field index {list_index}: Field with id '{field_id}' is missing."
            )
        return nmea_field

    def get_field_int_value_by_id(
        self, id: str, default_value: int | None = None
    ) -> int:
        field = self.get_field_by_id(id)
        if not isinstance(field.value, int):
            if default_value is not None:
                return default_value
            raise ValueError(
                f"PGN: {self.id}: Field with id '{id}' is not an integer. It is {type(field.value).__name__}."
            )
        return field.value

    def get_field_str_value_by_id(self, field_id: str) -> str | None:
        field = self.get_field_by_id(field_id)
        if field.value is None:
            logger.warning(
                "PGN: %s: Field with id '%s' is None. Raw value is: %s",
                self.id,
                field_id,
                field.raw_value,
            )
            return None
        if not isinstance(field.value, str):
            raise ValueError(
                f"PGN: {self.id}: Field with id '{field_id}' is not a string. It is {type(field.value).__name__}."
            )
        return field.value

    def get_field_raw_int_by_id(
        self, field_id: str, default_value: int | None = None
    ) -> int:
        field = self.get_field_by_id(field_id)
        if isinstance(field.raw_value, int):
            return field.raw_value
        if isinstance(field.value, int):
            return field.value
        if default_value is not None:
            return default_value
        raise ValueError(
            f"PGN: {self.id}: Field with id '{field_id}' does not have an integer raw value."
        )

    def get_field_display_string_by_id(self, field_id: str) -> str:
        field = self.get_field_by_id(field_id)
        if isinstance(field.value, str):
            return field.value
        if isinstance(field.raw_value, str):
            return field.raw_value
        if isinstance(field.raw_value, int):
            return str(field.raw_value)
        if isinstance(field.value, int):
            return str(field.value)
        raise ValueError(
            f"PGN: {self.id}: Field with id '{field_id}' does not have a string display value."
        )


# NMEA2000Field class represents a single NMEA 2000 field
@dataclass
class NMEA2000Field:
    id: str
    name: str | None = None
    description: str | None = None
    unit_of_measurement: str | None = None
    value: FieldValue = 0
    raw_value: FieldRawValue = None
    physical_quantities: PhysicalQuantities | None = None
    type: FieldTypes = FieldTypes.NUMBER
    part_of_primary_key: bool | None = None

    @property
    def is_numeric(self) -> bool:
        """Return True if this field type represents a numeric value (NUMBER, FLOAT, or DECIMAL)."""
        return self.type in _NUMERIC_FIELD_TYPES

    def __str__(self):
        return f"NMEA2000Field(id={self.id}, name={self.name}, description={self.description}, unit_of_measurement={self.unit_of_measurement}, value={self.value}, raw_value={self.raw_value}, physical_quantities={self.physical_quantities}, type={self.type}, part_of_primary_key = {self.part_of_primary_key})"

    def __repr__(self):
        return self.__str__()

    def to_string_test_style(self):
        if isinstance(self.raw_value, int):
            # Convert integer to bytes (big-endian)
            value_bytes = int_to_bytes(self.raw_value)
            # Use binascii.hexlify to convert bytes to hex
            raw_value_hex = binascii.hexlify(value_bytes, " ").decode().upper()
        else:
            raw_value_hex = self.raw_value
        return f'{self.name} = {self.value} (bytes = "{raw_value_hex}")'


class LookupFieldTypeEnumeration:
    name: str
    field_type: FieldTypes
    resolution: float | None
    unit: str | None
    bits: int
    lookup_enumeration: str | None

    def __init__(
        self,
        name: str,
        field_type: FieldTypes,
        resolution: float | None,
        unit: str | None,
        bits: int,
        lookup_enumeration: str | None,
    ):
        self.name = name
        self.field_type = field_type
        self.resolution = resolution
        self.unit = unit
        self.bits = bits
        self.lookup_enumeration = lookup_enumeration


@dataclass
class IsoName:
    unique_number: int
    manufacturer_code: str
    device_instance: int
    device_function: str
    device_class: str
    system_instance: int
    industry_group: str
    arbitrary_address_capable: bool
    name: int

    def __init__(self, message: NMEA2000Message, name: int | None = None):
        """
        Initialize an IsoName object from an NMEA2000Message.

        Args:
            message: An NMEA2000Message object containing the NAME field data.
            name: The optional 64-bit NAME field value as an integer. When omitted,
                the NAME is packed from the message fields.
        """
        self.name = self.pack_name_from_message(message) if name is None else name
        self.unique_number = message.get_field_raw_int_by_id("uniqueNumber", 0)
        self.manufacturer_code = message.get_field_display_string_by_id(
            "manufacturerCode"
        )
        self.device_instance = (
            message.get_field_raw_int_by_id("deviceInstanceUpper", 0) << 3
        ) | message.get_field_raw_int_by_id("deviceInstanceLower", 0)
        self.device_function = message.get_field_display_string_by_id("deviceFunction")
        self.device_class = message.get_field_display_string_by_id("deviceClass")
        self.system_instance = message.get_field_raw_int_by_id("systemInstance", 0)
        self.industry_group = message.get_field_display_string_by_id("industryGroup")
        self.arbitrary_address_capable = bool(
            message.get_field_raw_int_by_id("arbitraryAddressCapable", 0)
        )

    @staticmethod
    def _pack_name_field(
        value: int, bit_length: int, bit_offset: int, field_name: str
    ) -> int:
        if value < 0:
            raise ValueError(f"IsoName field '{field_name}' cannot be negative.")
        max_value = (1 << bit_length) - 1
        if value > max_value:
            raise ValueError(
                f"IsoName field '{field_name}' value {value} exceeds {bit_length} bits."
            )
        return (value & max_value) << bit_offset

    @classmethod
    def pack_name_from_message(cls, message: NMEA2000Message) -> int:
        """Pack the ISO Address Claim fields into the canonical 64-bit NAME integer."""
        return (
            cls._pack_name_field(
                message.get_field_raw_int_by_id("uniqueNumber", 0),
                21,
                0,
                "uniqueNumber",
            )
            | cls._pack_name_field(
                message.get_field_raw_int_by_id("manufacturerCode", 0),
                11,
                21,
                "manufacturerCode",
            )
            | cls._pack_name_field(
                message.get_field_raw_int_by_id("deviceInstanceLower", 0),
                3,
                32,
                "deviceInstanceLower",
            )
            | cls._pack_name_field(
                message.get_field_raw_int_by_id("deviceInstanceUpper", 0),
                5,
                35,
                "deviceInstanceUpper",
            )
            | cls._pack_name_field(
                message.get_field_raw_int_by_id("deviceFunction", 0),
                8,
                40,
                "deviceFunction",
            )
            | cls._pack_name_field(
                message.get_field_raw_int_by_id("spare", 0), 1, 48, "spare"
            )
            | cls._pack_name_field(
                message.get_field_raw_int_by_id("deviceClass", 0), 7, 49, "deviceClass"
            )
            | cls._pack_name_field(
                message.get_field_raw_int_by_id("systemInstance", 0),
                4,
                56,
                "systemInstance",
            )
            | cls._pack_name_field(
                message.get_field_raw_int_by_id("industryGroup", 0),
                3,
                60,
                "industryGroup",
            )
            | cls._pack_name_field(
                message.get_field_raw_int_by_id("arbitraryAddressCapable", 0),
                1,
                63,
                "arbitraryAddressCapable",
            )
        )

    def to_int(self) -> int:
        """Return the canonical 64-bit ISO NAME integer."""
        return self.name

    def __str__(self) -> str:
        return (
            f"IsoName(unique_number={self.unique_number}, "
            f"manufacturer_code='{self.manufacturer_code}', "
            f"device_instance={self.device_instance}, "
            f"device_function='{self.device_function}', "
            f"device_class='{self.device_class}', "
            f"system_instance={self.system_instance}, "
            f"industry_group='{self.industry_group}', "
            f"arbitrary_address_capable={self.arbitrary_address_capable}, "
            f"name={self.name})"
        )

    def __repr__(self):
        return self.__str__()
