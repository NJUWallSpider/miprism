import hashlib
import json

import rfc8785
from pydantic import BaseModel

from miprism.protocol.models import SAFE_INT, Configuration, ConfigurationBody, Run

MAX_DEPTH = 32


def wire_data(model: BaseModel) -> dict:
    if isinstance(model, Run) and "missing_reasons" not in model.model_fields_set:
        return model.model_dump(mode="json", exclude={"missing_reasons"})
    return model.model_dump(mode="json", by_alias=True)


def canonical(value: object) -> bytes:
    return rfc8785.dumps(wire_data(value) if isinstance(value, BaseModel) else value)


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def configure(body: ConfigurationBody) -> Configuration:
    return Configuration(config_id=digest(canonical(body)), **wire_data(body))


def unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def reject_constant(value: str) -> None:
    raise ValueError("non-finite JSON number")


def read_integer(value: str) -> int | float:
    # JCS may spell an exact binary64 value as an integer with more than 53 bits.
    # Such a value is still rejected by integer-typed fields.
    integer = int(value)
    return integer if abs(integer) <= SAFE_INT else float(value)


def read_canonical(data: bytes) -> dict:
    document = json.loads(
        data.decode("utf-8"),
        object_pairs_hook=unique_keys,
        parse_constant=reject_constant,
        parse_int=read_integer,
    )
    if not isinstance(document, dict):
        raise ValueError("expected a JSON object")
    pending = [(document, 1)]
    while pending:
        part, depth = pending.pop()
        if depth > MAX_DEPTH:
            raise ValueError("JSON nesting limit exceeded")
        if isinstance(part, dict):
            pending.extend((value, depth + 1) for value in part.values())
        elif isinstance(part, list):
            pending.extend((value, depth + 1) for value in part)
    if canonical(document) != data:
        raise ValueError("expected RFC 8785 canonical JSON")
    return document
