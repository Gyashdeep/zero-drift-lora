from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft202012Validator

SCHEMAS: dict[str, dict[str, Any]] = {
    "patch_v1": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["patch"],
        "properties": {"patch": {"type": "string", "minLength": 1}},
    },
    "multi_field_v1": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["file", "line_start", "patch", "severity", "reason"],
        "properties": {
            "file": {"type": "string", "minLength": 1},
            "line_start": {"type": "integer", "minimum": 1},
            "patch": {"type": "string", "minLength": 1},
            "severity": {"type": "string", "enum": ["low", "medium", "high"]},
            "reason": {"type": "string", "minLength": 1},
        },
    },
    "nested_hunks_v1": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["target", "hunks"],
        "properties": {
            "target": {"type": "string", "minLength": 1},
            "hunks": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["op", "code"],
                    "properties": {
                        "op": {"type": "string", "enum": ["guard", "replace", "assert"]},
                        "code": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
    },
    "tool_call_v1": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["tool", "args"],
        "properties": {
            "tool": {"type": "string", "enum": ["apply_patch", "run_tests"]},
            "args": {
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "content"],
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "content": {"type": "string", "minLength": 1},
                },
            },
        },
    },
    "unseen_review_v1": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["summary", "risk_score", "autofix"],
        "properties": {
            "summary": {"type": "string", "minLength": 1},
            "risk_score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "autofix": {"type": "string", "minLength": 1},
        },
    },
}

_VALIDATORS = {k: Draft202012Validator(v) for k, v in SCHEMAS.items()}


def validate_strict(raw_output: str, schema_id: str) -> tuple[bool, str | None, dict[str, Any] | None]:
    try:
        parsed = json.loads(raw_output)
    except Exception:
        return False, "invalid_json", None
    if not isinstance(parsed, dict):
        return False, "non_object_json", None
    errors = sorted(_VALIDATORS[schema_id].iter_errors(parsed), key=lambda e: e.path)
    if errors:
        return False, f"schema_error:{errors[0].message}", parsed
    return True, None, parsed


def extract_json_candidate(raw_output: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_output, flags=re.S)
    if fenced:
        return fenced.group(1).strip()
    start, end = raw_output.find("{"), raw_output.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw_output[start : end + 1].strip()
    return raw_output.strip()


def validate_repaired(raw_output: str, schema_id: str) -> tuple[bool, str | None, dict[str, Any] | None]:
    ok, err, parsed = validate_strict(raw_output, schema_id)
    if ok:
        return True, None, parsed
    candidate = extract_json_candidate(raw_output)
    return validate_strict(candidate, schema_id)
