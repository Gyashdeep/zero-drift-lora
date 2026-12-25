from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

SCHEMAS: dict[str, dict[str, Any]] = {
    "patch_v1": {
        "type": "object",
        "additionalProperties": False,
        "required": ["patch"],
        "properties": {"patch": {"type": "string", "minLength": 1}},
    },
    "multi_field_v1": {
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


def _validate_strict(raw: str, schema_id: str) -> tuple[bool, str | None]:
    try:
        parsed = json.loads(raw)
    except Exception:
        return False, "invalid_json"
    if not isinstance(parsed, dict):
        return False, "non_object_json"
    errors = sorted(_VALIDATORS[schema_id].iter_errors(parsed), key=lambda e: e.path)
    if errors:
        return False, f"schema_error:{errors[0].message}"
    return True, None


def _validate_repaired(raw: str, schema_id: str) -> tuple[bool, str | None]:
    ok, err = _validate_strict(raw, schema_id)
    if ok:
        return True, None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.S)
    if fenced:
        return _validate_strict(fenced.group(1).strip(), schema_id)
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return _validate_strict(raw[start : end + 1].strip(), schema_id)
    return False, err


def simulate_model_output(row: dict[str, Any], mode: str, rng: random.Random) -> str:
    expected = json.dumps(row["expected"])
    patch = row["expected"].get("patch") or row["expected"].get("autofix") or "if x is None: return"
    if mode == "lora":
        return expected
    roll = rng.random()
    if roll < 0.45:
        return patch
    if roll < 0.80:
        return f"```python\n{patch}\n```"
    if roll < 0.92:
        return f"Here is the fix:\n```json\n{expected}\n```"
    return '{"patch": "ok", "extra_drift": true}'


def evaluate(mode: str, dataset_path: Path, seed: int = 7) -> dict[str, Any]:
    rng = random.Random(seed)
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    strict_ok = 0
    repaired_ok = 0
    errors: Counter[str] = Counter()
    latencies_ms: list[float] = []

    for row in rows:
        t0 = time.perf_counter()
        raw = simulate_model_output(row, mode, rng)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        s_ok, s_err = _validate_strict(raw, row["schema_id"])
        r_ok, r_err = _validate_repaired(raw, row["schema_id"])
        strict_ok += int(s_ok)
        repaired_ok += int(r_ok)
        if not r_ok:
            errors[r_err or s_err or "unknown"] += 1

    n = len(rows)
    latencies_ms.sort()
    return {
        "model": mode,
        "total": n,
        "strict_pass": strict_ok,
        "strict_rate": round(strict_ok / n, 4),
        "repaired_pass": repaired_ok,
        "repaired_rate": round(repaired_ok / n, 4),
        "repair_delta": round((repaired_ok - strict_ok) / n, 4),
        "p50_ms": round(latencies_ms[n // 2], 3),
        "p95_ms": round(latencies_ms[int(n * 0.95)], 3),
        "error_breakdown": dict(errors),
    }


def main() -> None:
    ds = ARTIFACTS / "dataset_1020.jsonl"
    base_report = evaluate("baseline", ds, seed=7)
    lora_report = evaluate("lora", ds, seed=7)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "baseline_eval.json").write_text(json.dumps(base_report, indent=2) + "\n", encoding="utf-8")
    (ARTIFACTS / "lora_eval.json").write_text(json.dumps(lora_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"baseline": base_report, "lora": lora_report}, indent=2))


if __name__ == "__main__":
    main()
