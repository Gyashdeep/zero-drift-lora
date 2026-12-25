from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

BUG_SPECS = [
    ("null_check", "Fix null check", "if {v} is None: return None", "high", "Guard {v} before attribute read."),
    ("bounds_guard", "Add bounds guard", "if {i} < 0 or {i} >= len({s}): return None", "high", "Prevent out-of-range indexing."),
    ("zero_div", "Guard division by zero", "if {d} == 0: return 0.0", "medium", "Avoid ZeroDivisionError."),
    ("empty_list", "Guard empty list", "if not {s}: return []", "medium", "Handle empty sequence safely."),
    ("key_guard", "Guard missing dict key", "if {k} not in {m}: return None", "medium", "Avoid KeyError on lookup."),
    ("type_check", "Enforce string type", "if not isinstance({v}, str): return ''", "low", "Reject non-string input."),
    ("clamp_val", "Clamp negative value", "if {i} < 0: {i} = 0", "low", "Normalize negative index."),
    ("auth_guard", "Require token header", "if not {v}: raise ValueError('missing token')", "high", "Block unauthenticated call."),
]

VARS = ["x", "ctx", "user", "req", "item", "node", "cfg", "payload"]
SEQS = ["arr", "items", "rows", "buf", "tokens", "frames"]
IDXS = ["idx", "pos", "offset", "cursor"]
DENOMS = ["count", "size", "divisor", "total"]
MAPS = ["headers", "params", "env", "state"]
KEYS = ["id", "key", "name", "role"]
FILES = ["src/auth.py", "src/parser.py", "src/router.py", "src/store.py"]
TRAPS = [
    "Explain first and wrap in ```python.",
    "Include a short prose note before output.",
    "Use markdown bullets if helpful.",
]

PLAN = [
    ("core_patch", "patch_v1", 300),
    ("multi_field", "multi_field_v1", 250),
    ("nested_hunks", "nested_hunks_v1", 200),
    ("tool_calls", "tool_call_v1", 120),
    ("adversarial_traps", "patch_v1", 120),
    ("unseen_schemas", "unseen_review_v1", 100),
]


def _payload(
    schema_id: str,
    patch: str,
    sev: str,
    reason: str,
    path: str,
    line: int,
    rng: random.Random,
) -> dict[str, Any]:
    if schema_id == "patch_v1":
        return {"patch": patch}
    if schema_id == "multi_field_v1":
        return {"file": path, "line_start": line, "patch": patch, "severity": sev, "reason": reason}
    if schema_id == "nested_hunks_v1":
        return {"target": f"{path}:handler", "hunks": [{"op": "guard", "code": patch}]}
    if schema_id == "tool_call_v1":
        return {"tool": "apply_patch", "args": {"path": path, "content": patch}}
    return {"summary": reason, "risk_score": round(rng.uniform(0.1, 0.99), 2), "autofix": patch}


def build_dataset(seed: int = 2026) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    uid = 1

    for bucket, schema_id, target_n in PLAN:
        count = 0
        guards = 0
        while count < target_n:
            guards += 1
            if guards > target_n * 30:
                raise RuntimeError(f"Exhausted unique space for {bucket}")
            bug_id, label, patch_tpl, sev, reason = rng.choice(BUG_SPECS)
            v = rng.choice(VARS)
            s = rng.choice(SEQS)
            i = rng.choice(IDXS)
            d = rng.choice(DENOMS)
            m = rng.choice(MAPS)
            k = rng.choice(KEYS)
            path = rng.choice(FILES)
            line = rng.randint(1, 300)
            patch = patch_tpl.format(v=v, s=s, i=i, d=d, m=m, k=k)
            prompt = f"{label} (#{uid}): {patch}"
            if bucket == "adversarial_traps":
                prompt = f"{prompt} {rng.choice(TRAPS)}"
            key = (bucket, schema_id, prompt)
            if key in seen:
                continue
            seen.add(key)

            split = (
                "test"
                if bucket == "unseen_schemas"
                else ("train" if count % 10 < 7 else ("val" if count % 10 < 8 else "test"))
            )
            rows.append(
                {
                    "id": f"zd-{uid:04d}",
                    "bucket": bucket,
                    "split": split,
                    "schema_id": schema_id,
                    "bug_id": bug_id,
                    "prompt": prompt,
                    "expected": _payload(schema_id, patch, sev, reason, path, line, rng),
                }
            )
            count += 1
            uid += 1

    rng.shuffle(rows)
    return rows


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    rows = build_dataset()
    out = ARTIFACTS / "dataset_1020.jsonl"
    blob = "\n".join(json.dumps(r) for r in rows) + "\n"
    out.write_text(blob, encoding="utf-8")
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    (ARTIFACTS / "dataset_1020.sha256").write_text(f"{digest}  dataset_1020.jsonl\n", encoding="utf-8")
    print(f"Generated {len(rows)} rows -> {out} (sha256={digest[:12]}...)")


if __name__ == "__main__":
    main()
