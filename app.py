from __future__ import annotations

import json
from pathlib import Path

from src.eval_compare import main as run_eval
from src.make_data import main as make_data

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    if not (ARTIFACTS / "dataset_1020.jsonl").exists():
        make_data()
    run_eval()
    base = json.loads((ARTIFACTS / "baseline_eval.json").read_text(encoding="utf-8"))
    lora = json.loads((ARTIFACTS / "lora_eval.json").read_text(encoding="utf-8"))
    print(
        f"Summary (n={base['total']}): "
        f"Baseline strict={base['strict_rate']*100:.1f}% repaired={base['repaired_rate']*100:.1f}% | "
        f"LoRA strict={lora['strict_rate']*100:.1f}% repaired={lora['repaired_rate']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
