## Zero-Drift LoRA — Schema Validation Benchmark

A lightweight evaluation suite and interactive Streamlit dashboard that measures **structural output drift** between a baseline model and a LoRA-tuned model on code-patch generation tasks. Each prompt-output pair is checked against a strict schema (`passed`) and a repair-tolerant pass (`repaired_passed`), with artifacts saved to `artifacts/baseline_eval.json` and `artifacts/lora_eval.json`.

### Baseline vs. LoRA Results (2 Cases)

| Model | Strict Pass | Repaired Pass | Delta vs. Baseline | Failure Mode |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline** | `0/2` (`0%`) | `0/2` (`0%`) | — | Raw code / fenced blocks (`invalid json`) |
| **LoRA** | `2/2` (`100%`) | `2/2` (`100%`) | `+100%` | None (`{"patch": "..."}` valid) |

* **Cases evaluated:** *Fix null check* and *Add bounds guard*.
* **Core takeaway:** Fine-tuning with LoRA eliminates JSON/schema drift on structured patch outputs without relying on post-hoc output repair.

### Repository Layout

```text
zero-drift-lora/
├── app.py
├── requirements.txt
├── src/
│   ├── schema.py
│   ├── eval_compare.py
│   └── make_data.py
└── artifacts/
    ├── baseline_eval.json
    └── lora_eval.json
