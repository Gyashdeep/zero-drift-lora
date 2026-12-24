import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Zero-Drift LoRA Eval", layout="wide")
st.title("Zero-Drift LoRA - Schema Validation Benchmark")


def load_eval(path_str: str) -> list[dict]:
    p = Path(path_str)
    if not p.exists():
        return []
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


base = load_eval("artifacts/baseline_eval.json")
lora = load_eval("artifacts/lora_eval.json")


def summarize(rows: list[dict]) -> tuple[int, int, int, float, float]:
    total = len(rows)
    strict = sum(1 for r in rows if r.get("passed"))
    repaired = sum(1 for r in rows if r.get("repaired_passed"))
    strict_pct = (strict / total * 100.0) if total else 0.0
    repaired_pct = (repaired / total * 100.0) if total else 0.0
    return total, strict, repaired, strict_pct, repaired_pct


b_tot, b_str, b_rep, b_str_pct, b_rep_pct = summarize(base)
l_tot, l_str, l_rep, l_str_pct, l_rep_pct = summarize(lora)

# Top KPI cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Baseline Strict", f"{b_str}/{b_tot}", f"{b_str_pct:.0f}%")
c2.metric("Baseline Repaired", f"{b_rep}/{b_tot}", f"{b_rep_pct:.0f}%")
c3.metric("LoRA Strict", f"{l_str}/{l_tot}", f"+{l_str_pct - b_str_pct:.0f}%")
c4.metric("LoRA Repaired", f"{l_rep}/{l_tot}", f"+{l_rep_pct - b_rep_pct:.0f}%")

st.divider()

# Pass-rate % chart (avoids weird count-axis auto-scaling)
st.subheader("Pass Rate Comparison (%)")
rate_df = pd.DataFrame(
    {
        "Strict Pass (%)": [b_str_pct, l_str_pct],
        "Repaired Pass (%)": [b_rep_pct, l_rep_pct],
    },
    index=["Baseline", "LoRA"],
)
st.bar_chart(rate_df)

# Compact summary table
summary_rows = []
for model_name, rows in [("Baseline", base), ("LoRA", lora)]:
    for idx, r in enumerate(rows, start=1):
        summary_rows.append(
            {
                "Model": model_name,
                "Case": idx,
                "Prompt": r.get("prompt", f"Case {idx}"),
                "Strict Pass": bool(r.get("passed", False)),
                "Repaired Pass": bool(r.get("repaired_passed", False)),
                "Error": r.get("error") or "none",
            }
        )

st.subheader("Benchmark Summary Table")
if summary_rows:
    st.table(pd.DataFrame(summary_rows))
else:
    st.info("No evaluation rows found in artifacts/baseline_eval.json or artifacts/lora_eval.json.")

st.divider()

# Raw JSON results
col_b, col_l = st.columns(2)
with col_b:
    st.subheader("Baseline Results")
    st.json(base)
with col_l:
    st.subheader("LoRA Results")
    st.json(lora)
