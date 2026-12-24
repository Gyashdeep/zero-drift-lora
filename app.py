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


def summarize(rows: list[dict]) -> tuple[int, int, int]:
    total = len(rows)
    strict = sum(1 for r in rows if r.get("passed"))
    repaired = sum(1 for r in rows if r.get("repaired_passed"))
    return total, strict, repaired


b_tot, b_str, b_rep = summarize(base)
l_tot, l_str, l_rep = summarize(lora)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Baseline Strict", f"{b_str}/{b_tot}")
c2.metric("Baseline Repaired", f"{b_rep}/{b_tot}")
c3.metric("LoRA Strict", f"{l_str}/{l_tot}")
c4.metric("LoRA Repaired", f"{l_rep}/{l_tot}")

st.divider()

st.subheader("Pass Count Comparison")
chart_df = pd.DataFrame(
    {
        "Strict Passed": [b_str, l_str],
        "Repaired Passed": [b_rep, l_rep],
    },
    index=["Baseline", "LoRA"],
)
st.bar_chart(chart_df)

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
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
else:
    st.info("No evaluation rows found.")

st.divider()

col_b, col_l = st.columns(2)
with col_b:
    st.subheader("Baseline Results")
    st.json(base)
with col_l:
    st.subheader("LoRA Results")
    st.json(lora)
