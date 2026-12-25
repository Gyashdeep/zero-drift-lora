from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARTIFACTS = ROOT / "artifacts"
DATASET_PATH = ARTIFACTS / "dataset_1020.jsonl"
BASE_PATH = ARTIFACTS / "baseline_eval.json"
LORA_PATH = ARTIFACTS / "lora_eval.json"


def _load_runners():
    make_data_mod = importlib.import_module("src.make_data")
    eval_mod = importlib.import_module("src.eval_compare")
    return make_data_mod.main, eval_mod.main


st.set_page_config(page_title="Zero-Drift LoRA Benchmark", layout="wide")
st.title("Zero-Drift LoRA — Schema Validation Benchmark")

make_data, run_eval = _load_runners()

col_a, col_b = st.columns(2)
with col_a:
    if st.button("Generate 1,020 Dataset", use_container_width=True):
        make_data()
        st.rerun()
with col_b:
    if st.button("Run Baseline vs. LoRA Eval", use_container_width=True):
        if not DATASET_PATH.exists():
            make_data()
        run_eval()
        st.rerun()

if not DATASET_PATH.exists():
    make_data()
if not (BASE_PATH.exists() and LORA_PATH.exists()):
    run_eval()

base = json.loads(BASE_PATH.read_text(encoding="utf-8"))
lora = json.loads(LORA_PATH.read_text(encoding="utf-8"))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Baseline Strict", f"{base['strict_rate'] * 100:.1f}%", f"{base['strict_pass']}/{base['total']}")
m2.metric("Baseline Repaired", f"{base['repaired_rate'] * 100:.1f}%", f"{base['repaired_pass']}/{base['total']}")
m3.metric("LoRA Strict", f"{lora['strict_rate'] * 100:.1f}%", f"{lora['strict_pass']}/{lora['total']}")
m4.metric("LoRA Repaired", f"{lora['repaired_rate'] * 100:.1f}%", f"{lora['repaired_pass']}/{lora['total']}")

st.subheader("Benchmark Comparison")
st.dataframe(
    [
        {
            "Model": "Baseline",
            "Strict Pass (%)": round(base["strict_rate"] * 100, 2),
            "Repaired Pass (%)": round(base["repaired_rate"] * 100, 2),
            "Repair Delta (%)": round(base["repair_delta"] * 100, 2),
            "p95 Latency (ms)": base["p95_ms"],
        },
        {
            "Model": "LoRA",
            "Strict Pass (%)": round(lora["strict_rate"] * 100, 2),
            "Repaired Pass (%)": round(lora["repaired_rate"] * 100, 2),
            "Repair Delta (%)": round(lora["repair_delta"] * 100, 2),
            "p95 Latency (ms)": lora["p95_ms"],
        },
    ],
    use_container_width=True,
)

with st.expander("Raw JSON Reports"):
    st.json({"baseline": base, "lora": lora})
