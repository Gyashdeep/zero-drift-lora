import json
from pathlib import Path
import streamlit as st

st.set_page_config(page_title="Zero-Drift LoRA Eval", layout="wide")
st.title("Zero-Drift LoRA - Schema Validation Benchmark")

def load_eval(path_str):
    p = Path(path_str)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

base = load_eval("artifacts/baseline_eval.json")
lora = load_eval("artifacts/lora_eval.json")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Baseline Strict", f"{sum(1 for r in base if r.get('passed'))}/{len(base)}")
c2.metric("Baseline Repaired", f"{sum(1 for r in base if r.get('repaired_passed'))}/{len(base)}")
c3.metric("LoRA Strict", f"{sum(1 for r in lora if r.get('passed'))}/{len(lora)}")
c4.metric("LoRA Repaired", f"{sum(1 for r in lora if r.get('repaired_passed'))}/{len(lora)}")

st.subheader("Baseline Results")
st.json(base)
st.subheader("LoRA Results")
st.json(lora)
