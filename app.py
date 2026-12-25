from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
ARTIFACTS = ROOT / "artifacts"
DATASET_PATH = ARTIFACTS / "dataset_1020.jsonl"
BASE_PATH = ARTIFACTS / "baseline_eval.json"
LORA_PATH = ARTIFACTS / "lora_eval.json"

REQUIRED_KEYS = {"total", "strict_pass", "strict_rate", "repaired_pass", "repaired_rate"}


def _load_file_module(module_name: str, file_path: Path):
    if not file_path.exists():
        raise FileNotFoundError(f"Missing required file: {file_path}")
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec for {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_runners():
    if "src" not in sys.modules:
        pkg = types.ModuleType("src")
        pkg.__path__ = [str(SRC)]
        sys.modules["src"] = pkg

    schema_mod = _load_file_module("src.schema", SRC / "schema.py")
    sys.modules["schema"] = schema_mod
    make_data_mod = _load_file_module("src.make_data", SRC / "make_data.py")
    eval_mod = _load_file_module("src.eval_compare", SRC / "eval_compare.py")
    return make_data_mod.main, eval_mod.main


def _load_valid_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or not REQUIRED_KEYS.issubset(data.keys()):
        return None
    if any(data.get(k) is None for k in REQUIRED_KEYS):
        return None
    return data


def _num(report: dict[str, Any], key: str, default: float = 0.0) -> float:
    val = report.get(key, default)
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _int(report: dict[str, Any], key: str, default: int = 0) -> int:
    val = report.get(key, default)
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _normalize_report(report: dict[str, Any], model_name: str) -> dict[str, Any]:
    total = _int(report, "total", 0)
    strict_pass = _int(report, "strict_pass", 0)
    repaired_pass = _int(report, "repaired_pass", 0)
    strict_rate = _num(report, "strict_rate", (strict_pass / total) if total else 0.0)
    repaired_rate = _num(report, "repaired_rate", (repaired_pass / total) if total else 0.0)
    repair_delta = _num(report, "repair_delta", repaired_rate - strict_rate)
    return {
        "model": str(report.get("model") or model_name),
        "total": total,
        "strict_pass": strict_pass,
        "strict_rate": strict_rate,
        "repaired_pass": repaired_pass,
        "repaired_rate": repaired_rate,
        "repair_delta": repair_delta,
        "p50_ms": _num(report, "p50_ms", 0.0),
        "p95_ms": _num(report, "p95_ms", 0.0),
        "error_breakdown": report.get("error_breakdown") if isinstance(report.get("error_breakdown"), dict) else {},
    }


st.set_page_config(page_title="Zero-Drift LoRA Benchmark", layout="wide")
st.title("Zero-Drift LoRA — Schema Validation Benchmark")

try:
    make_data, run_eval = _load_runners()
except Exception as exc:
    st.error(f"Startup import error: {type(exc).__name__}: {exc}")
    st.write("Files in src/:", sorted(p.name for p in SRC.glob("*")) if SRC.exists() else "src/ missing")
    st.stop()

col_a, col_b = st.columns(2)
with col_a:
    if st.button("Generate 1,020 Dataset", use_container_width=True):
        make_data()
        st.rerun()
with col_b:
    if st.button("Run Baseline vs. LoRA Eval", use_container_width=True):
        if not DATASET_PATH.exists() or DATASET_PATH.stat().st_size == 0:
            make_data()
        run_eval()
        st.rerun()

if not DATASET_PATH.exists() or DATASET_PATH.stat().st_size == 0:
    make_data()

base_raw = _load_valid_report(BASE_PATH)
lora_raw = _load_valid_report(LORA_PATH)
if base_raw is None or lora_raw is None:
    run_eval()
    base_raw = _load_valid_report(BASE_PATH) or {}
    lora_raw = _load_valid_report(LORA_PATH) or {}

base = _normalize_report(base_raw, "baseline")
lora = _normalize_report(lora_raw, "lora")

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
