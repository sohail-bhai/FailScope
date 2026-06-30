from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="FailScope CV | Project Health",
    page_icon="🧹",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🧹 Project Health / Cleanup")
st.caption("Read-only cleanup guidance for keeping the FailScope demo folder clean and safe.")

SAFE_GENERATED_TARGETS = [
    "src/__pycache__",
    "outputs/baseline_frames",
    "outputs/stressed_frames",
    "outputs/failures",
    "outputs/reports",
    "outputs/model_benchmark",
    "outputs/demo_report",
    "outputs/augmentation_lab",
    "outputs/evidence_pack",
    "runs/detect/failscope_medium_person",
]

CACHE_PATTERNS = [
    "datasets/person_weak/labels/*.cache",
    "datasets/person_medium/labels/*.cache",
]

IMPORTANT_FILES = [
    "app.py",
    "app_model_benchmark.py",
    "app_presentation_mode.py",
    "app_failure_explorer.py",
    "app_augmentation_lab.py",
    "app_failscope_main.py",
    "src/detector.py",
    "src/video_utils.py",
    "src/stress_engine.py",
    "src/matcher.py",
    "src/metrics.py",
    "src/model_profiles.py",
    "src/evidence_pack.py",
    "src/augmentation_guard.py",
]

MODEL_FILES = [
    "models/strong/strong_model.pt",
    "models/medium/medium_model.pt",
    "models/weak/weak_model.pt",
    "yolov8n.pt",
    "yolov8s.pt",
]


def human_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{num_bytes} B"


def path_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            pass
    return total


def count_files(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return 1
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += 1
    return total


def status_df(paths: list[str]) -> pd.DataFrame:
    rows = []
    for rel in paths:
        p = ROOT / rel
        rows.append(
            {
                "path": rel,
                "exists": "YES" if p.exists() else "NO",
                "type": "folder" if p.is_dir() else ("file" if p.is_file() else "missing"),
                "files": count_files(p),
                "size": human_size(path_size(p)),
            }
        )
    return pd.DataFrame(rows)

st.markdown("### Important source files")
st.dataframe(status_df(IMPORTANT_FILES), use_container_width=True, hide_index=True)

st.markdown("### Model files")
st.dataframe(status_df(MODEL_FILES), use_container_width=True, hide_index=True)

st.markdown("### Safe generated-output cleanup targets")
cleanup_df = status_df(SAFE_GENERATED_TARGETS)
st.dataframe(cleanup_df, use_container_width=True, hide_index=True)

existing_cleanup_size = sum(path_size(ROOT / rel) for rel in SAFE_GENERATED_TARGETS)
st.metric("Cleanable generated-output size", human_size(existing_cleanup_size))

st.warning(
    "This page does not delete files. Use the PowerShell cleanup script only when you are ready. "
    "After cleanup, Presentation and Evidence pages may be empty until you rerun Benchmark."
)

st.markdown("### Safe cleanup command")
st.code(
    "cd /d F:\\sohail\\FailScope\\failscope-cv-step1-baseline\n"
    ".\\tools\\cleanup_generated_files_only.ps1",
    language="powershell",
)

st.markdown("### What this cleanup does not remove")
st.success(
    "It does not remove models, datasets, source code, app files, scripts, BAT runners, or your venv."
)

st.markdown("### Optional archive/delete manually")
st.info(
    "Large training videos can be archived manually if you do not need retraining: "
    "`inputs/uploaded/*.mp4`, `datasets/medium_source_videos/`, and `train/Weak_train.mp4`."
)

st.markdown("### Python environment")
venv_python = ROOT / "venv" / "Scripts" / "python.exe"
if venv_python.exists():
    st.success(f"Project venv found: `{venv_python}`")
else:
    st.error("Project venv not found. You said you deleted it before upload, so create it again locally before demo.")
    st.code(
        "py -3.12 -m venv venv\n"
        ".\\venv\\Scripts\\activate\n"
        "python -m pip install --upgrade pip\n"
        "python -m pip install -r requirements.txt",
        language="powershell",
    )
