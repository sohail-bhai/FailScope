from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app_presentation_mode.py"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not APP_PATH.exists():
    import streamlit as st
    st.set_page_config(page_title="FailScope CV", page_icon="🛡️", layout="wide")
    st.error(f"Missing app file: {APP_PATH.name}")
    st.info("Make sure this patch was extracted into the FailScope project root folder.")
else:
    runpy.run_path(str(APP_PATH), run_name="__main__")
