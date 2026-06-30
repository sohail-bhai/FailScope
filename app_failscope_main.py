from __future__ import annotations

from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="FailScope CV | Unified Demo",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root {
  --fs-card-bg: rgba(15, 23, 42, 0.76);
  --fs-card-border: rgba(148, 163, 184, 0.20);
  --fs-muted: #94a3b8;
}
.block-container { padding-top: 1.2rem; }
.fs-hero {
  position: relative;
  padding: 34px 34px;
  border-radius: 30px;
  overflow: hidden;
  border: 1px solid rgba(96, 165, 250, 0.28);
  background:
    radial-gradient(circle at 8% 15%, rgba(59, 130, 246, 0.38), transparent 26%),
    radial-gradient(circle at 84% 18%, rgba(14, 165, 233, 0.20), transparent 28%),
    radial-gradient(circle at 82% 88%, rgba(34, 197, 94, 0.22), transparent 30%),
    linear-gradient(135deg, rgba(2, 6, 23, 0.98), rgba(15, 23, 42, 0.94));
  box-shadow: 0 26px 80px rgba(2, 6, 23, 0.38);
}
.fs-hero h1 { margin: 0; font-size: 2.65rem; letter-spacing: -0.055em; }
.fs-hero p { color: #cbd5e1; font-size: 1.08rem; margin: 12px 0 0; max-width: 980px; line-height: 1.55; }
.fs-hero-row { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 22px; }
.fs-badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 8px 12px;
  border-radius: 999px;
  font-size: 0.82rem;
  color: #dbeafe;
  background: rgba(37, 99, 235, 0.16);
  border: 1px solid rgba(96, 165, 250, 0.26);
}
.fs-section-title { margin-top: 28px; }
.fs-card {
  min-height: 210px;
  padding: 21px;
  border-radius: 24px;
  border: 1px solid var(--fs-card-border);
  background: var(--fs-card-bg);
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.05), 0 14px 34px rgba(2,6,23,0.20);
}
.fs-card h3 { margin-top: 0; margin-bottom: 8px; font-size: 1.12rem; }
.fs-card p { color: #cbd5e1; font-size: 0.93rem; line-height: 1.52; min-height: 72px; }
.fs-pill {
  display: inline-block;
  padding: 5px 10px;
  margin-bottom: 11px;
  border-radius: 999px;
  font-size: 0.74rem;
  color: #bfdbfe;
  background: rgba(37, 99, 235, 0.18);
  border: 1px solid rgba(96,165,250,0.22);
}
.fs-flow {
  min-height: 150px;
  padding: 18px 19px;
  border-radius: 22px;
  border: 1px solid rgba(148, 163, 184, 0.18);
  background: rgba(15, 23, 42, 0.62);
}
.fs-flow b { color: #e2e8f0; }
.fs-small { color: #94a3b8; font-size: 0.91rem; line-height: 1.45; }
.fs-status-ok { color: #86efac; font-weight: 700; }
.fs-status-miss { color: #fca5a5; font-weight: 700; }
.fs-callout {
  padding: 18px 20px;
  border-radius: 22px;
  border: 1px solid rgba(34, 197, 94, .26);
  background: rgba(34, 197, 94, .10);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def has_file(relative_path: str) -> bool:
    return (PROJECT_ROOT / relative_path).exists()


def open_page_button(label: str, page_path: str, help_text: str | None = None, primary: bool = False) -> None:
    if st.button(label, use_container_width=True, help=help_text, type="primary" if primary else "secondary"):
        try:
            st.switch_page(page_path)
        except Exception:
            st.info(f"Open this page from the sidebar: `{page_path}`")


with st.sidebar:
    st.markdown("## 🛡️ FailScope CV")
    st.caption("Unified product-style demo frontend")
    st.divider()
    st.success("Use one Streamlit command for the full demo.")
    st.code("python -m streamlit run app_failscope_main.py", language="powershell")
    st.divider()
    open_page_button("🚀 Start Demo Run", "pages/0_Demo_Run.py", primary=True)
    st.caption(f"Project root: {PROJECT_ROOT}")

st.markdown(
    """
<div class="fs-hero">
  <h1>FailScope CV Reliability Platform</h1>
  <p>
    A single demo frontend for testing computer vision models against real-world failures:
    blur, low light, glare, occlusion, camera shake, compression, noise, and distance loss.
    Use the new Demo Run tab to execute the full judge-ready pipeline from one button.
  </p>
  <div class="fs-hero-row">
    <span class="fs-badge">🚀 One-click demo pipeline</span>
    <span class="fs-badge">📊 Strong / Medium / Weak benchmark</span>
    <span class="fs-badge">🧾 Auto presentation report</span>
    <span class="fs-badge">🖼️ Failure evidence pack</span>
    <span class="fs-badge">🛡️ Augmentation overfitting guard</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown("### Start here for final demo")
callout_col, quick_col = st.columns([2, 1])
with callout_col:
    st.markdown(
        """
<div class="fs-callout">
  <b>Recommended live flow:</b> open <b>Demo Run</b>, upload your video, use <b>Fast Judge Demo</b>,
  click <b>Run Full Demo Pipeline</b>, then show the generated ranking, final report, and evidence pack.
</div>
""",
        unsafe_allow_html=True,
    )
with quick_col:
    open_page_button("🚀 Open Demo Run", "pages/0_Demo_Run.py", primary=True)

st.markdown("### Product workflow")
flow_cols = st.columns(5)
flow_items = [
    ("1", "Demo Run", "One button pipeline: benchmark, presentation report, evidence pack, final ZIP."),
    ("2", "Single Model", "Deep test one selected YOLO profile against all selected visual stresses."),
    ("3", "Benchmark", "Compare Strong, Medium, and Weak models on identical conditions."),
    ("4", "Evidence", "Show clean-vs-stressed proof images and export evidence package."),
    ("5", "Augmentation Guard", "Stop augmentation when validation/generalization starts getting worse."),
]
for col, (num, title, desc) in zip(flow_cols, flow_items):
    with col:
        st.markdown(
            f"""
<div class="fs-flow">
  <span class="fs-pill">Step {num}</span><br>
  <b>{title}</b>
  <p class="fs-small">{desc}</p>
</div>
""",
            unsafe_allow_html=True,
        )

st.markdown("### Modules")

cards = st.columns(3)
with cards[0]:
    st.markdown(
        """
<div class="fs-card">
  <span class="fs-pill">New Demo Tab</span>
  <h3>🚀 Demo Run</h3>
  <p>Upload one video and automatically run benchmark, presentation report, evidence pack, and final demo package.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    open_page_button("Open Demo Run", "pages/0_Demo_Run.py", primary=True)

with cards[1]:
    st.markdown(
        """
<div class="fs-card">
  <span class="fs-pill">Core</span>
  <h3>Single Model Stress Test</h3>
  <p>Upload one video, choose one model profile, run stresses, calculate reliability, and generate failure reports.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    open_page_button("Open Single Model", "pages/1_Single_Model_Stress_Test.py")

with cards[2]:
    st.markdown(
        """
<div class="fs-card">
  <span class="fs-pill">Comparison</span>
  <h3>Model Benchmark</h3>
  <p>Compare Strong, Medium, and Weak models on the exact same test conditions for a strong demo story.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    open_page_button("Open Benchmark", "pages/2_Model_Benchmark.py")

cards2 = st.columns(3)
with cards2[0]:
    st.markdown(
        """
<div class="fs-card">
  <span class="fs-pill">Judges</span>
  <h3>Presentation Summary</h3>
  <p>Turn benchmark outputs into clear ranking, risks, recommendations, and deployment decision.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    open_page_button("Open Presentation", "pages/3_Presentation_Summary.py")

with cards2[1]:
    st.markdown(
        """
<div class="fs-card">
  <span class="fs-pill">Evidence</span>
  <h3>Failure Evidence Explorer</h3>
  <p>Show side-by-side clean vs stressed failure proof and generate the evidence pack ZIP.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    open_page_button("Open Evidence Explorer", "pages/4_Failure_Evidence_Explorer.py")

with cards2[2]:
    st.markdown(
        """
<div class="fs-card">
  <span class="fs-pill">Guard</span>
  <h3>Augmentation Lab + Guard</h3>
  <p>Augment round-by-round, watch validation/generalization, stop before overfitting, and keep best round.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    open_page_button("Open Augmentation Lab", "pages/5_Augmentation_Lab_Overfitting_Guard.py")

cards3 = st.columns(3)
with cards3[0]:
    st.markdown(
        """
<div class="fs-card">
  <span class="fs-pill">Maintenance</span>
  <h3>Project Health / Cleanup</h3>
  <p>Check important files, model availability, generated-output folders, and safe cleanup commands.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    open_page_button("Open Project Health", "pages/6_Project_Health_Cleanup.py")

with cards3[1]:
    st.markdown(
        """
<div class="fs-card">
  <span class="fs-pill">Output</span>
  <h3>Final Demo Package</h3>
  <p>After Demo Run, find final downloadable outputs in outputs/final_demo with HTML, CSV, evidence, and ZIP.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.code("outputs/final_demo/", language="text")

with cards3[2]:
    st.markdown(
        """
<div class="fs-card">
  <span class="fs-pill">Safe Settings</span>
  <h3>Fast Judge Demo</h3>
  <p>Use the built-in fast preset first during presentation to reduce risk and avoid wasting time live.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.code("Confidence 0.15 | IoU 0.50 | Max frames 10", language="text")

st.markdown("### Current setup check")
status_cols = st.columns(6)
checks = [
    ("Demo tab", "pages/0_Demo_Run.py"),
    ("Single app", "app.py"),
    ("Benchmark app", "app_model_benchmark.py"),
    ("Presentation", "app_presentation_mode.py"),
    ("Evidence", "app_failure_explorer.py"),
    ("Augmentation", "app_augmentation_lab.py"),
]
for col, (label, path) in zip(status_cols, checks):
    with col:
        ok = has_file(path)
        st.metric(label, "Found" if ok else "Missing")

st.info("During demo, stay inside this one frontend. Use the sidebar pages instead of running separate Streamlit commands. ✨")
