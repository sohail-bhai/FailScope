from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app_model_benchmark import (  # noqa: E402
    INPUT_DIR,
    get_available_stresses,
    get_video_info,
    parse_target_classes,
    render_benchmark_results,
    run_benchmark,
    save_uploaded_file,
)
from app_presentation_mode import normalize_comparison_df, save_demo_reports  # noqa: E402
from src.demo_pipeline import create_final_demo_package  # noqa: E402
from src.evidence_pack import create_evidence_pack, load_benchmark_failures  # noqa: E402
from src.model_profiles import resolve_model_profile  # noqa: E402

st.set_page_config(
    page_title="FailScope CV | Demo Run",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
.block-container { padding-top: 1.2rem; }
.demo-hero {
  padding: 28px 30px;
  border-radius: 28px;
  border: 1px solid rgba(96, 165, 250, 0.28);
  background:
    radial-gradient(circle at top left, rgba(59, 130, 246, .35), transparent 34%),
    radial-gradient(circle at bottom right, rgba(34, 197, 94, .20), transparent 36%),
    linear-gradient(135deg, rgba(2, 6, 23, .96), rgba(15, 23, 42, .92));
  box-shadow: 0 22px 70px rgba(2, 6, 23, .34);
}
.demo-hero h1 { margin: 0; font-size: 2.35rem; letter-spacing: -0.045em; }
.demo-hero p { color: #cbd5e1; font-size: 1.04rem; max-width: 980px; margin: 10px 0 0; line-height: 1.55; }
.step-card {
  min-height: 130px;
  padding: 18px 18px;
  border-radius: 22px;
  border: 1px solid rgba(148, 163, 184, .20);
  background: rgba(15, 23, 42, .70);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.05), 0 12px 32px rgba(2,6,23,.18);
}
.step-pill {
  display: inline-block;
  padding: 5px 10px;
  border-radius: 999px;
  color: #bfdbfe;
  background: rgba(37, 99, 235, .18);
  border: 1px solid rgba(96, 165, 250, .24);
  font-size: .76rem;
  margin-bottom: 10px;
}
.step-card b { color: #f8fafc; }
.step-card p { color: #94a3b8; font-size: .9rem; margin: 7px 0 0; }
.result-card {
  padding: 18px 20px;
  border-radius: 20px;
  background: linear-gradient(135deg, rgba(15,23,42,.86), rgba(30,41,59,.76));
  border: 1px solid rgba(148,163,184,.20);
}
.result-card h3 { margin-top: 0; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def available_default_profiles() -> list[str]:
    names = ["Strong Model", "Medium Model", "Weak Model"]
    return [name for name in names if resolve_model_profile(name).get("is_available")]


def default_stresses_for_mode(mode: str) -> list[str]:
    all_stresses = get_available_stresses()
    if mode == "Fast Judge Demo":
        wanted = ["blur", "low_light", "occlusion", "noise"]
    elif mode == "Standard Demo":
        wanted = ["blur", "low_light", "glare", "occlusion", "camera_shake", "noise"]
    else:
        wanted = all_stresses
    return [stress for stress in wanted if stress in all_stresses]


def render_pipeline_steps() -> None:
    cols = st.columns(4)
    steps = [
        ("1", "Benchmark", "Runs selected models on the same uploaded video."),
        ("2", "Presentation", "Creates ranking, verdict, risks, and judge report."),
        ("3", "Evidence", "Builds side-by-side clean vs failed stress proof."),
        ("4", "Package", "Creates one final demo ZIP for download/submission."),
    ]
    for col, (num, title, text) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
<div class="step-card">
  <span class="step-pill">Step {num}</span><br>
  <b>{title}</b>
  <p>{text}</p>
</div>
""",
                unsafe_allow_html=True,
            )


def show_downloads(package: dict, evidence_result: dict | None) -> None:
    st.subheader("Download final outputs")
    d1, d2, d3 = st.columns(3)

    zip_path = Path(package["zip_path"])
    final_html = Path(package["final_html"])
    evidence_zip = None
    if evidence_result and evidence_result.get("zip_path"):
        evidence_zip = Path(evidence_result["zip_path"])

    with d1:
        if zip_path.exists():
            st.download_button(
                "Download Final Demo Package ZIP",
                data=zip_path.read_bytes(),
                file_name="failscope_final_demo_package.zip",
                mime="application/zip",
                use_container_width=True,
            )
        else:
            st.info("Final demo ZIP was not created.")

    with d2:
        if final_html.exists():
            st.download_button(
                "Download Final Demo HTML",
                data=final_html.read_bytes(),
                file_name="failscope_final_demo_report.html",
                mime="text/html",
                use_container_width=True,
            )
        else:
            st.info("Final HTML report was not created.")

    with d3:
        if evidence_zip and evidence_zip.exists():
            st.download_button(
                "Download Evidence Pack ZIP",
                data=evidence_zip.read_bytes(),
                file_name="failscope_evidence_pack.zip",
                mime="application/zip",
                use_container_width=True,
            )
        else:
            st.info("Evidence ZIP was not created.")


def render_package_result(package: dict, comparison_df: pd.DataFrame, stress_df: pd.DataFrame, evidence_result: dict | None) -> None:
    verdict = package.get("verdict", {})
    evidence_summary = (evidence_result or {}).get("summary", {}) if isinstance(evidence_result, dict) else {}

    st.success("Full demo pipeline completed ✅")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Best Model", verdict.get("best_model", "N/A"))
    c2.metric("Best Score", f"{float(verdict.get('best_score', 0)):.2f}/100")
    c3.metric("Weakest Model", verdict.get("weakest_model", "N/A"))
    c4.metric("Failures", evidence_summary.get("total_failures", 0))
    c5.metric("Images", evidence_summary.get("images_available", 0))

    st.info(verdict.get("verdict", "Demo verdict generated."))

    if not comparison_df.empty:
        st.subheader("Final model ranking")
        st.dataframe(comparison_df, use_container_width=True)

    weakest_stress_df = package.get("weakest_stress_df", pd.DataFrame())
    if isinstance(weakest_stress_df, pd.DataFrame) and not weakest_stress_df.empty:
        st.subheader("Weakest stress per model")
        st.dataframe(weakest_stress_df, use_container_width=True)

    with st.expander("Output folders created"):
        st.code(
            f"{package['final_demo_dir']}\n"
            f"{package['benchmark_dir']}\n"
            f"{package['presentation_dir']}\n"
            f"{package['evidence_dir']}",
            language="text",
        )

    show_downloads(package, evidence_result)


st.markdown(
    """
<div class="demo-hero">
  <h1>🚀 FailScope One-Click Demo Run</h1>
  <p>
    This page is the clean demo tab. Upload one video, click one button, and FailScope will run
    model benchmark, generate presentation reports, create the failure evidence pack, and package
    the final demo outputs automatically.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown("### Pipeline flow")
render_pipeline_steps()

with st.sidebar:
    st.header("🚀 Demo Run Settings")

    demo_mode = st.selectbox(
        "Demo preset",
        options=["Fast Judge Demo", "Standard Demo", "Full Stress Demo"],
        index=0,
        help="Fast Judge Demo is safer during presentation because it finishes quicker.",
    )

    default_profiles = available_default_profiles()
    selected_profiles = st.multiselect(
        "Models to benchmark",
        options=["Strong Model", "Medium Model", "Weak Model"],
        default=default_profiles or ["Strong Model", "Medium Model", "Weak Model"],
    )

    selected_stresses = st.multiselect(
        "Stress types",
        options=get_available_stresses(),
        default=default_stresses_for_mode(demo_mode),
    )

    if demo_mode == "Fast Judge Demo":
        max_frames_default = 10
        frame_step_default = 20
        stress_levels_default = [1, 2]
    elif demo_mode == "Standard Demo":
        max_frames_default = 20
        frame_step_default = 15
        stress_levels_default = [1, 2, 3]
    else:
        max_frames_default = 30
        frame_step_default = 12
        stress_levels_default = [1, 2, 3]

    stress_levels = st.multiselect(
        "Stress levels",
        options=[1, 2, 3],
        default=stress_levels_default,
    )

    st.divider()
    st.caption("Recommended safe demo values are already selected.")
    detection_confidence = st.slider("YOLO detection confidence", 0.03, 0.95, 0.15, 0.01)
    survival_confidence = st.slider("Survival confidence threshold", 0.03, 0.95, 0.40, 0.01)
    iou_threshold = st.slider("IoU threshold", 0.10, 0.90, 0.50, 0.05)

    advanced = st.toggle("Show advanced sampling", value=False)
    if advanced:
        frame_step = st.number_input("Frame step", min_value=1, max_value=300, value=frame_step_default, step=1)
        max_frames = st.number_input("Max frames", min_value=1, max_value=200, value=max_frames_default, step=1)
        expected_objects = st.number_input("Expected objects per sampled frame", min_value=0.0, max_value=100.0, value=1.0, step=0.5)
        target_classes_text = st.text_input("Target classes", value="person")
    else:
        frame_step = frame_step_default
        max_frames = max_frames_default
        expected_objects = 1.0
        target_classes_text = "person"

    clear_outputs = st.checkbox("Clear old benchmark outputs before run", value=True)

st.markdown("### Upload demo video")
uploaded_video = st.file_uploader("Upload video for the full demo run", type=["mp4", "avi", "mov", "mkv"])

run_disabled = uploaded_video is None or not selected_profiles or not selected_stresses or not stress_levels
if run_disabled:
    st.warning("Upload a video and keep at least one model, stress type, and stress level selected.")

if st.button("🚀 Run Full Demo Pipeline", type="primary", use_container_width=True, disabled=run_disabled):
    try:
        st.session_state["full_demo_results"] = None

        with st.status("Saving uploaded video and reading metadata...", expanded=True) as status:
            video_path = save_uploaded_file(uploaded_video, INPUT_DIR)
            video_info = get_video_info(video_path)
            st.write(f"Saved video: `{video_path}`")
            st.write(f"Frames: {video_info.get('frame_count')} | FPS: {video_info.get('fps'):.2f} | Size: {video_info.get('width')}x{video_info.get('height')}")
            status.update(label="Video ready", state="complete")

        settings = {
            "detection_confidence": float(detection_confidence),
            "survival_confidence": float(survival_confidence),
            "iou_threshold": float(iou_threshold),
            "expected_objects_per_frame": float(expected_objects),
            "frame_step": int(frame_step),
            "max_frames": int(max_frames),
            "clear_outputs": bool(clear_outputs),
            "demo_mode": demo_mode,
            "selected_profiles": selected_profiles,
            "selected_stresses": selected_stresses,
            "stress_levels": stress_levels,
            "target_classes": target_classes_text,
        }

        st.subheader("1. Running model benchmark")
        benchmark_results = run_benchmark(
            uploaded_video=uploaded_video,
            video_path=video_path,
            video_info=video_info,
            selected_profiles=selected_profiles,
            target_classes=parse_target_classes(target_classes_text),
            selected_stresses=selected_stresses,
            stress_levels=stress_levels,
            settings=settings,
        )

        comparison_df = normalize_comparison_df(benchmark_results["comparison_df"])
        stress_df = benchmark_results["stress_summary_df"]
        recommendations_df = benchmark_results["recommendations_df"]

        st.subheader("2. Generating presentation report")
        txt_path, html_path = save_demo_reports(comparison_df, stress_df, recommendations_df)
        st.write(f"Presentation summary: `{txt_path}`")
        st.write(f"Presentation HTML: `{html_path}`")

        st.subheader("3. Creating failure evidence pack")
        failures = load_benchmark_failures()
        evidence_result = create_evidence_pack(failures)
        st.write(f"Evidence pack: `{evidence_result['zip_path']}`")

        st.subheader("4. Packaging final demo output")
        final_package = create_final_demo_package(
            settings=settings,
            video_name=uploaded_video.name,
            comparison_df=comparison_df,
            stress_df=stress_df,
            recommendations_df=recommendations_df,
            evidence_result=evidence_result,
        )

        st.session_state["full_demo_results"] = {
            "benchmark_results": benchmark_results,
            "comparison_df": comparison_df,
            "stress_df": stress_df,
            "recommendations_df": recommendations_df,
            "evidence_result": evidence_result,
            "final_package": final_package,
        }

    except Exception as error:
        st.error(f"Demo pipeline failed: {error}")
        st.exception(error)

if st.session_state.get("full_demo_results"):
    data = st.session_state["full_demo_results"]
    render_package_result(
        package=data["final_package"],
        comparison_df=data["comparison_df"],
        stress_df=data["stress_df"],
        evidence_result=data["evidence_result"],
    )

    with st.expander("Show detailed benchmark output"):
        render_benchmark_results(data["benchmark_results"])
else:
    st.info("For your live demo, use **Fast Judge Demo** first. After you confirm it works, use Standard Demo if time allows. ✨")
