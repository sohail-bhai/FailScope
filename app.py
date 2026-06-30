from pathlib import Path
import shutil
import zipfile

import cv2
import pandas as pd
import streamlit as st

from src.detector import YOLODetector, draw_detections
from src.video_utils import save_uploaded_file, get_video_info, sampled_frames
from src.stress_engine import apply_stress, get_available_stresses, get_stress_label
from src.matcher import match_detections, MATCH_RESULT_COLUMNS
from src.metrics import (
    summarize_matches,
    calculate_baseline_quality,
    baseline_quality_to_dataframe,
    calculate_overall_reliability,
    SUMMARY_COLUMNS,
)
from src.recommendations import generate_recommendations, RECOMMENDATION_COLUMNS
from src.report_engine import build_reliability_report
from src.model_profiles import get_model_profiles, resolve_model_profile, model_profiles_to_rows
from src.dashboard_charts import render_single_model_graphs


INPUT_DIR = Path("inputs/uploaded")
BASELINE_FRAME_DIR = Path("outputs/baseline_frames")
STRESSED_FRAME_DIR = Path("outputs/stressed_frames")
FAILURE_DIR = Path("outputs/failures")
REPORT_DIR = Path("outputs/reports")

OUTPUT_FOLDERS = [
    INPUT_DIR,
    BASELINE_FRAME_DIR,
    STRESSED_FRAME_DIR,
    FAILURE_DIR,
    REPORT_DIR,
]

DETECTION_COLUMNS = [
    "frame_number",
    "condition",
    "stress_type",
    "stress_level",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
]

for folder in OUTPUT_FOLDERS:
    folder.mkdir(parents=True, exist_ok=True)


@st.cache_resource
def load_detector(model_path: str):
    return YOLODetector(model_path=model_path)


def initialize_state():
    if "failscope_results" not in st.session_state:
        st.session_state["failscope_results"] = None


def clear_previous_outputs():
    for folder in [BASELINE_FRAME_DIR, STRESSED_FRAME_DIR, FAILURE_DIR, REPORT_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
        for path in folder.iterdir():
            if path.name == ".gitkeep":
                continue
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)


def detections_to_dataframe(detections, condition="baseline", stress_type="none", stress_level=0):
    rows = []

    for det in detections:
        rows.append(
            {
                "frame_number": det.frame_number,
                "condition": condition,
                "stress_type": stress_type,
                "stress_level": stress_level,
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": round(det.confidence, 4),
                "x1": round(det.x1, 2),
                "y1": round(det.y1, 2),
                "x2": round(det.x2, 2),
                "y2": round(det.y2, 2),
            }
        )

    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)


def save_preview_image(frame, detections, output_path, color=(0, 255, 0)):
    drawn = draw_detections(frame, detections, color=color)
    cv2.imwrite(str(output_path), drawn)


def save_failure_image(original_frame, stressed_frame, baseline_detections, stressed_detections, output_path):
    original_drawn = draw_detections(original_frame, baseline_detections, color=(0, 255, 0))
    stressed_drawn = draw_detections(stressed_frame, stressed_detections, color=(0, 0, 255))

    height = min(original_drawn.shape[0], stressed_drawn.shape[0])
    original_width = int(original_drawn.shape[1] * height / original_drawn.shape[0])
    stressed_width = int(stressed_drawn.shape[1] * height / stressed_drawn.shape[0])

    original_resized = cv2.resize(original_drawn, (original_width, height))
    stressed_resized = cv2.resize(stressed_drawn, (stressed_width, height))

    combined = cv2.hconcat([original_resized, stressed_resized])
    cv2.imwrite(str(output_path), combined)


def dataframe_to_csv_bytes(dataframe):
    return dataframe.to_csv(index=False).encode("utf-8")


def make_output_zip(zip_path):
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for folder, arc_prefix in [
            (REPORT_DIR, "reports"),
            (FAILURE_DIR, "failures"),
            (BASELINE_FRAME_DIR, "baseline_frames"),
            (STRESSED_FRAME_DIR, "stressed_frames"),
        ]:
            if not folder.exists():
                continue
            for path in folder.rglob("*"):
                if not path.is_file():
                    continue
                if path.resolve() == zip_path.resolve():
                    continue
                zip_file.write(path, arcname=f"{arc_prefix}/{path.relative_to(folder)}")

    return zip_path


def run_failscope_test(
    uploaded_video,
    video_path,
    video_info,
    detector,
    settings,
):
    if settings["clear_outputs"]:
        clear_previous_outputs()

    frames = list(sampled_frames(video_path, int(settings["frame_step"]), int(settings["max_frames"])))

    if not frames:
        raise ValueError("No frames were sampled. Try reducing frame_step.")

    baseline_rows = []
    stressed_rows = []
    match_rows = []
    baseline_preview_paths = []
    stressed_preview_paths = []
    failure_paths = []

    stress_levels = settings["stress_levels"]
    selected_stresses = settings["selected_stresses"]

    progress = st.progress(0)
    status = st.empty()

    total_work = len(frames) * (1 + len(selected_stresses) * len(stress_levels))
    completed_work = 0

    for frame_index, (frame_number, frame) in enumerate(frames, start=1):
        status.write(
            f"Baseline detection: sampled frame {frame_index}/{len(frames)} | "
            f"actual video frame {frame_number}"
        )

        baseline_detections = detector.detect_frame(
            frame=frame,
            frame_number=frame_number,
            confidence_threshold=settings["detection_confidence"],
            target_classes=settings["target_classes"],
        )

        baseline_df_part = detections_to_dataframe(
            baseline_detections,
            condition="baseline",
            stress_type="none",
            stress_level=0,
        )
        baseline_rows.extend(baseline_df_part.to_dict("records"))

        if len(baseline_preview_paths) < int(settings["preview_limit"]):
            preview_path = BASELINE_FRAME_DIR / f"baseline_frame_{frame_number}.jpg"
            save_preview_image(frame, baseline_detections, preview_path, color=(0, 255, 0))
            baseline_preview_paths.append(str(preview_path))

        completed_work += 1
        progress.progress(min(completed_work / total_work, 1.0))

        for stress_type in selected_stresses:
            for stress_level in stress_levels:
                status.write(
                    f"Stress detection: {get_stress_label(stress_type)} level {stress_level} | "
                    f"sampled frame {frame_index}/{len(frames)} | actual frame {frame_number}"
                )

                stressed_frame = apply_stress(frame, stress_type, stress_level)

                stressed_detections = detector.detect_frame(
                    frame=stressed_frame,
                    frame_number=frame_number,
                    confidence_threshold=settings["detection_confidence"],
                    target_classes=settings["target_classes"],
                )

                stressed_df_part = detections_to_dataframe(
                    stressed_detections,
                    condition="stressed",
                    stress_type=stress_type,
                    stress_level=stress_level,
                )
                stressed_rows.extend(stressed_df_part.to_dict("records"))

                current_match_rows = match_detections(
                    baseline_detections=baseline_detections,
                    stressed_detections=stressed_detections,
                    stress_type=stress_type,
                    stress_level=stress_level,
                    iou_threshold=settings["iou_threshold"],
                    survival_confidence_threshold=settings["survival_confidence"],
                )
                match_rows.extend(current_match_rows)

                if len(stressed_preview_paths) < int(settings["preview_limit"]):
                    preview_path = STRESSED_FRAME_DIR / f"{stress_type}_L{stress_level}_frame_{frame_number}.jpg"
                    save_preview_image(stressed_frame, stressed_detections, preview_path, color=(0, 0, 255))
                    stressed_preview_paths.append(
                        {
                            "stress_type": stress_type,
                            "stress_level": stress_level,
                            "path": str(preview_path),
                        }
                    )

                failed_here = [row for row in current_match_rows if row["status"] == "failed"]
                if failed_here and len(failure_paths) < int(settings["failure_image_limit"]):
                    failure_path = FAILURE_DIR / f"failure_{stress_type}_L{stress_level}_frame_{frame_number}.jpg"
                    save_failure_image(
                        original_frame=frame,
                        stressed_frame=stressed_frame,
                        baseline_detections=baseline_detections,
                        stressed_detections=stressed_detections,
                        output_path=failure_path,
                    )
                    failure_paths.append(str(failure_path))

                completed_work += 1
                progress.progress(min(completed_work / total_work, 1.0))

    progress.progress(1.0)
    status.write("FailScope test completed.")

    baseline_df = pd.DataFrame(baseline_rows, columns=DETECTION_COLUMNS)
    stressed_df = pd.DataFrame(stressed_rows, columns=DETECTION_COLUMNS)
    match_df = pd.DataFrame(match_rows, columns=MATCH_RESULT_COLUMNS)
    summary_df = summarize_matches(match_df)

    baseline_quality = calculate_baseline_quality(
        baseline_df=baseline_df,
        sampled_frame_count=len(frames),
        expected_objects_per_frame=settings["expected_objects_per_frame"],
    )
    baseline_quality_df = baseline_quality_to_dataframe(baseline_quality)

    overall = calculate_overall_reliability(summary_df, baseline_quality=baseline_quality)
    recommendations_df = generate_recommendations(summary_df, overall, baseline_quality=baseline_quality)

    baseline_csv_path = REPORT_DIR / "failscope_baseline_detections.csv"
    stressed_csv_path = REPORT_DIR / "failscope_stressed_detections.csv"
    match_csv_path = REPORT_DIR / "failscope_match_results.csv"
    summary_csv_path = REPORT_DIR / "failscope_stress_summary.csv"
    baseline_quality_csv_path = REPORT_DIR / "failscope_baseline_quality.csv"
    recommendations_csv_path = REPORT_DIR / "failscope_recommendations.csv"
    report_path = REPORT_DIR / "failscope_reliability_report.txt"
    output_zip_path = REPORT_DIR / "failscope_outputs.zip"

    baseline_df.to_csv(baseline_csv_path, index=False)
    stressed_df.to_csv(stressed_csv_path, index=False)
    match_df.to_csv(match_csv_path, index=False)
    summary_df.to_csv(summary_csv_path, index=False)
    baseline_quality_df.to_csv(baseline_quality_csv_path, index=False)
    recommendations_df.to_csv(recommendations_csv_path, index=False)

    report_text = build_reliability_report(
        video_name=uploaded_video.name,
        video_info=video_info,
        settings={key: value for key, value in settings.items() if key != "clear_outputs"},
        baseline_df=baseline_df,
        stressed_df=stressed_df,
        match_df=match_df,
        summary_df=summary_df,
        recommendations_df=recommendations_df,
        overall=overall,
        baseline_quality=baseline_quality,
    )
    report_path.write_text(report_text, encoding="utf-8")
    make_output_zip(output_zip_path)

    return {
        "video_name": uploaded_video.name,
        "video_info": video_info,
        "settings": settings,
        "baseline_df": baseline_df,
        "stressed_df": stressed_df,
        "match_df": match_df,
        "summary_df": summary_df,
        "baseline_quality_df": baseline_quality_df,
        "recommendations_df": recommendations_df,
        "overall": overall,
        "baseline_quality": baseline_quality,
        "report_text": report_text,
        "baseline_preview_paths": baseline_preview_paths,
        "stressed_preview_paths": stressed_preview_paths,
        "failure_paths": failure_paths,
        "output_zip_path": str(output_zip_path),
    }


def render_download_button(label, data, file_name, mime, key):
    st.download_button(
        label=label,
        data=data,
        file_name=file_name,
        mime=mime,
        key=key,
    )


def render_results(results):
    if not results:
        return

    baseline_df = results["baseline_df"]
    stressed_df = results["stressed_df"]
    match_df = results["match_df"]
    summary_df = results["summary_df"]
    baseline_quality_df = results["baseline_quality_df"]
    recommendations_df = results["recommendations_df"]
    overall = results["overall"]
    baseline_quality = results["baseline_quality"]
    settings = results.get("settings", {})

    st.divider()
    st.header("Reliability Result")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Final Score", f"{overall['final_score']:.2f}/100")
    col2.metric("Status", overall["label"])
    col3.metric("Avg Robustness", f"{overall.get('average_robustness_score', 0):.2f}/100")
    col4.metric("Avg Failure", f"{overall['average_failure_rate']:.2f}%")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Baseline Quality", f"{baseline_quality.get('baseline_quality_score', 0):.2f}/100")
    coverage = baseline_quality.get("baseline_coverage_rate")
    col6.metric("Baseline Coverage", "N/A" if coverage is None else f"{coverage:.2f}%")
    col7.metric("Baseline Detections", len(baseline_df))
    col8.metric("Failure Images", len(results["failure_paths"]))

    st.caption(
        f"Model profile: {settings.get('model_profile', 'N/A')} | "
        f"Model path: {settings.get('model_path', 'N/A')} | "
        f"Scoring mode: {overall.get('scoring_mode', 'robustness-only')} | "
        f"Weakest stress: {overall['weakest_stress']} | Strongest stress: {overall['strongest_stress']}"
    )

    if overall.get("scoring_mode") == "robustness-only":
        st.warning(
            "This is a robustness-only score. To test weak models properly, set "
            "Expected objects per sampled frame above 0 before running the test."
        )

    render_single_model_graphs(
        summary_df=summary_df,
        baseline_quality=baseline_quality,
        overall=overall,
        match_df=match_df,
        baseline_df=baseline_df,
    )

    st.subheader("Baseline Quality")
    st.dataframe(baseline_quality_df, use_container_width=True)

    st.subheader("Stress Robustness Summary")
    if summary_df.empty:
        st.warning("No baseline detections were found, so stress robustness could not be calculated.")
    else:
        st.dataframe(summary_df, use_container_width=True)
        chart_df = summary_df.copy()
        chart_df["stress_case"] = chart_df["stress_type"].astype(str) + " L" + chart_df["stress_level"].astype(str)
        st.bar_chart(chart_df.set_index("stress_case")["robustness_score"])

    st.subheader("Recommendations")
    st.dataframe(recommendations_df, use_container_width=True)

    st.subheader("Download Reports")
    st.caption("Downloads are now kept in session, so clicking a download button will not make your results disappear.")

    download_col1, download_col2, download_col3 = st.columns(3)
    with download_col1:
        render_download_button(
            "Baseline CSV",
            dataframe_to_csv_bytes(baseline_df),
            "failscope_baseline_detections.csv",
            "text/csv",
            "download_baseline_csv",
        )
        render_download_button(
            "Match Results CSV",
            dataframe_to_csv_bytes(match_df),
            "failscope_match_results.csv",
            "text/csv",
            "download_match_csv",
        )
    with download_col2:
        render_download_button(
            "Stressed CSV",
            dataframe_to_csv_bytes(stressed_df),
            "failscope_stressed_detections.csv",
            "text/csv",
            "download_stressed_csv",
        )
        render_download_button(
            "Stress Summary CSV",
            dataframe_to_csv_bytes(summary_df),
            "failscope_stress_summary.csv",
            "text/csv",
            "download_summary_csv",
        )
    with download_col3:
        render_download_button(
            "Baseline Quality CSV",
            dataframe_to_csv_bytes(baseline_quality_df),
            "failscope_baseline_quality.csv",
            "text/csv",
            "download_baseline_quality_csv",
        )
        render_download_button(
            "Recommendations CSV",
            dataframe_to_csv_bytes(recommendations_df),
            "failscope_recommendations.csv",
            "text/csv",
            "download_recommendations_csv",
        )

    report_col1, report_col2 = st.columns(2)
    with report_col1:
        render_download_button(
            "Reliability Report TXT",
            results["report_text"].encode("utf-8"),
            "failscope_reliability_report.txt",
            "text/plain",
            "download_report_txt",
        )
    with report_col2:
        zip_path = Path(results["output_zip_path"])
        if zip_path.exists():
            render_download_button(
                "Download All Outputs ZIP",
                zip_path.read_bytes(),
                "failscope_outputs.zip",
                "application/zip",
                "download_all_outputs_zip",
            )
        else:
            st.info("Output ZIP is not available yet.")

    with st.expander("Baseline Detection Table"):
        if baseline_df.empty:
            st.info("No baseline detections found.")
        else:
            st.dataframe(baseline_df, use_container_width=True)

    with st.expander("Stressed Detection Table"):
        if stressed_df.empty:
            st.info("No stressed detections found.")
        else:
            st.dataframe(stressed_df, use_container_width=True)

    with st.expander("Object Matching Table"):
        if match_df.empty:
            st.info("No match rows found.")
        else:
            st.dataframe(match_df, use_container_width=True)

    st.subheader("Baseline Preview Frames")
    baseline_preview_paths = [Path(path) for path in results["baseline_preview_paths"]]
    if baseline_preview_paths:
        cols = st.columns(3)
        for index, path in enumerate(baseline_preview_paths):
            if not path.exists():
                continue
            with cols[index % 3]:
                st.image(str(path), caption=path.name, use_container_width=True)
    else:
        st.info("No baseline preview frames available.")

    st.subheader("Stressed Preview Frames")
    stressed_preview_paths = results["stressed_preview_paths"]
    if stressed_preview_paths:
        cols = st.columns(3)
        for index, item in enumerate(stressed_preview_paths):
            path = Path(item["path"])
            if not path.exists():
                continue
            with cols[index % 3]:
                st.image(
                    str(path),
                    caption=f"{get_stress_label(item['stress_type'])} L{item['stress_level']} | {path.name}",
                    use_container_width=True,
                )
    else:
        st.info("No stressed preview frames available.")

    st.subheader("Failure Gallery")
    failure_paths = [Path(path) for path in results["failure_paths"]]
    if failure_paths:
        cols = st.columns(2)
        for index, path in enumerate(failure_paths):
            if not path.exists():
                continue
            with cols[index % 2]:
                st.image(str(path), caption=path.name, use_container_width=True)
    else:
        st.success("No failure images were generated for this run.")


def main():
    initialize_state()

    st.set_page_config(
        page_title="FailScope CV",
        page_icon="🎥",
        layout="wide",
    )

    st.title("FailScope CV")
    st.subheader("Computer Vision Reliability Stress Testing")

    st.markdown(
        """
        FailScope tests whether an object detection model still works when video quality becomes bad.
        It runs baseline detection, applies real-world visual stress, re-detects, compares results using IoU,
        calculates robustness, checks baseline quality, saves failures, and generates recommendations.
        """
    )

    with st.sidebar:
        st.header("Model Settings")

        model_profiles = get_model_profiles()
        model_profile_names = [profile["name"] for profile in model_profiles]

        model_profile_name = st.selectbox(
            "Model profile",
            options=model_profile_names,
            index=0,
            help="Choose Strong, Medium, Weak, or Custom. Put your .pt files inside the models folders.",
        )

        custom_model_path = ""
        if model_profile_name == "Custom Model Path":
            custom_model_path = st.text_input(
                "Custom YOLO model path",
                value="",
                placeholder="Example: models/custom/my_model.pt",
            )

        model_resolution = resolve_model_profile(model_profile_name, custom_model_path)
        model_path = model_resolution["model_path"]

        st.caption(f"Profile: {model_resolution['profile_name']}")
        st.code(model_path or "No model selected", language="text")

        if model_resolution["status"] == "ready":
            st.success(model_resolution["note"])
        elif model_resolution["status"] == "demo_fallback":
            st.warning(model_resolution["note"])
        else:
            st.error(model_resolution["note"])

        with st.expander("Model folder map"):
            st.dataframe(pd.DataFrame(model_profiles_to_rows()), use_container_width=True)

        detection_confidence = st.slider(
            "YOLO detection confidence",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Lower value keeps weak detections so FailScope can measure confidence drop.",
        )

        survival_confidence = st.slider(
            "Survival confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.40,
            step=0.05,
            help="A stressed detection must be above this confidence to count as survived.",
        )

        iou_threshold = st.slider(
            "IoU match threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="A stressed box must overlap the original box enough to count as the same object.",
        )

        st.divider()
        st.header("Baseline Quality Gate")

        expected_objects_per_frame = st.number_input(
            "Expected objects per sampled frame",
            min_value=0.0,
            max_value=100.0,
            value=1.0,
            step=0.5,
            help="Set this to the expected visible objects. Example: if one person should appear in every sampled frame, keep 1. Set 0 for robustness-only mode.",
        )

        st.divider()
        st.header("Video Sampling")

        frame_step = st.number_input(
            "Process every Nth frame",
            min_value=1,
            max_value=120,
            value=15,
            step=1,
        )

        max_frames = st.number_input(
            "Maximum sampled frames",
            min_value=1,
            max_value=300,
            value=20,
            step=1,
        )

        st.divider()
        st.header("Stress Settings")

        test_strength = st.selectbox(
            "Testing strength preset",
            options=["Quick", "Standard", "Hard", "Extreme"],
            index=1,
            help="Hard/Extreme use more stress types and level 3 to expose weak models.",
        )

        available_stresses = get_available_stresses()
        preset_defaults = {
            "Quick": ["blur", "low_light", "occlusion"],
            "Standard": ["blur", "low_light", "occlusion", "camera_shake"],
            "Hard": ["blur", "low_light", "glare", "occlusion", "camera_shake", "compression", "distance"],
            "Extreme": available_stresses,
        }
        default_stresses = [stress for stress in preset_defaults[test_strength] if stress in available_stresses]
        default_max_level = {"Quick": 1, "Standard": 2, "Hard": 3, "Extreme": 3}[test_strength]

        selected_stresses = st.multiselect(
            "Select stress tests",
            options=available_stresses,
            default=default_stresses,
            format_func=get_stress_label,
        )

        max_stress_level = st.slider(
            "Maximum stress level",
            min_value=1,
            max_value=3,
            value=default_max_level,
            step=1,
            help="Level 1 is mild, level 2 is medium, level 3 is strong.",
        )

        preview_limit = st.number_input(
            "Preview image limit",
            min_value=3,
            max_value=60,
            value=12,
            step=3,
        )

        failure_image_limit = st.number_input(
            "Failure image save limit",
            min_value=0,
            max_value=200,
            value=40,
            step=5,
        )

        clear_outputs = st.checkbox("Clear previous outputs before run", value=True)

        if st.button("Clear current dashboard results"):
            st.session_state["failscope_results"] = None
            st.success("Dashboard results cleared. Saved files are still in outputs/ unless you run with clear outputs enabled.")

    with st.expander("How to test strong / medium / weak models"):
        st.markdown(
            """
            Model profile setup:

            - **Strong Model** expects `models/strong/strong_model.pt`. If missing, demo fallback uses `yolov8s.pt`.
            - **Medium Model** expects `models/medium/medium_model.pt`. If missing, demo fallback uses `yolov8n.pt`.
            - **Weak Model** expects `models/weak/weak_model.pt`. No fake fallback is used, because the weak model should be genuinely weak.
            - **Custom Model Path** lets you type any `.pt` file path manually.

            To expose a weak model properly:

            1. Set **Expected objects per sampled frame** correctly. If one person should appear in every sampled frame, use `1`.
            2. Use **Hard** or **Extreme** testing strength.
            3. Keep **Maximum stress level = 3**.
            4. Raise **survival confidence threshold** to `0.50` or `0.60` for stricter testing.
            5. Use difficult videos: dark room, far camera, motion, crowding, compression, and occlusion.

            Without expected-object information or ground truth, no system can know how many objects the model missed. That is why this version includes the baseline quality gate.
            """
        )

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded_video is None:
        if st.session_state["failscope_results"] is None:
            st.info("Upload a video to begin FailScope testing.")
            return
        st.info("Showing previous results from this session. Upload a new video and run again to replace them.")
        render_results(st.session_state["failscope_results"])
        return

    video_path = save_uploaded_file(uploaded_video, INPUT_DIR)
    st.success(f"Video uploaded: {uploaded_video.name}")

    try:
        video_info = get_video_info(video_path)
    except Exception as error:
        st.error(f"Could not read video: {error}")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Frames", video_info["frame_count"])
    col2.metric("FPS", f"{video_info['fps']:.2f}")
    col3.metric("Width", video_info["width"])
    col4.metric("Height", video_info["height"])

    if not model_resolution["is_available"]:
        st.error(
            "Selected model is not ready. Place the required .pt file in the shown folder, "
            "or select another model profile."
        )
        return

    try:
        detector = load_detector(model_path)
    except Exception as error:
        st.error(f"Could not load YOLO model. Error: {error}")
        st.info("If this is a demo fallback like yolov8s.pt/yolov8n.pt, make sure the model can be downloaded once or already exists in your cache.")
        return

    available_classes = detector.get_class_names()
    default_classes = ["person"] if "person" in available_classes else []

    target_classes = st.multiselect(
        "Select target classes",
        options=available_classes,
        default=default_classes,
        help="For phone detection, select cell phone. For general testing, use person.",
    )

    stress_levels = list(range(1, int(max_stress_level) + 1))
    planned_runs = int(max_frames) * (1 + len(selected_stresses) * len(stress_levels))

    st.info(
        f"Planned YOLO runs: about {planned_runs}. "
        "If this is slow, reduce max frames, selected stresses, or stress level."
    )

    run_button = st.button("Run FailScope Test", type="primary")

    if run_button:
        if not selected_stresses:
            st.warning("Select at least one stress test.")
            return

        settings = {
            "model_profile": model_resolution["profile_name"],
            "model_path": model_path,
            "model_configured_path": model_resolution["configured_path"],
            "model_status": model_resolution["status"],
            "model_used_fallback": model_resolution["used_fallback"],
            "model_note": model_resolution["note"],
            "detection_confidence": float(detection_confidence),
            "survival_confidence": float(survival_confidence),
            "iou_threshold": float(iou_threshold),
            "expected_objects_per_frame": float(expected_objects_per_frame),
            "frame_step": int(frame_step),
            "max_frames": int(max_frames),
            "target_classes": target_classes if target_classes else [],
            "test_strength": test_strength,
            "selected_stresses": selected_stresses,
            "stress_levels": stress_levels,
            "preview_limit": int(preview_limit),
            "failure_image_limit": int(failure_image_limit),
            "clear_outputs": bool(clear_outputs),
        }

        try:
            results = run_failscope_test(
                uploaded_video=uploaded_video,
                video_path=video_path,
                video_info=video_info,
                detector=detector,
                settings=settings,
            )
        except Exception as error:
            st.error(f"FailScope test failed: {error}")
            return

        st.session_state["failscope_results"] = results

    if st.session_state["failscope_results"] is not None:
        render_results(st.session_state["failscope_results"])


if __name__ == "__main__":
    main()
