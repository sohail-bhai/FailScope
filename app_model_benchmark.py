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
    calculate_overall_reliability,
)
from src.recommendations import generate_recommendations
from src.model_profiles import get_model_profiles, resolve_model_profile
from src.dashboard_charts import render_benchmark_graphs


INPUT_DIR = Path("inputs/uploaded")
BENCHMARK_DIR = Path("outputs/model_benchmark")

INPUT_DIR.mkdir(parents=True, exist_ok=True)
BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)


DETECTION_COLUMNS = [
    "model_profile",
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


def initialize_state():
    if "benchmark_results" not in st.session_state:
        st.session_state["benchmark_results"] = None


@st.cache_resource
def load_detector(model_path: str):
    return YOLODetector(model_path=model_path)


def clean_benchmark_outputs():
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    for path in BENCHMARK_DIR.iterdir():
        if path.name == ".gitkeep":
            continue
        if path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()


def slugify(text: str) -> str:
    return (
        text.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("-", "_")
    )


def save_benchmark_failure_image(original_frame, stressed_frame, baseline_detections, stressed_detections, output_path):
    original_drawn = draw_detections(original_frame, baseline_detections, color=(0, 255, 0))
    stressed_drawn = draw_detections(stressed_frame, stressed_detections, color=(0, 0, 255))

    height = min(original_drawn.shape[0], stressed_drawn.shape[0])
    original_width = int(original_drawn.shape[1] * height / original_drawn.shape[0])
    stressed_width = int(stressed_drawn.shape[1] * height / stressed_drawn.shape[0])

    original_resized = cv2.resize(original_drawn, (original_width, height))
    stressed_resized = cv2.resize(stressed_drawn, (stressed_width, height))

    combined = cv2.hconcat([original_resized, stressed_resized])
    cv2.imwrite(str(output_path), combined)


def detections_to_rows(profile_name, detections, condition, stress_type="none", stress_level=0):
    rows = []

    for det in detections:
        rows.append(
            {
                "model_profile": profile_name,
                "frame_number": det.frame_number,
                "condition": condition,
                "stress_type": stress_type,
                "stress_level": int(stress_level),
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": round(det.confidence, 4),
                "x1": round(det.x1, 2),
                "y1": round(det.y1, 2),
                "x2": round(det.x2, 2),
                "y2": round(det.y2, 2),
            }
        )

    return rows


def parse_target_classes(text):
    if not text.strip():
        return []
    return [item.strip() for item in text.split(",") if item.strip()]


def benchmark_one_model(
    profile_name,
    model_path,
    frames,
    video_name,
    video_info,
    target_classes,
    selected_stresses,
    stress_levels,
    detection_confidence,
    survival_confidence,
    iou_threshold,
    expected_objects_per_frame,
    status_box,
):
    detector = load_detector(model_path)

    model_dir = BENCHMARK_DIR / slugify(profile_name)
    failure_dir = model_dir / "failures"
    failure_dir.mkdir(parents=True, exist_ok=True)

    baseline_rows = []
    stressed_rows = []
    match_rows = []
    failure_index_rows = []
    failure_image_limit = 18

    total_work = len(frames) * (1 + len(selected_stresses) * len(stress_levels))
    completed = 0

    progress = st.progress(0)

    for frame_index, (frame_number, frame) in enumerate(frames, start=1):
        status_box.write(
            f"{profile_name}: baseline frame {frame_index}/{len(frames)} "
            f"(actual frame {frame_number})"
        )

        baseline_detections = detector.detect_frame(
            frame=frame,
            frame_number=frame_number,
            confidence_threshold=detection_confidence,
            target_classes=target_classes,
        )

        baseline_rows.extend(
            detections_to_rows(
                profile_name=profile_name,
                detections=baseline_detections,
                condition="baseline",
                stress_type="none",
                stress_level=0,
            )
        )

        completed += 1
        progress.progress(min(completed / total_work, 1.0))

        for stress_type in selected_stresses:
            for stress_level in stress_levels:
                status_box.write(
                    f"{profile_name}: {get_stress_label(stress_type)} L{stress_level} | "
                    f"frame {frame_index}/{len(frames)}"
                )

                stressed_frame = apply_stress(frame, stress_type, stress_level)

                stressed_detections = detector.detect_frame(
                    frame=stressed_frame,
                    frame_number=frame_number,
                    confidence_threshold=detection_confidence,
                    target_classes=target_classes,
                )

                stressed_rows.extend(
                    detections_to_rows(
                        profile_name=profile_name,
                        detections=stressed_detections,
                        condition="stressed",
                        stress_type=stress_type,
                        stress_level=stress_level,
                    )
                )

                current_matches = match_detections(
                    baseline_detections=baseline_detections,
                    stressed_detections=stressed_detections,
                    stress_type=stress_type,
                    stress_level=stress_level,
                    iou_threshold=iou_threshold,
                    survival_confidence_threshold=survival_confidence,
                )

                for row in current_matches:
                    row["model_profile"] = profile_name

                match_rows.extend(current_matches)

                failed_here = [row for row in current_matches if str(row.get("status", "")).lower() == "failed"]
                if failed_here and len(failure_index_rows) < failure_image_limit:
                    failure_path = failure_dir / f"failure_{stress_type}_L{stress_level}_frame_{frame_number}.jpg"
                    save_benchmark_failure_image(
                        original_frame=frame,
                        stressed_frame=stressed_frame,
                        baseline_detections=baseline_detections,
                        stressed_detections=stressed_detections,
                        output_path=failure_path,
                    )

                    for failed_row in failed_here:
                        evidence_row = dict(failed_row)
                        evidence_row["model_profile"] = profile_name
                        evidence_row["evidence_image"] = str(failure_path)
                        failure_index_rows.append(evidence_row)

                completed += 1
                progress.progress(min(completed / total_work, 1.0))

    progress.progress(1.0)

    baseline_df = pd.DataFrame(baseline_rows, columns=DETECTION_COLUMNS)
    stressed_df = pd.DataFrame(stressed_rows, columns=DETECTION_COLUMNS)

    match_columns = ["model_profile"] + MATCH_RESULT_COLUMNS
    match_df = pd.DataFrame(match_rows, columns=match_columns)

    summary_df = summarize_matches(match_df.drop(columns=["model_profile"], errors="ignore"))

    if not summary_df.empty:
        summary_df.insert(0, "model_profile", profile_name)
    else:
        summary_df = pd.DataFrame(columns=["model_profile"] + list(summary_df.columns))

    baseline_quality = calculate_baseline_quality(
        baseline_df=baseline_df,
        sampled_frame_count=len(frames),
        expected_objects_per_frame=expected_objects_per_frame,
    )

    overall = calculate_overall_reliability(summary_df.drop(columns=["model_profile"], errors="ignore"), baseline_quality)

    recommendations_df = generate_recommendations(
        summary_df.drop(columns=["model_profile"], errors="ignore"),
        overall,
        baseline_quality=baseline_quality,
    )

    if not recommendations_df.empty:
        recommendations_df.insert(0, "model_profile", profile_name)

    model_dir.mkdir(parents=True, exist_ok=True)

    failure_index_df = pd.DataFrame(failure_index_rows)
    if not failure_index_df.empty:
        failure_index_df.to_csv(model_dir / "failure_evidence_index.csv", index=False)

    baseline_df.to_csv(model_dir / "baseline_detections.csv", index=False)
    stressed_df.to_csv(model_dir / "stressed_detections.csv", index=False)
    match_df.to_csv(model_dir / "match_results.csv", index=False)
    summary_df.to_csv(model_dir / "stress_summary.csv", index=False)
    recommendations_df.to_csv(model_dir / "recommendations.csv", index=False)

    result_row = {
        "model_profile": profile_name,
        "model_path": model_path,
        "video_name": video_name,
        "final_score": overall["final_score"],
        "label": overall["label"],
        "baseline_quality_score": baseline_quality.get("baseline_quality_score", 0.0),
        "baseline_coverage_rate": baseline_quality.get("baseline_coverage_rate"),
        "baseline_detections": len(baseline_df),
        "expected_total_objects": baseline_quality.get("expected_total_objects"),
        "average_baseline_confidence": baseline_quality.get("average_baseline_confidence"),
        "average_robustness_score": overall.get("average_robustness_score", 0.0),
        "average_survival_rate": overall.get("average_survival_rate", 0.0),
        "average_failure_rate": overall.get("average_failure_rate", 0.0),
        "weakest_stress": overall.get("weakest_stress", "N/A"),
        "strongest_stress": overall.get("strongest_stress", "N/A"),
        "stress_cases_tested": len(summary_df),
        "failure_evidence_images": int(failure_index_df["evidence_image"].nunique()) if not failure_index_df.empty and "evidence_image" in failure_index_df.columns else 0,
        "sampled_frames": len(frames),
        "frame_count": video_info.get("frame_count"),
        "fps": video_info.get("fps"),
        "width": video_info.get("width"),
        "height": video_info.get("height"),
    }

    return {
        "profile_name": profile_name,
        "model_path": model_path,
        "overall": overall,
        "baseline_quality": baseline_quality,
        "baseline_df": baseline_df,
        "stressed_df": stressed_df,
        "match_df": match_df,
        "summary_df": summary_df,
        "recommendations_df": recommendations_df,
        "result_row": result_row,
    }


def make_benchmark_zip(zip_path):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for path in BENCHMARK_DIR.rglob("*"):
            if not path.is_file():
                continue
            if path.resolve() == zip_path.resolve():
                continue
            zip_file.write(path, arcname=str(path.relative_to(BENCHMARK_DIR)))
    return zip_path


def run_benchmark(
    uploaded_video,
    video_path,
    video_info,
    selected_profiles,
    target_classes,
    selected_stresses,
    stress_levels,
    settings,
):
    if settings["clear_outputs"]:
        clean_benchmark_outputs()

    frames = list(sampled_frames(video_path, int(settings["frame_step"]), int(settings["max_frames"])))

    if not frames:
        raise ValueError("No frames were sampled. Try reducing frame_step.")

    results = []
    errors = []

    status_box = st.empty()
    profile_progress = st.progress(0)

    for index, profile_name in enumerate(selected_profiles, start=1):
        resolution = resolve_model_profile(profile_name)

        if not resolution["is_available"]:
            errors.append(
                {
                    "model_profile": profile_name,
                    "error": resolution["note"],
                }
            )
            profile_progress.progress(index / len(selected_profiles))
            continue

        try:
            result = benchmark_one_model(
                profile_name=profile_name,
                model_path=resolution["model_path"],
                frames=frames,
                video_name=uploaded_video.name,
                video_info=video_info,
                target_classes=target_classes,
                selected_stresses=selected_stresses,
                stress_levels=stress_levels,
                detection_confidence=settings["detection_confidence"],
                survival_confidence=settings["survival_confidence"],
                iou_threshold=settings["iou_threshold"],
                expected_objects_per_frame=settings["expected_objects_per_frame"],
                status_box=status_box,
            )
            result["resolution"] = resolution
            results.append(result)
        except Exception as error:
            errors.append(
                {
                    "model_profile": profile_name,
                    "error": str(error),
                }
            )

        profile_progress.progress(index / len(selected_profiles))

    status_box.write("Model benchmark completed.")

    comparison_df = pd.DataFrame([result["result_row"] for result in results])

    if not comparison_df.empty:
        comparison_df = comparison_df.sort_values("final_score", ascending=False)

    stress_summaries = []
    recommendations = []
    for result in results:
        if not result["summary_df"].empty:
            stress_summaries.append(result["summary_df"])
        if not result["recommendations_df"].empty:
            recommendations.append(result["recommendations_df"])

    stress_summary_df = pd.concat(stress_summaries, ignore_index=True) if stress_summaries else pd.DataFrame()
    recommendations_df = pd.concat(recommendations, ignore_index=True) if recommendations else pd.DataFrame()
    errors_df = pd.DataFrame(errors)

    comparison_csv = BENCHMARK_DIR / "failscope_model_comparison.csv"
    stress_csv = BENCHMARK_DIR / "failscope_model_comparison_stress_summary.csv"
    recommendations_csv = BENCHMARK_DIR / "failscope_model_comparison_recommendations.csv"
    errors_csv = BENCHMARK_DIR / "failscope_model_comparison_errors.csv"
    zip_path = BENCHMARK_DIR / "failscope_model_benchmark_outputs.zip"

    comparison_df.to_csv(comparison_csv, index=False)
    stress_summary_df.to_csv(stress_csv, index=False)
    recommendations_df.to_csv(recommendations_csv, index=False)
    errors_df.to_csv(errors_csv, index=False)
    make_benchmark_zip(zip_path)

    return {
        "comparison_df": comparison_df,
        "stress_summary_df": stress_summary_df,
        "recommendations_df": recommendations_df,
        "errors_df": errors_df,
        "results": results,
        "zip_path": str(zip_path),
        "settings": settings,
    }


def dataframe_to_csv_bytes(dataframe):
    return dataframe.to_csv(index=False).encode("utf-8")


def render_benchmark_results(results):
    if not results:
        return

    comparison_df = results["comparison_df"]
    stress_summary_df = results["stress_summary_df"]
    recommendations_df = results["recommendations_df"]
    errors_df = results["errors_df"]

    st.divider()
    st.header("Model Benchmark Result")

    if not errors_df.empty:
        st.warning("Some profiles were skipped or failed.")
        st.dataframe(errors_df, use_container_width=True)

    if comparison_df.empty:
        st.error("No successful model benchmark results were generated.")
        return

    best_row = comparison_df.iloc[0]
    worst_row = comparison_df.iloc[-1]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best Model", best_row["model_profile"])
    col2.metric("Best Score", f"{best_row['final_score']:.2f}/100")
    col3.metric("Weakest Model", worst_row["model_profile"])
    col4.metric("Weakest Score", f"{worst_row['final_score']:.2f}/100")

    st.subheader("Comparison Table")
    st.dataframe(comparison_df, use_container_width=True)

    render_benchmark_graphs(
        comparison_df=comparison_df,
        stress_summary_df=stress_summary_df,
        recommendations_df=recommendations_df,
    )

    chart_df = comparison_df[["model_profile", "final_score"]].copy()
    st.bar_chart(chart_df.set_index("model_profile")["final_score"])

    st.subheader("Stress Summary by Model")
    if stress_summary_df.empty:
        st.info("No stress summary rows were generated.")
    else:
        st.dataframe(stress_summary_df, use_container_width=True)

    st.subheader("Recommendations by Model")
    if recommendations_df.empty:
        st.info("No recommendations were generated.")
    else:
        st.dataframe(recommendations_df, use_container_width=True)

    st.subheader("Download Benchmark Outputs")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.download_button(
            "Download Comparison CSV",
            data=dataframe_to_csv_bytes(comparison_df),
            file_name="failscope_model_comparison.csv",
            mime="text/csv",
        )

    with c2:
        st.download_button(
            "Download Stress Summary CSV",
            data=dataframe_to_csv_bytes(stress_summary_df),
            file_name="failscope_model_comparison_stress_summary.csv",
            mime="text/csv",
        )

    with c3:
        zip_path = Path(results["zip_path"])
        if zip_path.exists():
            st.download_button(
                "Download All Benchmark Outputs",
                data=zip_path.read_bytes(),
                file_name="failscope_model_benchmark_outputs.zip",
                mime="application/zip",
            )
        else:
            st.info("Benchmark ZIP not found.")


def main():
    initialize_state()

    st.set_page_config(
        page_title="FailScope Model Benchmark",
        page_icon="📊",
        layout="wide",
    )

    st.title("FailScope CV — Model Benchmark Mode")
    st.subheader("Compare Strong / Medium / Weak models on the same video")

    st.markdown(
        """
        This mode runs the same video, same frame sampling, same stress settings, and same scoring logic
        across multiple model profiles. Use it for your final demo comparison.
        """
    )

    with st.sidebar:
        st.header("Benchmark Models")

        profiles = [profile["name"] for profile in get_model_profiles() if profile["name"] != "Custom Model Path"]

        selected_profiles = st.multiselect(
            "Select model profiles to compare",
            options=profiles,
            default=[name for name in ["Strong Model", "Medium Model", "Weak Model"] if name in profiles],
        )

        with st.expander("Resolved model paths"):
            rows = []
            for profile_name in profiles:
                resolution = resolve_model_profile(profile_name)
                rows.append(
                    {
                        "profile": profile_name,
                        "model_path": resolution["model_path"],
                        "status": resolution["status"],
                        "available": resolution["is_available"],
                        "note": resolution["note"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.divider()
        st.header("Detection Settings")

        detection_confidence = st.slider(
            "YOLO detection confidence",
            min_value=0.03,
            max_value=0.95,
            value=0.15,
            step=0.01,
            help="Use 0.10–0.20 for fair weak/medium comparison.",
        )

        survival_confidence = st.slider(
            "Survival confidence threshold",
            min_value=0.03,
            max_value=0.95,
            value=0.40,
            step=0.01,
        )

        iou_threshold = st.slider(
            "IoU threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

        target_classes_text = st.text_input(
            "Target classes",
            value="person",
            help="Comma-separated class names. Use person for your current demo.",
        )

        expected_objects_per_frame = st.number_input(
            "Expected objects per sampled frame",
            min_value=0.0,
            max_value=100.0,
            value=1.0,
            step=0.5,
        )

        st.divider()
        st.header("Sampling")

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
            max_value=200,
            value=20,
            step=1,
        )

        st.divider()
        st.header("Stress Settings")

        test_strength = st.selectbox(
            "Testing strength preset",
            options=["Quick", "Standard", "Hard"],
            index=1,
        )

        available_stresses = get_available_stresses()
        presets = {
            "Quick": ["blur", "low_light", "occlusion"],
            "Standard": ["blur", "low_light", "occlusion", "camera_shake"],
            "Hard": ["blur", "low_light", "glare", "occlusion", "camera_shake", "compression", "noise", "distance"],
        }
        default_stresses = [stress for stress in presets[test_strength] if stress in available_stresses]

        selected_stresses = st.multiselect(
            "Stress tests",
            options=available_stresses,
            default=default_stresses,
            format_func=get_stress_label,
        )

        max_stress_level = st.slider(
            "Maximum stress level",
            min_value=1,
            max_value=3,
            value=2 if test_strength == "Standard" else 3,
            step=1,
        )

        clear_outputs = st.checkbox("Clear previous benchmark outputs before run", value=True)

        if st.button("Clear current benchmark results"):
            st.session_state["benchmark_results"] = None
            st.success("Current benchmark dashboard results cleared.")

    uploaded_video = st.file_uploader(
        "Upload the final test video",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded_video is None:
        if st.session_state["benchmark_results"] is not None:
            st.info("Showing previous benchmark results from this session.")
            render_benchmark_results(st.session_state["benchmark_results"])
        else:
            st.info("Upload a video to compare models.")
        return

    video_path = save_uploaded_file(uploaded_video, INPUT_DIR)
    video_info = get_video_info(video_path)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Frames", video_info["frame_count"])
    col2.metric("FPS", f"{video_info['fps']:.2f}")
    col3.metric("Width", video_info["width"])
    col4.metric("Height", video_info["height"])

    stress_levels = list(range(1, int(max_stress_level) + 1))
    planned_runs = len(selected_profiles) * int(max_frames) * (1 + len(selected_stresses) * len(stress_levels))

    st.info(f"Planned YOLO runs: about {planned_runs}. Reduce max frames/stresses if this is slow.")

    if st.button("Run Model Benchmark", type="primary"):
        if not selected_profiles:
            st.warning("Select at least one model profile.")
            return

        if not selected_stresses:
            st.warning("Select at least one stress test.")
            return

        settings = {
            "detection_confidence": float(detection_confidence),
            "survival_confidence": float(survival_confidence),
            "iou_threshold": float(iou_threshold),
            "expected_objects_per_frame": float(expected_objects_per_frame),
            "frame_step": int(frame_step),
            "max_frames": int(max_frames),
            "test_strength": test_strength,
            "selected_stresses": selected_stresses,
            "stress_levels": stress_levels,
            "clear_outputs": bool(clear_outputs),
        }

        try:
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
        except Exception as error:
            st.error(f"Model benchmark failed: {error}")
            return

        st.session_state["benchmark_results"] = benchmark_results

    if st.session_state["benchmark_results"] is not None:
        render_benchmark_results(st.session_state["benchmark_results"])


if __name__ == "__main__":
    main()
