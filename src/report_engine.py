from datetime import datetime


def _fmt_percent(value):
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.2f}%"
    except Exception:
        return "N/A"


def build_reliability_report(
    video_name,
    video_info,
    settings,
    baseline_df,
    stressed_df,
    match_df,
    summary_df,
    recommendations_df,
    overall,
    baseline_quality=None,
):
    """Build a plain-text report that can be downloaded from the dashboard."""
    baseline_quality = baseline_quality or {}
    lines = []

    lines.append("FailScope CV Reliability Report")
    lines.append("=" * 36)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Video: {video_name}")
    lines.append("")

    lines.append("Video Info")
    lines.append("----------")
    for key, value in video_info.items():
        lines.append(f"{key}: {value}")
    lines.append("")

    lines.append("Settings")
    lines.append("--------")
    for key, value in settings.items():
        lines.append(f"{key}: {value}")
    lines.append("")

    lines.append("Baseline Quality")
    lines.append("----------------")
    lines.append(f"Scoring Mode: {baseline_quality.get('mode', 'robustness-only')}")
    lines.append(f"Sampled Frames: {baseline_quality.get('sampled_frames', 0)}")
    lines.append(f"Expected Objects Per Frame: {baseline_quality.get('expected_objects_per_frame', 0)}")
    lines.append(f"Expected Total Objects: {baseline_quality.get('expected_total_objects', 0)}")
    lines.append(f"Baseline Detections: {baseline_quality.get('baseline_detections', len(baseline_df))}")
    lines.append(f"Baseline Coverage: {_fmt_percent(baseline_quality.get('baseline_coverage_rate'))}")
    lines.append(f"Average Baseline Confidence: {baseline_quality.get('average_baseline_confidence', 0):.4f}")
    lines.append(f"Baseline Quality Score: {baseline_quality.get('baseline_quality_score', 0):.2f}/100")
    lines.append("")

    lines.append("Overall Result")
    lines.append("--------------")
    lines.append(f"Final Reliability Score: {overall.get('final_score', 0):.2f}/100")
    lines.append(f"Label: {overall.get('label', 'N/A')}")
    lines.append(f"Average Robustness Score: {overall.get('average_robustness_score', 0):.2f}/100")
    lines.append(f"Average Survival Rate: {overall.get('average_survival_rate', 0):.2f}%")
    lines.append(f"Average Failure Rate: {overall.get('average_failure_rate', 0):.2f}%")
    lines.append(f"Weakest Stress: {overall.get('weakest_stress', 'N/A')}")
    lines.append(f"Strongest Stress: {overall.get('strongest_stress', 'N/A')}")
    lines.append("")

    lines.append("Important Note")
    lines.append("--------------")
    if baseline_quality.get("mode") == "coverage-aware":
        lines.append("Final score includes clean-video baseline coverage, so weak models are penalized if they miss expected objects.")
    else:
        lines.append("Expected objects per frame was 0, so this is a robustness-only score for objects the model already detected.")
        lines.append("To test weak models properly, set Expected objects per sampled frame in the dashboard.")
    lines.append("")

    lines.append("Detection Counts")
    lines.append("----------------")
    lines.append(f"Baseline detections: {len(baseline_df)}")
    lines.append(f"Stressed detections: {len(stressed_df)}")
    lines.append(f"Matched comparison rows: {len(match_df)}")
    lines.append("")

    lines.append("Stress Summary")
    lines.append("--------------")
    if summary_df is None or summary_df.empty:
        lines.append("No stress summary generated.")
    else:
        for _, row in summary_df.iterrows():
            lines.append(
                f"{row['stress_type']} L{int(row['stress_level'])}: "
                f"robustness={row['robustness_score']:.2f}/100, "
                f"survival={row['survival_rate']:.2f}%, "
                f"failure={row['failure_rate']:.2f}%"
            )
    lines.append("")

    lines.append("Recommendations")
    lines.append("---------------")
    if recommendations_df is None or recommendations_df.empty:
        lines.append("No recommendations generated.")
    else:
        for _, row in recommendations_df.iterrows():
            lines.append(f"[{row['priority']}] {row['stress_type']}: {row['finding']}")
            lines.append(f"Advice: {row['recommendation']}")
            lines.append("")

    return "\n".join(lines)
