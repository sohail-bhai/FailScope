import pandas as pd


RECOMMENDATION_COLUMNS = [
    "priority",
    "stress_type",
    "finding",
    "recommendation",
]


ADVICE = {
    "blur": "Add motion-blur augmentation, use sharper training examples, and prefer cameras with faster shutter speed or better focus.",
    "low_light": "Collect dark-room and night-time examples, improve lighting, tune exposure, or use cameras with better low-light performance.",
    "glare": "Collect glare/reflection examples, avoid direct light facing the camera, and consider HDR or camera repositioning.",
    "occlusion": "Collect partially blocked object examples, add occlusion augmentation, and consider multiple camera angles.",
    "camera_shake": "Stabilize the camera, reduce vibration, and train with rotation/translation augmentation.",
    "compression": "Train with compressed CCTV/mobile footage, raise input quality, or avoid over-compressed video streams.",
    "noise": "Collect noisy/low-light camera samples and add sensor-noise augmentation during training.",
    "distance": "Collect far-away and low-resolution examples, use higher camera resolution, or place cameras closer to the target area.",
}


def _priority(score):
    if score < 40:
        return "High"
    if score < 65:
        return "Medium"
    return "Low"


def generate_recommendations(summary_df: pd.DataFrame, overall: dict, baseline_quality: dict | None = None) -> pd.DataFrame:
    """Generate human-readable improvement suggestions from robustness and baseline-quality metrics."""
    rows = []
    baseline_quality = baseline_quality or {}

    coverage = baseline_quality.get("baseline_coverage_rate")
    baseline_score = float(baseline_quality.get("baseline_quality_score", 0.0) or 0.0)
    avg_baseline_conf = float(baseline_quality.get("average_baseline_confidence", 0.0) or 0.0)
    scoring_mode = baseline_quality.get("mode", "robustness-only")

    if scoring_mode == "coverage-aware" and coverage is not None:
        if float(coverage) < 50:
            rows.append(
                {
                    "priority": "High",
                    "stress_type": "baseline",
                    "finding": f"Baseline coverage is only {float(coverage):.2f}%. The model is missing objects even before stress is applied.",
                    "recommendation": "Improve the detector first: use a better model/custom training, collect more clean examples, check target class selection, and verify camera angle.",
                }
            )
        elif float(coverage) < 75:
            rows.append(
                {
                    "priority": "Medium",
                    "stress_type": "baseline",
                    "finding": f"Baseline coverage is {float(coverage):.2f}%, so clean-video detection is not fully reliable.",
                    "recommendation": "Add more clean training examples and test with a higher-capacity model before relying on stress-test results.",
                }
            )

    if baseline_score < 50 and avg_baseline_conf < 0.50:
        rows.append(
            {
                "priority": "High",
                "stress_type": "baseline_confidence",
                "finding": f"Average baseline confidence is low ({avg_baseline_conf:.2f}).",
                "recommendation": "The model may not fit this video/class well. Try a stronger/custom model, lower camera distance, or improve image quality.",
            }
        )

    if summary_df is None or summary_df.empty:
        rows.append(
            {
                "priority": "High",
                "stress_type": "stress_testing",
                "finding": "No stress comparison rows were available.",
                "recommendation": "Check that baseline detections exist, select the correct target class, and use at least one stress condition.",
            }
        )
        return pd.DataFrame(rows, columns=RECOMMENDATION_COLUMNS)

    grouped = summary_df.groupby("stress_type", dropna=False)["robustness_score"].mean().sort_values()

    for stress_type, score in grouped.items():
        stress_type = str(stress_type)
        if score >= 75:
            continue

        rows.append(
            {
                "priority": _priority(score),
                "stress_type": stress_type,
                "finding": f"Average robustness under {stress_type} is {score:.2f}/100.",
                "recommendation": ADVICE.get(
                    stress_type,
                    "Collect more examples for this failure condition and include similar augmentation during model training.",
                ),
            }
        )

    final_score = float(overall.get("final_score", 0.0)) if overall else 0.0

    if final_score < 50:
        rows.insert(
            0,
            {
                "priority": "High",
                "stress_type": "overall",
                "finding": f"Final reliability score is {final_score:.2f}/100, which is weak for deployment.",
                "recommendation": "Do not deploy yet. Improve baseline detection and weakest stress conditions first, then re-test with FailScope.",
            },
        )
    elif final_score < 65:
        rows.insert(
            0,
            {
                "priority": "Medium",
                "stress_type": "overall",
                "finding": f"Final reliability score is {final_score:.2f}/100, which is risky.",
                "recommendation": "Use the model only in controlled conditions until weak baseline/stress cases improve.",
            },
        )

    if not rows:
        rows.append(
            {
                "priority": "Low",
                "stress_type": "overall",
                "finding": "The model stayed reasonably stable across the selected tests.",
                "recommendation": "For stronger proof, test harder stress levels, more videos, and set expected objects per frame so weak models are penalized properly.",
            }
        )

    return pd.DataFrame(rows, columns=RECOMMENDATION_COLUMNS)
