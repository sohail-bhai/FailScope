import pandas as pd


SUMMARY_COLUMNS = [
    "stress_type",
    "stress_level",
    "baseline_objects",
    "survived_objects",
    "failed_objects",
    "survival_rate",
    "failure_rate",
    "average_baseline_confidence",
    "average_stressed_confidence",
    "average_confidence_drop",
    "localization_quality",
    "confidence_retention",
    "robustness_score",
]


BASELINE_QUALITY_COLUMNS = [
    "sampled_frames",
    "expected_objects_per_frame",
    "expected_total_objects",
    "baseline_detections",
    "baseline_coverage_rate",
    "average_baseline_confidence",
    "baseline_confidence_score",
    "baseline_quality_score",
]


def _safe_mean(series, default=0.0):
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return default
    return float(clean.mean())


def summarize_matches(match_df: pd.DataFrame) -> pd.DataFrame:
    """Convert object-level pass/fail rows into stress-level robustness metrics."""
    if match_df is None or match_df.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    rows = []

    for (stress_type, stress_level), group in match_df.groupby(["stress_type", "stress_level"], dropna=False):
        baseline_objects = len(group)
        survived_objects = int((group["status"] == "survived").sum())
        failed_objects = baseline_objects - survived_objects

        survival_rate = (survived_objects / baseline_objects) * 100 if baseline_objects else 0.0
        failure_rate = 100.0 - survival_rate

        avg_baseline_conf = _safe_mean(group["baseline_confidence"])
        avg_stressed_conf = _safe_mean(group["stressed_confidence"])
        avg_conf_drop = _safe_mean(group["confidence_drop"])

        iou_values = pd.to_numeric(group["iou"], errors="coerce").fillna(0.0)
        localization_quality = float(iou_values.mean() * 100) if not iou_values.empty else 0.0

        baseline_conf = pd.to_numeric(group["baseline_confidence"], errors="coerce").fillna(0.0)
        stressed_conf = pd.to_numeric(group["stressed_confidence"], errors="coerce").fillna(0.0)

        confidence_ratios = []
        for base_conf, stress_conf in zip(baseline_conf, stressed_conf):
            if base_conf <= 0:
                confidence_ratios.append(0.0)
            else:
                confidence_ratios.append(min(stress_conf / base_conf, 1.0))

        confidence_retention = (sum(confidence_ratios) / len(confidence_ratios)) * 100 if confidence_ratios else 0.0

        robustness_score = (
            0.65 * survival_rate
            + 0.25 * confidence_retention
            + 0.10 * localization_quality
        )

        rows.append(
            {
                "stress_type": stress_type,
                "stress_level": int(stress_level),
                "baseline_objects": int(baseline_objects),
                "survived_objects": int(survived_objects),
                "failed_objects": int(failed_objects),
                "survival_rate": round(survival_rate, 2),
                "failure_rate": round(failure_rate, 2),
                "average_baseline_confidence": round(avg_baseline_conf, 4),
                "average_stressed_confidence": round(avg_stressed_conf, 4),
                "average_confidence_drop": round(avg_conf_drop, 4),
                "localization_quality": round(localization_quality, 2),
                "confidence_retention": round(confidence_retention, 2),
                "robustness_score": round(robustness_score, 2),
            }
        )

    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def calculate_baseline_quality(
    baseline_df: pd.DataFrame,
    sampled_frame_count: int,
    expected_objects_per_frame: float = 0.0,
) -> dict:
    """
    Estimate baseline quality before stress testing.

    If expected_objects_per_frame is 0, FailScope cannot know how many objects
    should have been present, so coverage is reported as N/A and final scoring
    becomes robustness-only.
    """
    baseline_detections = 0 if baseline_df is None else int(len(baseline_df))
    sampled_frame_count = max(0, int(sampled_frame_count or 0))

    try:
        expected_objects_per_frame = float(expected_objects_per_frame or 0.0)
    except Exception:
        expected_objects_per_frame = 0.0
    expected_objects_per_frame = max(0.0, expected_objects_per_frame)

    avg_confidence = 0.0
    if baseline_df is not None and not baseline_df.empty and "confidence" in baseline_df.columns:
        avg_confidence = _safe_mean(baseline_df["confidence"])

    baseline_confidence_score = max(0.0, min(avg_confidence * 100.0, 100.0))
    expected_total_objects = expected_objects_per_frame * sampled_frame_count

    if expected_total_objects > 0:
        baseline_coverage_rate = max(0.0, min((baseline_detections / expected_total_objects) * 100.0, 100.0))
        baseline_quality_score = 0.70 * baseline_coverage_rate + 0.30 * baseline_confidence_score
        mode = "coverage-aware"
    else:
        baseline_coverage_rate = None
        baseline_quality_score = baseline_confidence_score if baseline_detections > 0 else 0.0
        mode = "robustness-only"

    return {
        "sampled_frames": sampled_frame_count,
        "expected_objects_per_frame": round(expected_objects_per_frame, 2),
        "expected_total_objects": round(expected_total_objects, 2),
        "baseline_detections": baseline_detections,
        "baseline_coverage_rate": None if baseline_coverage_rate is None else round(baseline_coverage_rate, 2),
        "average_baseline_confidence": round(avg_confidence, 4),
        "baseline_confidence_score": round(baseline_confidence_score, 2),
        "baseline_quality_score": round(baseline_quality_score, 2),
        "mode": mode,
    }


def baseline_quality_to_dataframe(baseline_quality: dict) -> pd.DataFrame:
    row = {column: baseline_quality.get(column) for column in BASELINE_QUALITY_COLUMNS}
    return pd.DataFrame([row], columns=BASELINE_QUALITY_COLUMNS)


def calculate_overall_reliability(summary_df: pd.DataFrame, baseline_quality: dict | None = None) -> dict:
    """Calculate one final score from stress robustness and optional baseline coverage."""
    if summary_df is None or summary_df.empty:
        base_quality = float((baseline_quality or {}).get("baseline_quality_score", 0.0))
        return {
            "final_score": round(base_quality * 0.35, 2),
            "label": "No stress comparison",
            "weakest_stress": "N/A",
            "strongest_stress": "N/A",
            "average_survival_rate": 0.0,
            "average_failure_rate": 0.0,
            "average_robustness_score": 0.0,
            "baseline_quality_score": round(base_quality, 2),
            "baseline_coverage_rate": (baseline_quality or {}).get("baseline_coverage_rate"),
            "scoring_mode": (baseline_quality or {}).get("mode", "robustness-only"),
        }

    average_robustness = _safe_mean(summary_df["robustness_score"])
    average_survival = _safe_mean(summary_df["survival_rate"])
    average_failure = _safe_mean(summary_df["failure_rate"])

    weakest_row = summary_df.sort_values("robustness_score", ascending=True).iloc[0]
    strongest_row = summary_df.sort_values("robustness_score", ascending=False).iloc[0]

    base_quality = float((baseline_quality or {}).get("baseline_quality_score", 0.0))
    coverage = (baseline_quality or {}).get("baseline_coverage_rate")
    confidence_score = float((baseline_quality or {}).get("baseline_confidence_score", 0.0))
    scoring_mode = (baseline_quality or {}).get("mode", "robustness-only")

    if scoring_mode == "coverage-aware" and coverage is not None:
        # A bad model can look robust if it misses objects consistently.
        # This formula prevents that by making clean-video coverage part of the final score.
        final_score = 0.60 * average_robustness + 0.25 * float(coverage) + 0.15 * confidence_score
    else:
        # Without ground truth/expected counts, FailScope can only score robustness of detected objects.
        final_score = average_robustness

    final_score = max(0.0, min(final_score, 100.0))

    return {
        "final_score": round(final_score, 2),
        "label": get_score_label(final_score),
        "weakest_stress": f"{weakest_row['stress_type']} L{int(weakest_row['stress_level'])}",
        "strongest_stress": f"{strongest_row['stress_type']} L{int(strongest_row['stress_level'])}",
        "average_survival_rate": round(average_survival, 2),
        "average_failure_rate": round(average_failure, 2),
        "average_robustness_score": round(average_robustness, 2),
        "baseline_quality_score": round(base_quality, 2),
        "baseline_coverage_rate": coverage,
        "scoring_mode": scoring_mode,
    }


def get_score_label(score: float) -> str:
    if score >= 80:
        return "Strong"
    if score >= 65:
        return "Acceptable"
    if score >= 50:
        return "Risky"
    return "Weak"
