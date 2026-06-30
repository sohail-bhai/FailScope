from typing import Iterable, List, Tuple


MATCH_RESULT_COLUMNS = [
    "frame_number",
    "stress_type",
    "stress_level",
    "class_id",
    "class_name",
    "baseline_confidence",
    "stressed_confidence",
    "confidence_drop",
    "iou",
    "status",
    "failure_reason",
    "baseline_x1",
    "baseline_y1",
    "baseline_x2",
    "baseline_y2",
    "stressed_x1",
    "stressed_y1",
    "stressed_x2",
    "stressed_y2",
]


def _value(detection, name, default=None):
    if isinstance(detection, dict):
        return detection.get(name, default)
    return getattr(detection, name, default)


def detection_box(detection) -> Tuple[float, float, float, float]:
    return (
        float(_value(detection, "x1", 0.0)),
        float(_value(detection, "y1", 0.0)),
        float(_value(detection, "x2", 0.0)),
        float(_value(detection, "y2", 0.0)),
    )


def calculate_iou(box_a, box_b) -> float:
    """
    Calculate Intersection over Union between two boxes.
    Box format: x1, y1, x2, y2.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def _empty_stressed_values():
    return {
        "stressed_confidence": None,
        "confidence_drop": None,
        "iou": 0.0,
        "stressed_x1": None,
        "stressed_y1": None,
        "stressed_x2": None,
        "stressed_y2": None,
    }


def match_detections(
    baseline_detections: Iterable,
    stressed_detections: Iterable,
    stress_type: str,
    stress_level: int,
    iou_threshold: float = 0.50,
    survival_confidence_threshold: float = 0.40,
) -> List[dict]:
    """
    Match baseline detections against stressed detections.

    A detection survives only if:
    1. Same class is detected again.
    2. Best IoU is above threshold.
    3. Stressed confidence is above survival threshold.
    """
    baseline_detections = list(baseline_detections)
    stressed_detections = list(stressed_detections)

    used_stressed_indexes = set()
    rows = []

    for base_det in baseline_detections:
        base_class_id = int(_value(base_det, "class_id", -1))
        base_class_name = str(_value(base_det, "class_name", base_class_id))
        base_confidence = float(_value(base_det, "confidence", 0.0))
        base_box = detection_box(base_det)

        best_index = None
        best_detection = None
        best_iou = 0.0

        for index, stress_det in enumerate(stressed_detections):
            if index in used_stressed_indexes:
                continue

            stress_class_id = int(_value(stress_det, "class_id", -1))
            if stress_class_id != base_class_id:
                continue

            current_iou = calculate_iou(base_box, detection_box(stress_det))

            if current_iou > best_iou:
                best_iou = current_iou
                best_index = index
                best_detection = stress_det

        row = {
            "frame_number": int(_value(base_det, "frame_number", 0)),
            "stress_type": stress_type,
            "stress_level": int(stress_level),
            "class_id": base_class_id,
            "class_name": base_class_name,
            "baseline_confidence": round(base_confidence, 4),
            "baseline_x1": round(base_box[0], 2),
            "baseline_y1": round(base_box[1], 2),
            "baseline_x2": round(base_box[2], 2),
            "baseline_y2": round(base_box[3], 2),
        }

        if best_detection is None:
            row.update(_empty_stressed_values())
            row["status"] = "failed"
            row["failure_reason"] = "missed_detection"
            rows.append(row)
            continue

        used_stressed_indexes.add(best_index)

        stressed_confidence = float(_value(best_detection, "confidence", 0.0))
        stressed_box = detection_box(best_detection)
        confidence_drop = base_confidence - stressed_confidence

        row.update(
            {
                "stressed_confidence": round(stressed_confidence, 4),
                "confidence_drop": round(confidence_drop, 4),
                "iou": round(best_iou, 4),
                "stressed_x1": round(stressed_box[0], 2),
                "stressed_y1": round(stressed_box[1], 2),
                "stressed_x2": round(stressed_box[2], 2),
                "stressed_y2": round(stressed_box[3], 2),
            }
        )

        if best_iou < iou_threshold:
            row["status"] = "failed"
            row["failure_reason"] = "poor_localization"
        elif stressed_confidence < survival_confidence_threshold:
            row["status"] = "failed"
            row["failure_reason"] = "low_confidence"
        else:
            row["status"] = "survived"
            row["failure_reason"] = "survived"

        rows.append(row)

    return rows
