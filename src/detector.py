from dataclasses import dataclass
from typing import List, Optional

import cv2
from ultralytics import YOLO


@dataclass
class Detection:
    frame_number: int
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class YOLODetector:
    """
    YOLO detector wrapper used by FailScope CV.

    The same detector is used for baseline frames and stressed frames so that
    the comparison is fair.
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = YOLO(model_path)
        self.class_names = self.model.names

    def get_class_names(self) -> List[str]:
        if isinstance(self.class_names, dict):
            return [self.class_names[key] for key in sorted(self.class_names.keys())]
        return list(self.class_names)

    def detect_frame(
        self,
        frame,
        frame_number: int,
        confidence_threshold: float,
        target_classes: Optional[List[str]] = None,
    ) -> List[Detection]:
        """
        Run YOLO detection on one OpenCV BGR frame.
        """
        if target_classes is None:
            target_classes = []

        results = self.model.predict(
            source=frame,
            conf=float(confidence_threshold),
            verbose=False,
        )

        detections: List[Detection] = []

        if not results:
            return detections

        result = results[0]

        if result.boxes is None:
            return detections

        for box in result.boxes:
            class_id = int(box.cls[0].item())

            if isinstance(self.class_names, dict):
                class_name = self.class_names.get(class_id, str(class_id))
            else:
                class_name = str(self.class_names[class_id])

            confidence = float(box.conf[0].item())

            if target_classes and class_name not in target_classes:
                continue

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()

            detections.append(
                Detection(
                    frame_number=int(frame_number),
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                )
            )

        return detections


def draw_detections(frame, detections: List[Detection], color=(0, 255, 0)):
    """
    Draw bounding boxes and labels on a copy of a frame.
    """
    output = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        label = f"{det.class_name} {det.confidence:.2f}"

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            output,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    return output
