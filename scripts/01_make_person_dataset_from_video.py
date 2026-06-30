from pathlib import Path
import argparse
import random
import shutil

import cv2
import numpy as np


def yolo_xyxy_to_txt_line(x1, y1, x2, y2, width, height):
    x_center = ((x1 + x2) / 2) / width
    y_center = ((y1 + y2) / 2) / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height

    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    box_width = max(0, min(1, box_width))
    box_height = max(0, min(1, box_height))

    return f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"


def degrade_frame(frame, mode):
    if mode == "none":
        return frame

    if mode == "low_quality":
        small = cv2.resize(frame, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA)
        restored = cv2.resize(small, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
        restored = cv2.GaussianBlur(restored, (5, 5), 0)
        return cv2.convertScaleAbs(restored, alpha=0.75, beta=-10)

    if mode == "dark":
        return cv2.convertScaleAbs(frame, alpha=0.45, beta=-20)

    if mode == "blur":
        return cv2.GaussianBlur(frame, (11, 11), 0)

    return frame


def reset_yolo_dataset(output_dir):
    output_dir = Path(output_dir)

    for split in ["train", "val"]:
        image_dir = output_dir / "images" / split
        label_dir = output_dir / "labels" / split

        if image_dir.exists():
            shutil.rmtree(image_dir)
        if label_dir.exists():
            shutil.rmtree(label_dir)

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)


def write_dataset_yaml(output_dir):
    output_dir = Path(output_dir).resolve()
    yaml_text = f"""path: {output_dir.as_posix()}
train: images/train
val: images/val

names:
  0: person
"""
    (output_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Create a YOLO person dataset from video frames using YOLO auto-labeling."
    )
    parser.add_argument("--video", required=True, help="Path to input video.")
    parser.add_argument("--output", required=True, help="Output dataset folder.")
    parser.add_argument("--max-frames", type=int, default=30, help="Maximum labeled frames to keep.")
    parser.add_argument("--frame-step", type=int, default=20, help="Sample every Nth frame.")
    parser.add_argument("--split", type=float, default=0.8, help="Train split ratio.")
    parser.add_argument("--model", default="yolov8n.pt", help="Auto-label YOLO model.")
    parser.add_argument("--conf", type=float, default=0.35, help="Auto-label confidence threshold.")
    parser.add_argument(
        "--degrade",
        choices=["none", "low_quality", "dark", "blur"],
        default="none",
        help="Optionally save degraded images to intentionally weaken training data.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    video_path = Path(args.video)
    output_dir = Path(args.output)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    reset_yolo_dataset(output_dir)

    from ultralytics import YOLO

    model = YOLO(args.model)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    saved_items = []
    frame_number = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_number += 1

        if frame_number % args.frame_step != 0:
            continue

        if len(saved_items) >= args.max_frames:
            break

        work_frame = degrade_frame(frame, args.degrade)

        results = model.predict(source=work_frame, conf=args.conf, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            continue

        height, width = work_frame.shape[:2]
        label_lines = []

        for box in results[0].boxes:
            class_id = int(box.cls[0].item())

            # COCO class 0 is person. We force our custom dataset class 0 to be person.
            if class_id != 0:
                continue

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()

            # Ignore tiny boxes.
            if (x2 - x1) < 12 or (y2 - y1) < 12:
                continue

            label_lines.append(yolo_xyxy_to_txt_line(x1, y1, x2, y2, width, height))

        if not label_lines:
            continue

        saved_items.append((frame_number, work_frame, label_lines))

    cap.release()

    if len(saved_items) < 4:
        raise RuntimeError(
            "Too few labeled frames created. Use a clearer video, lower --conf, "
            "or reduce --frame-step."
        )

    random.shuffle(saved_items)

    split_index = max(1, int(len(saved_items) * args.split))
    train_items = saved_items[:split_index]
    val_items = saved_items[split_index:] or saved_items[-1:]

    for split, items in [("train", train_items), ("val", val_items)]:
        for index, (frame_number, image, label_lines) in enumerate(items, start=1):
            image_name = f"frame_{frame_number:06d}_{index:04d}.jpg"
            label_name = image_name.replace(".jpg", ".txt")

            image_path = output_dir / "images" / split / image_name
            label_path = output_dir / "labels" / split / label_name

            cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

    write_dataset_yaml(output_dir)

    print("Dataset created successfully.")
    print(f"Output: {output_dir.resolve()}")
    print(f"Train images: {len(train_items)}")
    print(f"Val images: {len(val_items)}")
    print(f"Data YAML: {(output_dir / 'data.yaml').resolve()}")


if __name__ == "__main__":
    main()
