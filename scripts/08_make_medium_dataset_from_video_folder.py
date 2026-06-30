from pathlib import Path
import argparse
import random
import shutil

import cv2


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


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


def collect_videos(videos_folder):
    videos_folder = Path(videos_folder)

    videos = [
        path for path in videos_folder.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]

    return sorted(videos)


def main():
    parser = argparse.ArgumentParser(
        description="Create a medium YOLO person dataset by auto-labeling frames from a folder of videos."
    )
    parser.add_argument("--videos-folder", required=True, help="Folder containing training videos.")
    parser.add_argument("--output", required=True, help="Output YOLO dataset folder.")
    parser.add_argument("--max-frames-per-video", type=int, default=80)
    parser.add_argument("--frame-step", type=int, default=4)
    parser.add_argument("--split", type=float, default=0.85)
    parser.add_argument("--model", default="yolov8n.pt", help="Auto-label YOLO model.")
    parser.add_argument("--conf", type=float, default=0.25, help="Auto-label confidence threshold.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    project_root = Path(__file__).resolve().parent.parent

    videos_folder = Path(args.videos_folder)
    if not videos_folder.is_absolute():
        videos_folder = project_root / videos_folder

    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    if not videos_folder.exists():
        raise FileNotFoundError(f"Videos folder not found: {videos_folder}")

    videos = collect_videos(videos_folder)

    if len(videos) < 2:
        raise RuntimeError(
            f"Need at least 2 videos in {videos_folder}. "
            "For medium model, 3 videos of around 15 seconds each is recommended."
        )

    reset_yolo_dataset(output_dir)

    try:
        from ultralytics import YOLO
    except Exception as error:
        raise RuntimeError(
            "Could not import ultralytics. Run bat\\00_install_training_dependencies.bat first."
        ) from error

    model = YOLO(args.model)

    saved_items = []

    print("Medium dataset generation")
    print("=" * 50)
    print(f"Videos folder: {videos_folder}")
    print(f"Output folder: {output_dir}")
    print(f"Videos found: {len(videos)}")
    print("=" * 50)

    for video_index, video_path in enumerate(videos, start=1):
        print(f"Processing video {video_index}/{len(videos)}: {video_path.name}")

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"WARNING: Could not open video: {video_path}")
            continue

        frame_number = 0
        saved_for_video = 0

        while True:
            ok, frame = cap.read()

            if not ok:
                break

            frame_number += 1

            if frame_number % args.frame_step != 0:
                continue

            if saved_for_video >= args.max_frames_per_video:
                break

            results = model.predict(source=frame, conf=args.conf, verbose=False)

            if not results or results[0].boxes is None or len(results[0].boxes) == 0:
                continue

            height, width = frame.shape[:2]
            label_lines = []

            for box in results[0].boxes:
                class_id = int(box.cls[0].item())

                # COCO class 0 is person. Our custom class 0 is also person.
                if class_id != 0:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()

                if (x2 - x1) < 12 or (y2 - y1) < 12:
                    continue

                label_lines.append(
                    yolo_xyxy_to_txt_line(x1, y1, x2, y2, width, height)
                )

            if not label_lines:
                continue

            saved_items.append(
                {
                    "video_stem": video_path.stem.replace(" ", "_"),
                    "frame_number": frame_number,
                    "image": frame.copy(),
                    "label_lines": label_lines,
                }
            )

            saved_for_video += 1

        cap.release()
        print(f"Saved labeled frames from this video: {saved_for_video}")

    if len(saved_items) < 30:
        raise RuntimeError(
            f"Only {len(saved_items)} labeled frames created. "
            "For a medium model, try clearer videos, lower --conf to 0.15, "
            "or reduce --frame-step."
        )

    random.shuffle(saved_items)

    split_index = max(1, int(len(saved_items) * args.split))
    train_items = saved_items[:split_index]
    val_items = saved_items[split_index:] or saved_items[-3:]

    for split, items in [("train", train_items), ("val", val_items)]:
        for index, item in enumerate(items, start=1):
            image_name = (
                f"{item['video_stem']}_frame_{item['frame_number']:06d}_{index:04d}.jpg"
            )
            label_name = image_name.replace(".jpg", ".txt")

            image_path = output_dir / "images" / split / image_name
            label_path = output_dir / "labels" / split / label_name

            cv2.imwrite(str(image_path), item["image"], [cv2.IMWRITE_JPEG_QUALITY, 88])
            label_path.write_text("\n".join(item["label_lines"]) + "\n", encoding="utf-8")

    write_dataset_yaml(output_dir)

    print()
    print("Medium dataset created successfully.")
    print(f"Output: {output_dir.resolve()}")
    print(f"Train images: {len(train_items)}")
    print(f"Val images: {len(val_items)}")
    print(f"Data YAML: {(output_dir / 'data.yaml').resolve()}")


if __name__ == "__main__":
    main()
