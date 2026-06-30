from pathlib import Path
import argparse


def count_split(dataset_dir, split):
    image_dir = Path(dataset_dir) / "images" / split
    label_dir = Path(dataset_dir) / "labels" / split

    images = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpeg"))
    labels = list(label_dir.glob("*.txt"))

    boxes = 0
    for label in labels:
        text = label.read_text(encoding="utf-8").strip()
        if text:
            boxes += len(text.splitlines())

    return len(images), len(labels), boxes


def main():
    parser = argparse.ArgumentParser(description="Count YOLO dataset images, labels, and boxes.")
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    for split in ["train", "val"]:
        images, labels, boxes = count_split(args.dataset, split)
        print(f"{split}: images={images}, labels={labels}, boxes={boxes}")


if __name__ == "__main__":
    main()
