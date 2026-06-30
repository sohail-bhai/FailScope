from pathlib import Path
import argparse
import shutil


def main():
    parser = argparse.ArgumentParser(description="Copy trained YOLO best.pt into FailScope model profile folder.")
    parser.add_argument("--source", required=True, help="Path to trained best.pt")
    parser.add_argument("--target", required=True, help="Target model path")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    source = Path(args.source)
    if not source.is_absolute():
        source = project_root / source

    target = Path(args.target)
    if not target.is_absolute():
        target = project_root / target

    if not source.exists():
        raise FileNotFoundError(f"Trained model not found: {source}")

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

    print("Copied model:")
    print(f"FROM: {source.resolve()}")
    print(f"TO:   {target.resolve()}")


if __name__ == "__main__":
    main()
