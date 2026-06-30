from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser(description="Train a YOLO model using the Ultralytics Python API.")
    parser.add_argument("--model", required=True, help="YOLO model file or YAML, e.g. yolov8n.yaml or yolov8n.pt")
    parser.add_argument("--data", required=True, help="Dataset YAML path")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", required=True)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--exist-ok", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    project_path = Path(args.project)
    if not project_path.is_absolute():
        project_path = project_root / project_path

    project_path.mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO
    except Exception as error:
        raise RuntimeError(
            "Could not import ultralytics. Run bat\\00_install_training_dependencies.bat first."
        ) from error

    print("FailScope YOLO Training")
    print("=" * 50)
    print(f"Project root: {project_root}")
    print(f"Dataset YAML: {data_path}")
    print(f"Training output project: {project_path}")
    print(f"Run name: {args.name}")
    print("=" * 50)

    model = YOLO(args.model)

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(project_path),
        name=args.name,
        patience=args.patience,
        exist_ok=args.exist_ok,
    )

    best_path = project_path / args.name / "weights" / "best.pt"
    last_path = project_path / args.name / "weights" / "last.pt"

    print()
    print("Training completed.")
    print(f"Expected best model: {best_path}")
    print(f"Expected last model: {last_path}")

    if best_path.exists():
        print(f"best.pt found: {best_path.resolve()}")
    elif last_path.exists():
        print(f"WARNING: best.pt not found, but last.pt exists: {last_path.resolve()}")
    else:
        print("WARNING: No best.pt or last.pt found. Check training output above.")


if __name__ == "__main__":
    main()
