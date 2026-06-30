"""
FailScope CV - Augmentation Lab + Overfitting Guard helpers.

This module is intentionally standalone/additive. It does not modify the existing
FailScope pipeline. The Streamlit app can use it in two ways:
1) Dry-run/demo mode: simulate augmentation rounds and guard decisions quickly.
2) Real YOLO mode: copy a YOLO dataset per round, add augmented training images,
   optionally train with Ultralytics, and parse metrics.
"""

from __future__ import annotations

import csv
import html
import json
import math
import os
import random
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_AUGMENTATIONS = [
    "blur",
    "low_light",
    "glare",
    "occlusion",
    "camera_shake",
    "compression",
    "noise",
    "distance",
]


@dataclass
class GuardConfig:
    """Thresholds used by the overfitting guard."""

    patience: int = 2
    min_delta: float = 0.01
    max_generalization_gap: float = 0.18
    robustness_patience_drop: float = 2.0
    stop_on_val_loss_rise: bool = True


def safe_float(value, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        if isinstance(value, str) and not value.strip():
            return default
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return default
        return result
    except Exception:
        return default


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_history_csv(path: Path | str) -> List[Dict[str, object]]:
    csv_path = Path(path)
    if not csv_path.exists():
        return []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_history_csv(rows: Sequence[Dict[str, object]], path: Path | str) -> Path:
    csv_path = Path(path)
    ensure_dir(csv_path.parent)
    if not rows:
        csv_path.write_text("", encoding="utf-8")
        return csv_path
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def copy_tree_clean(src: Path | str, dst: Path | str) -> Path:
    src_path = Path(src)
    dst_path = Path(dst)
    if dst_path.exists():
        shutil.rmtree(dst_path)
    shutil.copytree(src_path, dst_path)
    return dst_path


def find_image_files(root: Path | str) -> List[Path]:
    root_path = Path(root)
    if not root_path.exists():
        return []
    return sorted(
        p for p in root_path.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _parts_lower(path: Path) -> List[str]:
    return [part.lower() for part in path.parts]


def find_training_images(dataset_root: Path | str) -> List[Path]:
    """Find likely training images in common YOLO layouts."""
    root = Path(dataset_root)
    candidates: List[Path] = []

    common_dirs = [
        root / "images" / "train",
        root / "train" / "images",
        root / "train",
        root / "images",
    ]
    for folder in common_dirs:
        if folder.exists():
            imgs = find_image_files(folder)
            if imgs:
                candidates.extend(imgs)
                break

    if not candidates:
        all_imgs = find_image_files(root)
        # Avoid augmenting validation/test by default when the split can be guessed.
        for img in all_imgs:
            lowered = _parts_lower(img)
            if "val" in lowered or "valid" in lowered or "validation" in lowered or "test" in lowered:
                continue
            candidates.append(img)

    return sorted(set(candidates))


def infer_yolo_label_path(image_path: Path) -> Path:
    """Infer label path for common YOLO folder structures."""
    parts = list(image_path.parts)
    lowered = [p.lower() for p in parts]
    if "images" in lowered:
        idx = lowered.index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    if "train" in lowered:
        # train/images/foo.jpg was handled above; for train/foo.jpg fallback to labels/foo.txt near train.
        idx = lowered.index("train")
        new_parts = parts[: idx + 1] + ["labels"] + parts[idx + 1 :]
        return Path(*new_parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def _imread(path: Path):
    try:
        import cv2  # type: ignore
        import numpy as np  # noqa: F401
    except Exception as exc:  # pragma: no cover - runtime dependency guard
        raise RuntimeError("OpenCV and NumPy are required for image augmentation.") from exc
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def _imwrite(path: Path, image) -> None:
    import cv2  # type: ignore
    ensure_dir(path.parent)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise ValueError(f"Could not write image: {path}")


def augment_image(image, aug_type: str, severity: int, rng: random.Random):
    """Apply one visual stress augmentation."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    severity = max(1, min(3, int(severity)))
    h, w = image.shape[:2]

    if aug_type == "blur":
        kernel = {1: 5, 2: 9, 3: 13}[severity]
        return cv2.GaussianBlur(image, (kernel, kernel), 0)

    if aug_type == "low_light":
        factor = {1: 0.65, 2: 0.45, 3: 0.30}[severity]
        out = np.clip(image.astype(np.float32) * factor, 0, 255)
        return out.astype(np.uint8)

    if aug_type == "glare":
        out = image.copy()
        radius = int(min(h, w) * {1: 0.16, 2: 0.24, 3: 0.32}[severity])
        cx = rng.randint(radius, max(radius, w - radius)) if w > radius * 2 else w // 2
        cy = rng.randint(radius, max(radius, h - radius)) if h > radius * 2 else h // 2
        overlay = out.copy()
        cv2.circle(overlay, (cx, cy), radius, (255, 255, 255), -1)
        alpha = {1: 0.28, 2: 0.45, 3: 0.60}[severity]
        return cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)

    if aug_type == "occlusion":
        out = image.copy()
        frac = {1: 0.12, 2: 0.20, 3: 0.30}[severity]
        occ_w = max(8, int(w * frac))
        occ_h = max(8, int(h * frac))
        x1 = rng.randint(0, max(0, w - occ_w))
        y1 = rng.randint(0, max(0, h - occ_h))
        cv2.rectangle(out, (x1, y1), (x1 + occ_w, y1 + occ_h), (0, 0, 0), -1)
        return out

    if aug_type == "camera_shake":
        length = {1: 7, 2: 13, 3: 19}[severity]
        kernel = np.zeros((length, length), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[length // 2, :] = 1.0
        else:
            kernel[:, length // 2] = 1.0
        kernel /= length
        return cv2.filter2D(image, -1, kernel)

    if aug_type == "compression":
        quality = {1: 55, 2: 35, 3: 20}[severity]
        ok, enc = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return image
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return dec if dec is not None else image

    if aug_type == "noise":
        sigma = {1: 12, 2: 24, 3: 38}[severity]
        noise = np.random.default_rng(rng.randint(0, 10_000_000)).normal(0, sigma, image.shape)
        out = np.clip(image.astype(np.float32) + noise, 0, 255)
        return out.astype(np.uint8)

    if aug_type == "distance":
        scale = {1: 0.75, 2: 0.55, 3: 0.40}[severity]
        small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    return image


def create_augmented_round(
    base_dataset_dir: Path | str,
    round_dataset_dir: Path | str,
    round_index: int,
    augmentations: Sequence[str],
    severity: int = 1,
    max_images: Optional[int] = 250,
    seed: int = 42,
) -> Dict[str, object]:
    """Copy dataset and add augmented training images for the given round."""
    base = Path(base_dataset_dir)
    out = copy_tree_clean(base, round_dataset_dir)
    rng = random.Random(seed + round_index)

    train_images = find_training_images(out)
    if max_images is not None and len(train_images) > max_images:
        train_images = rng.sample(train_images, max_images)

    created_images = 0
    created_labels = 0
    skipped_labels = 0
    errors: List[str] = []

    clean_augs = [a for a in augmentations if a in DEFAULT_AUGMENTATIONS]
    if not clean_augs:
        clean_augs = ["blur"]

    for img_path in train_images:
        try:
            image = _imread(img_path)
        except Exception as exc:
            errors.append(str(exc))
            continue

        label_path = infer_yolo_label_path(img_path)
        label_text = label_path.read_text(encoding="utf-8") if label_path.exists() else ""

        for aug_type in clean_augs:
            aug_img = augment_image(image, aug_type, severity, rng)
            aug_name = f"{img_path.stem}__fs_r{round_index}_{aug_type}_s{severity}{img_path.suffix}"
            aug_path = img_path.with_name(aug_name)
            _imwrite(aug_path, aug_img)
            created_images += 1

            aug_label_path = infer_yolo_label_path(aug_path)
            ensure_dir(aug_label_path.parent)
            if label_path.exists():
                aug_label_path.write_text(label_text, encoding="utf-8")
                created_labels += 1
            else:
                # Empty label file is safer for YOLO than silently missing labels.
                aug_label_path.write_text("", encoding="utf-8")
                skipped_labels += 1

    return {
        "round_index": round_index,
        "dataset_dir": str(out),
        "source_train_images": len(train_images),
        "created_augmented_images": created_images,
        "created_augmented_labels": created_labels,
        "empty_or_missing_labels": skipped_labels,
        "errors": "; ".join(errors[:10]),
    }


def update_data_yaml_for_round(original_yaml: Path | str, round_dataset_dir: Path | str) -> Path:
    """Copy data.yaml into round folder and point path to that round dataset."""
    yaml_path = Path(original_yaml)
    round_dir = Path(round_dataset_dir)
    target = round_dir / yaml_path.name
    text = yaml_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    replaced = False
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("path:"):
            new_lines.append(f"path: {round_dir.as_posix()}")
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        new_lines.insert(0, f"path: {round_dir.as_posix()}")
    target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return target


def parse_ultralytics_results_csv(results_csv: Path | str) -> Dict[str, float]:
    """Parse final metrics from an Ultralytics results.csv file."""
    path = Path(results_csv)
    if not path.exists():
        return {}
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    last = rows[-1]

    def get_col(*names: str, default: float = 0.0) -> float:
        normalized = {k.strip(): v for k, v in last.items()}
        for name in names:
            for key, value in normalized.items():
                if key == name or key.endswith(name):
                    return safe_float(value, default)
        return default

    train_box = get_col("train/box_loss", default=0.0)
    train_cls = get_col("train/cls_loss", default=0.0)
    train_dfl = get_col("train/dfl_loss", default=0.0)
    val_box = get_col("val/box_loss", default=0.0)
    val_cls = get_col("val/cls_loss", default=0.0)
    val_dfl = get_col("val/dfl_loss", default=0.0)
    map50 = get_col("metrics/mAP50(B)", "mAP50(B)", default=0.0)
    map5095 = get_col("metrics/mAP50-95(B)", "mAP50-95(B)", default=0.0)

    train_loss = train_box + train_cls + train_dfl
    val_loss = val_box + val_cls + val_dfl
    # Ultralytics does not usually report train mAP in results.csv.
    # This proxy lets the guard monitor the train/validation gap direction.
    train_map_proxy = max(0.0, min(1.0, 1.0 / (1.0 + train_loss))) if train_loss > 0 else map50
    robustness_proxy = max(0.0, min(100.0, (0.65 * map50 + 0.35 * map5095) * 100.0))

    return {
        "train_loss": train_loss,
        "val_loss": val_loss,
        "train_map": train_map_proxy,
        "val_map": map50,
        "val_map_50_95": map5095,
        "robustness_score": robustness_proxy,
    }


def combined_metric(row: Dict[str, object]) -> float:
    val_map = safe_float(row.get("val_map"), 0.0)
    robustness = safe_float(row.get("robustness_score"), val_map * 100.0) / 100.0
    return 0.70 * val_map + 0.30 * robustness


def enrich_history_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    enriched: List[Dict[str, object]] = []
    best_so_far = -1.0
    best_round = None
    for idx, raw in enumerate(rows):
        row = dict(raw)
        round_idx = int(safe_float(row.get("round"), idx))
        train_map = safe_float(row.get("train_map"), 0.0)
        val_map = safe_float(row.get("val_map"), 0.0)
        train_loss = safe_float(row.get("train_loss"), 0.0)
        val_loss = safe_float(row.get("val_loss"), 0.0)
        robustness = safe_float(row.get("robustness_score"), val_map * 100.0)
        gap = max(0.0, train_map - val_map)
        combo = 0.70 * val_map + 0.30 * (robustness / 100.0)
        if combo > best_so_far:
            best_so_far = combo
            best_round = round_idx
        overfit_score = min(100.0, max(0.0, (gap * 240.0) + max(0.0, val_loss - train_loss) * 12.0))
        row.update({
            "round": round_idx,
            "train_map": round(train_map, 5),
            "val_map": round(val_map, 5),
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "robustness_score": round(robustness, 3),
            "generalization_gap": round(gap, 5),
            "combined_score": round(combo * 100.0, 3),
            "overfit_score": round(overfit_score, 3),
            "best_round_so_far": best_round,
        })
        enriched.append(row)
    return enriched


def detect_overfitting(rows: Sequence[Dict[str, object]], config: Optional[GuardConfig] = None) -> Dict[str, object]:
    """Return guard decision based on the full round history."""
    cfg = config or GuardConfig()
    history = enrich_history_rows(rows)
    if not history:
        return {
            "should_stop": False,
            "best_round": None,
            "best_index": None,
            "stop_reason": "No metrics yet.",
            "decision": "Continue",
        }

    best_index = max(range(len(history)), key=lambda i: combined_metric(history[i]))
    best_row = history[best_index]
    last = history[-1]
    reasons: List[str] = []

    # 1) Validation mAP/combined score no longer improving for patience rounds.
    if len(history) > cfg.patience:
        recent = history[-cfg.patience:]
        best_before_recent = max(combined_metric(r) for r in history[:-cfg.patience])
        recent_best = max(combined_metric(r) for r in recent)
        if recent_best < best_before_recent - cfg.min_delta:
            reasons.append(
                f"validation/robustness score dropped for {cfg.patience} round(s) after the best round"
            )

    # 2) Train keeps improving while validation loss rises.
    if cfg.stop_on_val_loss_rise and len(history) >= 2:
        prev = history[-2]
        train_loss_down = safe_float(last.get("train_loss")) < safe_float(prev.get("train_loss"))
        val_loss_up = safe_float(last.get("val_loss")) > safe_float(prev.get("val_loss"))
        val_map_down = safe_float(last.get("val_map")) < safe_float(prev.get("val_map")) - cfg.min_delta
        if train_loss_down and (val_loss_up or val_map_down):
            reasons.append("training improved but validation got worse")

    # 3) Generalization gap too high.
    if safe_float(last.get("generalization_gap")) > cfg.max_generalization_gap:
        reasons.append(
            f"train/validation gap exceeded {cfg.max_generalization_gap:.2f}"
        )

    # 4) Robustness regression from best.
    best_robust = safe_float(best_row.get("robustness_score"))
    last_robust = safe_float(last.get("robustness_score"))
    if best_robust - last_robust >= cfg.robustness_patience_drop and len(history) > best_index + 1:
        reasons.append("robustness score started falling after extra augmentation")

    should_stop = bool(reasons)
    return {
        "should_stop": should_stop,
        "best_round": best_row.get("round"),
        "best_index": best_index,
        "best_combined_score": round(combined_metric(best_row) * 100.0, 3),
        "latest_round": last.get("round"),
        "latest_combined_score": round(combined_metric(last) * 100.0, 3),
        "stop_reason": "; ".join(reasons) if reasons else "Still improving or stable.",
        "decision": "STOP - keep best round" if should_stop else "Continue augmentation",
    }


def simulate_round_metrics(max_rounds: int = 6, seed: int = 7) -> List[Dict[str, object]]:
    """Deterministic demo metrics: improves first, then overfits."""
    rng = random.Random(seed)
    rows: List[Dict[str, object]] = []
    # Designed to show: round 3 best, then validation worsens while training improves.
    val_maps = [0.54, 0.63, 0.70, 0.735, 0.705, 0.675, 0.655, 0.642]
    train_maps = [0.58, 0.68, 0.77, 0.84, 0.89, 0.925, 0.945, 0.958]
    train_losses = [1.42, 1.12, 0.92, 0.74, 0.61, 0.53, 0.47, 0.42]
    val_losses = [1.30, 1.05, 0.91, 0.86, 0.94, 1.05, 1.16, 1.25]
    robustness = [56.0, 64.5, 71.0, 75.2, 72.4, 68.7, 66.1, 64.0]

    for r in range(min(max_rounds, len(val_maps))):
        rows.append({
            "round": r,
            "dataset_version": "original" if r == 0 else f"augmented_round_{r}",
            "added_augmented_images": 0 if r == 0 else 120 * r,
            "train_map": round(train_maps[r] + rng.uniform(-0.005, 0.005), 4),
            "val_map": round(val_maps[r] + rng.uniform(-0.005, 0.005), 4),
            "train_loss": round(train_losses[r] + rng.uniform(-0.02, 0.02), 4),
            "val_loss": round(val_losses[r] + rng.uniform(-0.02, 0.02), 4),
            "robustness_score": round(robustness[r] + rng.uniform(-0.7, 0.7), 2),
        })
    return enrich_history_rows(rows)


def make_html_report(rows: Sequence[Dict[str, object]], decision: Dict[str, object], output_path: Path | str) -> Path:
    """Create a judge-friendly HTML report."""
    out = Path(output_path)
    ensure_dir(out.parent)
    history = enrich_history_rows(rows)
    best_round = decision.get("best_round")
    status_class = "stop" if decision.get("should_stop") else "continue"

    table_rows = []
    for row in history:
        is_best = row.get("round") == best_round
        table_rows.append(
            "<tr class='best'>" if is_best else "<tr>"
            f"<td>{html.escape(str(row.get('round', '')))}</td>"
            f"<td>{html.escape(str(row.get('dataset_version', '')))}</td>"
            f"<td>{safe_float(row.get('train_map')):.3f}</td>"
            f"<td>{safe_float(row.get('val_map')):.3f}</td>"
            f"<td>{safe_float(row.get('generalization_gap')):.3f}</td>"
            f"<td>{safe_float(row.get('robustness_score')):.1f}</td>"
            f"<td>{safe_float(row.get('combined_score')):.1f}</td>"
            f"<td>{safe_float(row.get('overfit_score')):.1f}</td>"
            "</tr>"
        )

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset='utf-8'>
<title>FailScope Augmentation Lab - Overfitting Guard</title>
<style>
:root {{ --bg:#07111f; --panel:#0e1b2e; --panel2:#12243d; --text:#edf6ff; --muted:#9db4cc; --good:#2ee59d; --bad:#ff5c7a; --warn:#ffd166; --line:#243a57; }}
body {{ margin:0; font-family:Inter,Segoe UI,Arial,sans-serif; background:linear-gradient(135deg,#07111f,#0d1730 55%,#0b1020); color:var(--text); }}
.wrap {{ max-width:1180px; margin:auto; padding:34px; }}
.hero {{ background:linear-gradient(135deg,rgba(46,229,157,.16),rgba(72,149,239,.12)); border:1px solid var(--line); border-radius:24px; padding:28px; box-shadow:0 20px 80px rgba(0,0,0,.25); }}
h1 {{ margin:0 0 8px; font-size:34px; }}
p {{ color:var(--muted); line-height:1.6; }}
.grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin:22px 0; }}
.card {{ background:rgba(14,27,46,.86); border:1px solid var(--line); border-radius:20px; padding:18px; }}
.card .label {{ color:var(--muted); font-size:13px; }}
.card .value {{ font-size:26px; font-weight:800; margin-top:8px; }}
.status {{ display:inline-block; padding:10px 14px; border-radius:999px; font-weight:800; }}
.status.stop {{ background:rgba(255,92,122,.15); color:var(--bad); border:1px solid rgba(255,92,122,.35); }}
.status.continue {{ background:rgba(46,229,157,.15); color:var(--good); border:1px solid rgba(46,229,157,.35); }}
table {{ width:100%; border-collapse:collapse; overflow:hidden; border-radius:18px; background:var(--panel); }}
th,td {{ padding:13px 12px; border-bottom:1px solid var(--line); text-align:left; }}
th {{ color:#cfe6ff; background:var(--panel2); }}
tr.best td {{ background:rgba(46,229,157,.10); color:#dcfff1; font-weight:700; }}
.footer {{ margin-top:24px; color:var(--muted); font-size:13px; }}
@media (max-width:900px) {{ .grid {{ grid-template-columns:1fr 1fr; }} }}
</style>
</head>
<body>
<div class='wrap'>
  <div class='hero'>
    <h1>FailScope CV - Augmentation Lab + Overfitting Guard</h1>
    <p>This report checks whether augmentation is improving validation reliability or starting to overfit the model.</p>
    <span class='status {status_class}'>{html.escape(str(decision.get('decision', '')))}</span>
    <p><b>Guard reason:</b> {html.escape(str(decision.get('stop_reason', '')))}</p>
  </div>
  <div class='grid'>
    <div class='card'><div class='label'>Best Round</div><div class='value'>{html.escape(str(decision.get('best_round', '-')))}</div></div>
    <div class='card'><div class='label'>Best Score</div><div class='value'>{safe_float(decision.get('best_combined_score')):.1f}</div></div>
    <div class='card'><div class='label'>Latest Round</div><div class='value'>{html.escape(str(decision.get('latest_round', '-')))}</div></div>
    <div class='card'><div class='label'>Latest Score</div><div class='value'>{safe_float(decision.get('latest_combined_score')):.1f}</div></div>
  </div>
  <h2>Round-by-round history</h2>
  <table>
    <thead><tr><th>Round</th><th>Dataset</th><th>Train mAP</th><th>Val mAP</th><th>Gap</th><th>Robustness</th><th>Combined</th><th>Overfit Risk</th></tr></thead>
    <tbody>{''.join(table_rows)}</tbody>
  </table>
  <div class='footer'>Generated by FailScope CV Augmentation Lab.</div>
</div>
</body>
</html>"""
    out.write_text(html_text, encoding="utf-8")
    return out


def write_best_round_summary(rows: Sequence[Dict[str, object]], decision: Dict[str, object], output_path: Path | str) -> Path:
    out = Path(output_path)
    ensure_dir(out.parent)
    history = enrich_history_rows(rows)
    best_round = decision.get("best_round")
    best = next((r for r in history if r.get("round") == best_round), None)
    lines = [
        "FailScope CV - Augmentation Lab Best Round Summary",
        "===================================================",
        f"Decision: {decision.get('decision')}",
        f"Stop reason: {decision.get('stop_reason')}",
        f"Best round: {best_round}",
        f"Best combined score: {decision.get('best_combined_score')}",
        "",
    ]
    if best:
        lines.extend([
            f"Dataset version: {best.get('dataset_version')}",
            f"Train mAP: {best.get('train_map')}",
            f"Validation mAP: {best.get('val_map')}",
            f"Generalization gap: {best.get('generalization_gap')}",
            f"Robustness score: {best.get('robustness_score')}",
            f"Overfit risk score: {best.get('overfit_score')}",
        ])
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def zip_folder(folder: Path | str, zip_path: Path | str) -> Path:
    folder_path = Path(folder)
    zip_file = Path(zip_path)
    ensure_dir(zip_file.parent)
    if zip_file.exists():
        zip_file.unlink()
    with zipfile.ZipFile(zip_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in folder_path.rglob("*"):
            if path.is_file() and path.resolve() != zip_file.resolve():
                zf.write(path, path.relative_to(folder_path))
    return zip_file


def save_json(data: Dict[str, object], path: Path | str) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return p
