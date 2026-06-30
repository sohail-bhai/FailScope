from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.augmentation_guard import (  # noqa: E402
    DEFAULT_AUGMENTATIONS,
    GuardConfig,
    create_augmented_round,
    detect_overfitting,
    enrich_history_rows,
    ensure_dir,
    make_html_report,
    parse_ultralytics_results_csv,
    save_json,
    simulate_round_metrics,
    update_data_yaml_for_round,
    write_best_round_summary,
    write_history_csv,
    zip_folder,
)

st.set_page_config(
    page_title="FailScope Augmentation Lab",
    page_icon="🛡️",
    layout="wide",
)

APP_CSS = """
<style>
:root {
  --fs-bg: #07111f;
  --fs-panel: rgba(14, 27, 46, 0.86);
  --fs-panel-2: rgba(18, 36, 61, 0.90);
  --fs-text: #edf6ff;
  --fs-muted: #9db4cc;
  --fs-good: #2ee59d;
  --fs-warn: #ffd166;
  --fs-bad: #ff5c7a;
  --fs-blue: #4895ef;
  --fs-line: #243a57;
}
.block-container { padding-top: 1.3rem; }
.fs-hero {
  padding: 28px 30px;
  border: 1px solid var(--fs-line);
  border-radius: 26px;
  background: radial-gradient(circle at top left, rgba(46,229,157,.20), transparent 30%),
              linear-gradient(135deg, rgba(72,149,239,.16), rgba(7,17,31,.70));
  box-shadow: 0 22px 70px rgba(0,0,0,.22);
  margin-bottom: 20px;
}
.fs-hero h1 { margin: 0; font-size: 2.15rem; letter-spacing: -0.04em; }
.fs-hero p { color: var(--fs-muted); font-size: 1.02rem; line-height: 1.55; margin: 10px 0 0; }
.fs-card {
  border: 1px solid var(--fs-line);
  border-radius: 22px;
  padding: 19px 20px;
  background: linear-gradient(180deg, rgba(18,36,61,.92), rgba(14,27,46,.78));
  min-height: 118px;
}
.fs-label { color: var(--fs-muted); font-size: .82rem; }
.fs-value { color: var(--fs-text); font-size: 1.85rem; font-weight: 850; margin-top: 7px; }
.fs-good { color: var(--fs-good); }
.fs-warn { color: var(--fs-warn); }
.fs-bad { color: var(--fs-bad); }
.fs-pill {
  display:inline-block; padding: 8px 13px; border-radius: 999px; font-weight: 800;
  border: 1px solid var(--fs-line); background: rgba(255,255,255,.04);
}
.fs-pill.stop { color: var(--fs-bad); border-color: rgba(255,92,122,.36); background: rgba(255,92,122,.12); }
.fs-pill.continue { color: var(--fs-good); border-color: rgba(46,229,157,.36); background: rgba(46,229,157,.12); }
.fs-small { color: var(--fs-muted); font-size: .88rem; }
</style>
"""

st.markdown(APP_CSS, unsafe_allow_html=True)

OUTPUT_ROOT = ROOT / "outputs" / "augmentation_lab"
ROUND_ROOT = ROOT / "augmentation_lab"


def as_df(rows: List[Dict[str, object]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(enrich_history_rows(rows))
    preferred = [
        "round",
        "dataset_version",
        "added_augmented_images",
        "train_map",
        "val_map",
        "generalization_gap",
        "train_loss",
        "val_loss",
        "robustness_score",
        "combined_score",
        "overfit_score",
        "best_round_so_far",
    ]
    cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]
    return df[cols]


def render_kpi(label: str, value: str, tone: str = "") -> None:
    cls = f"fs-value {tone}" if tone else "fs-value"
    st.markdown(
        f"<div class='fs-card'><div class='fs-label'>{label}</div><div class='{cls}'>{value}</div></div>",
        unsafe_allow_html=True,
    )


def render_decision(decision: Dict[str, object]) -> None:
    stop = bool(decision.get("should_stop"))
    pill_class = "stop" if stop else "continue"
    st.markdown(
        f"<span class='fs-pill {pill_class}'>{decision.get('decision')}</span>",
        unsafe_allow_html=True,
    )
    st.write(f"**Reason:** {decision.get('stop_reason')}")


def save_all_outputs(rows: List[Dict[str, object]], decision: Dict[str, object]) -> Dict[str, Path]:
    ensure_dir(OUTPUT_ROOT)
    history_csv = write_history_csv(enrich_history_rows(rows), OUTPUT_ROOT / "augmentation_history.csv")
    report_html = make_html_report(rows, decision, OUTPUT_ROOT / "overfitting_report.html")
    summary_txt = write_best_round_summary(rows, decision, OUTPUT_ROOT / "best_round_summary.txt")
    decision_json = save_json(decision, OUTPUT_ROOT / "guard_decision.json")
    zip_path = zip_folder(OUTPUT_ROOT, OUTPUT_ROOT / "augmentation_lab_outputs.zip")
    return {
        "history_csv": history_csv,
        "report_html": report_html,
        "summary_txt": summary_txt,
        "decision_json": decision_json,
        "zip_path": zip_path,
    }


def download_button_for(path: Path, label: str, mime: str = "application/octet-stream") -> None:
    if path.exists():
        st.download_button(
            label,
            data=path.read_bytes(),
            file_name=path.name,
            mime=mime,
            use_container_width=True,
        )


st.markdown(
    """
<div class="fs-hero">
  <h1>🛡️ FailScope CV - Augmentation Lab + Overfitting Guard</h1>
  <p>
    Add visual augmentation round by round, measure whether validation reliability is still improving,
    and stop automatically before extra augmentation starts overfitting the model.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Lab Controls")
    mode = st.radio(
        "Mode",
        [
            "Fast Guard Demo (no training)",
            "Dataset Augmentation Only",
            "Real YOLO Training Guard",
        ],
        help="Start with Fast Guard Demo. Real YOLO training can take time.",
    )

    max_rounds = st.slider("Maximum augmentation rounds", 2, 8, 5)
    patience = st.slider("Guard patience", 1, 4, 2)
    min_delta = st.slider("Minimum improvement needed", 0.001, 0.050, 0.010, step=0.001, format="%.3f")
    max_gap = st.slider("Max train/validation gap", 0.05, 0.40, 0.18, step=0.01)
    robustness_drop = st.slider("Allowed robustness drop", 0.5, 10.0, 2.0, step=0.5)

    st.divider()
    selected_augs = st.multiselect(
        "Augmentation types",
        DEFAULT_AUGMENTATIONS,
        default=["blur", "low_light", "occlusion", "noise"],
    )
    severity = st.slider("Augmentation severity", 1, 3, 1)
    max_images = st.number_input("Max original train images per round", min_value=10, max_value=5000, value=250, step=10)

config = GuardConfig(
    patience=patience,
    min_delta=min_delta,
    max_generalization_gap=max_gap,
    robustness_patience_drop=robustness_drop,
)

st.info(
    "This module is add-only. It does not replace `app.py`, `app_model_benchmark.py`, `app_presentation_mode.py`, or Failure Explorer."
)

if mode == "Fast Guard Demo (no training)":
    st.subheader("Fast Guard Demo")
    st.caption("This creates deterministic sample metrics so you can show the overfitting guard story instantly.")
    seed = st.number_input("Demo seed", min_value=1, max_value=999, value=7, step=1)

    if st.button("Run Guard Demo", type="primary", use_container_width=True):
        rows = simulate_round_metrics(max_rounds=max_rounds, seed=int(seed))
        decision = detect_overfitting(rows, config)
        paths = save_all_outputs(rows, decision)
        st.session_state["augmentation_rows"] = rows
        st.session_state["augmentation_decision"] = decision
        st.session_state["augmentation_paths"] = {k: str(v) for k, v in paths.items()}
        st.success("Guard demo complete. Outputs saved in outputs/augmentation_lab.")

elif mode == "Dataset Augmentation Only":
    st.subheader("Dataset Augmentation Only")
    st.caption("Creates round folders and augmented images. It does not train the model yet.")
    base_dataset = st.text_input(
        "Base YOLO dataset folder",
        value=str(ROOT / "datasets" / "medium"),
        help="Example: F:\\sohail\\FailScope\\failscope-cv-step1-baseline\\datasets\\medium",
    )

    if st.button("Create Augmentation Rounds", type="primary", use_container_width=True):
        base = Path(base_dataset)
        if not base.exists():
            st.error(f"Dataset folder not found: {base}")
        else:
            rows: List[Dict[str, object]] = []
            for r in range(0, max_rounds + 1):
                if r == 0:
                    round_dir = ROUND_ROOT / "round_0_original"
                    if round_dir.exists():
                        shutil.rmtree(round_dir)
                    shutil.copytree(base, round_dir)
                    rows.append({
                        "round": 0,
                        "dataset_version": "round_0_original",
                        "dataset_dir": str(round_dir),
                        "added_augmented_images": 0,
                        "train_map": 0.0,
                        "val_map": 0.0,
                        "train_loss": 0.0,
                        "val_loss": 0.0,
                        "robustness_score": 0.0,
                    })
                else:
                    round_dir = ROUND_ROOT / f"round_{r}_augmented"
                    stats = create_augmented_round(
                        base_dataset_dir=base,
                        round_dataset_dir=round_dir,
                        round_index=r,
                        augmentations=selected_augs,
                        severity=severity,
                        max_images=int(max_images),
                    )
                    rows.append({
                        "round": r,
                        "dataset_version": f"round_{r}_augmented",
                        "dataset_dir": str(round_dir),
                        "added_augmented_images": stats.get("created_augmented_images", 0),
                        "train_map": 0.0,
                        "val_map": 0.0,
                        "train_loss": 0.0,
                        "val_loss": 0.0,
                        "robustness_score": 0.0,
                        "notes": stats.get("errors", ""),
                    })
            decision = detect_overfitting(rows, config)
            paths = save_all_outputs(rows, decision)
            st.session_state["augmentation_rows"] = rows
            st.session_state["augmentation_decision"] = decision
            st.session_state["augmentation_paths"] = {k: str(v) for k, v in paths.items()}
            st.success("Augmented round folders created. Add metrics later or run Real YOLO Training Guard.")

else:
    st.subheader("Real YOLO Training Guard")
    st.warning(
        "This mode trains YOLO round by round. Use small epochs first. Keep using `python -m streamlit run app_augmentation_lab.py` from your venv."
    )
    base_dataset = st.text_input("Base YOLO dataset folder", value=str(ROOT / "datasets" / "medium"))
    data_yaml = st.text_input("YOLO data.yaml path", value=str(ROOT / "datasets" / "medium" / "data.yaml"))
    starting_model = st.text_input("Starting model path", value=str(ROOT / "models" / "medium" / "medium_model.pt"))
    epochs = st.number_input("Epochs per round", min_value=1, max_value=100, value=5, step=1)
    imgsz = st.number_input("Image size", min_value=320, max_value=1280, value=640, step=32)
    train_project = st.text_input("Training output folder", value=str(OUTPUT_ROOT / "train_runs"))

    confirm = st.checkbox("I understand this can take time and will train multiple YOLO rounds")
    if st.button("Start Real Guard Training", type="primary", use_container_width=True, disabled=not confirm):
        base = Path(base_dataset)
        yaml_path = Path(data_yaml)
        model_path = Path(starting_model)
        if not base.exists():
            st.error(f"Dataset folder not found: {base}")
            st.stop()
        if not yaml_path.exists():
            st.error(f"data.yaml not found: {yaml_path}")
            st.stop()
        if not model_path.exists():
            st.error(f"Starting model not found: {model_path}")
            st.stop()

        try:
            from ultralytics import YOLO
        except Exception as exc:
            st.error("Ultralytics is not available in this Python environment. Activate venv and install/use your existing project dependencies.")
            st.exception(exc)
            st.stop()

        rows: List[Dict[str, object]] = []
        current_model = str(model_path)
        progress = st.progress(0)
        log_box = st.empty()
        stopped = False

        for r in range(0, max_rounds + 1):
            log_box.info(f"Preparing round {r}...")
            if r == 0:
                round_dir = ROUND_ROOT / "round_0_original"
                if round_dir.exists():
                    shutil.rmtree(round_dir)
                shutil.copytree(base, round_dir)
                added = 0
            else:
                round_dir = ROUND_ROOT / f"round_{r}_augmented"
                stats = create_augmented_round(
                    base_dataset_dir=base,
                    round_dataset_dir=round_dir,
                    round_index=r,
                    augmentations=selected_augs,
                    severity=severity,
                    max_images=int(max_images),
                )
                added = int(stats.get("created_augmented_images", 0))

            round_yaml = update_data_yaml_for_round(yaml_path, round_dir)
            log_box.info(f"Training round {r} with dataset: {round_dir}")
            model = YOLO(current_model)
            result = model.train(
                data=str(round_yaml),
                epochs=int(epochs),
                imgsz=int(imgsz),
                project=str(train_project),
                name=f"augmentation_round_{r}",
                exist_ok=True,
            )
            save_dir = Path(getattr(result, "save_dir", Path(train_project) / f"augmentation_round_{r}"))
            metrics = parse_ultralytics_results_csv(save_dir / "results.csv")
            best_model = save_dir / "weights" / "best.pt"
            if best_model.exists():
                current_model = str(best_model)

            rows.append({
                "round": r,
                "dataset_version": "round_0_original" if r == 0 else f"round_{r}_augmented",
                "dataset_dir": str(round_dir),
                "added_augmented_images": added,
                "train_map": metrics.get("train_map", 0.0),
                "val_map": metrics.get("val_map", 0.0),
                "val_map_50_95": metrics.get("val_map_50_95", 0.0),
                "train_loss": metrics.get("train_loss", 0.0),
                "val_loss": metrics.get("val_loss", 0.0),
                "robustness_score": metrics.get("robustness_score", 0.0),
                "model_path": current_model,
            })

            decision = detect_overfitting(rows, config)
            paths = save_all_outputs(rows, decision)
            progress.progress((r + 1) / (max_rounds + 1))
            if decision.get("should_stop") and r > 0:
                stopped = True
                best_index = decision.get("best_index")
                try:
                    best_model_path = rows[int(best_index)].get("model_path")
                    if best_model_path and Path(str(best_model_path)).exists():
                        improved_dir = ensure_dir(ROOT / "models" / "improved")
                        shutil.copy2(str(best_model_path), improved_dir / "improved_model.pt")
                except Exception:
                    pass
                break

        final_decision = detect_overfitting(rows, config)
        final_paths = save_all_outputs(rows, final_decision)
        st.session_state["augmentation_rows"] = rows
        st.session_state["augmentation_decision"] = final_decision
        st.session_state["augmentation_paths"] = {k: str(v) for k, v in final_paths.items()}
        if stopped:
            st.success("Overfitting guard stopped augmentation and kept the best round.")
        else:
            st.success("Training rounds finished without triggering the stop rule.")

rows = st.session_state.get("augmentation_rows", [])
decision = st.session_state.get("augmentation_decision")
paths = st.session_state.get("augmentation_paths", {})

if rows and decision:
    st.divider()
    st.subheader("Guard Decision")
    render_decision(decision)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Best Round", str(decision.get("best_round", "-")), "fs-good")
    with c2:
        render_kpi("Best Score", f"{float(decision.get('best_combined_score', 0)):.1f}/100", "fs-good")
    with c3:
        render_kpi("Latest Round", str(decision.get("latest_round", "-")))
    with c4:
        latest_tone = "fs-bad" if decision.get("should_stop") else "fs-good"
        render_kpi("Latest Score", f"{float(decision.get('latest_combined_score', 0)):.1f}/100", latest_tone)

    df = as_df(rows)
    st.subheader("Round History")
    st.dataframe(df, use_container_width=True, hide_index=True)

    chart_cols = st.columns(2)
    with chart_cols[0]:
        st.markdown("#### Train vs Validation mAP")
        if {"round", "train_map", "val_map"}.issubset(df.columns):
            st.line_chart(df.set_index("round")[["train_map", "val_map"]])
    with chart_cols[1]:
        st.markdown("#### Train vs Validation Loss")
        if {"round", "train_loss", "val_loss"}.issubset(df.columns):
            st.line_chart(df.set_index("round")[["train_loss", "val_loss"]])

    chart_cols2 = st.columns(2)
    with chart_cols2[0]:
        st.markdown("#### Generalization Gap")
        if {"round", "generalization_gap"}.issubset(df.columns):
            st.bar_chart(df.set_index("round")[["generalization_gap"]])
    with chart_cols2[1]:
        st.markdown("#### Robustness Score")
        if {"round", "robustness_score"}.issubset(df.columns):
            st.line_chart(df.set_index("round")[["robustness_score"]])

    st.subheader("Outputs")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        download_button_for(Path(paths.get("history_csv", "")), "Download History CSV", "text/csv")
    with d2:
        download_button_for(Path(paths.get("report_html", "")), "Download HTML Report", "text/html")
    with d3:
        download_button_for(Path(paths.get("summary_txt", "")), "Download Best Summary", "text/plain")
    with d4:
        download_button_for(Path(paths.get("zip_path", "")), "Download Output ZIP", "application/zip")

else:
    st.markdown(
        """
### What this adds

- Creates augmentation rounds safely.
- Tracks train/validation behavior after every round.
- Detects overfitting using validation drop, loss divergence, train/validation gap, and robustness regression.
- Saves judge-friendly outputs in `outputs/augmentation_lab/`.

Start with **Fast Guard Demo** to verify the dashboard instantly, then move to **Dataset Augmentation Only** or **Real YOLO Training Guard**.
"""
    )
