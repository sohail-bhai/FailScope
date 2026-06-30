from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

FINAL_DEMO_DIR = Path("outputs/final_demo")
BENCHMARK_DIR = Path("outputs/model_benchmark")
DEMO_REPORT_DIR = Path("outputs/demo_report")
EVIDENCE_DIR = Path("outputs/evidence_pack")

IMPORTANT_BENCHMARK_FILES = [
    "failscope_model_comparison.csv",
    "failscope_model_comparison_stress_summary.csv",
    "failscope_model_comparison_recommendations.csv",
    "failscope_model_comparison_errors.csv",
    "failscope_model_benchmark_outputs.zip",
]

IMPORTANT_DEMO_REPORT_FILES = [
    "failscope_demo_summary.txt",
    "failscope_demo_report.html",
    "failscope_demo_model_ranking.csv",
]

IMPORTANT_EVIDENCE_FILES = [
    "failure_summary.csv",
    "evidence_report.html",
    "failscope_evidence_pack.zip",
    "README_EVIDENCE_PACK.txt",
]


def now_label() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def safe_read_csv(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def reset_final_demo_dir() -> None:
    if FINAL_DEMO_DIR.exists():
        shutil.rmtree(FINAL_DEMO_DIR)
    FINAL_DEMO_DIR.mkdir(parents=True, exist_ok=True)


def copy_file_if_exists(source: Path, target_dir: Path, target_name: str | None = None) -> Path | None:
    source = Path(source)
    target_dir = Path(target_dir)
    if not source.exists() or not source.is_file():
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / (target_name or source.name)
    shutil.copy2(source, target)
    return target


def copy_folder_if_exists(source: Path, target: Path) -> Path | None:
    source = Path(source)
    target = Path(target)
    if not source.exists() or not source.is_dir():
        return None
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    return target


def get_demo_verdict(comparison_df: pd.DataFrame) -> dict[str, Any]:
    if comparison_df.empty or "final_score" not in comparison_df.columns:
        return {
            "best_model": "N/A",
            "best_score": 0.0,
            "weakest_model": "N/A",
            "weakest_score": 0.0,
            "models_tested": 0,
            "verdict": "No benchmark result available.",
        }

    work = comparison_df.copy()
    work["final_score"] = pd.to_numeric(work["final_score"], errors="coerce").fillna(0)
    work = work.sort_values("final_score", ascending=False).reset_index(drop=True)

    best = work.iloc[0]
    weakest = work.iloc[-1]
    best_score = safe_float(best.get("final_score"))
    weakest_score = safe_float(weakest.get("final_score"))

    if best_score >= 85:
        verdict = "Best model is production-ready under the tested stress settings."
    elif best_score >= 70:
        verdict = "Best model is acceptable, but improvement is recommended before high-risk deployment."
    elif best_score >= 45:
        verdict = "Best model is risky and needs improvement before deployment."
    else:
        verdict = "No tested model is deployment-ready under these stress conditions."

    return {
        "best_model": str(best.get("model_profile", "N/A")),
        "best_score": best_score,
        "weakest_model": str(weakest.get("model_profile", "N/A")),
        "weakest_score": weakest_score,
        "models_tested": int(len(work)),
        "verdict": verdict,
    }


def get_weakest_stress_rows(stress_df: pd.DataFrame) -> pd.DataFrame:
    needed = {"model_profile", "stress_type", "stress_level", "robustness_score"}
    if stress_df.empty or not needed.issubset(stress_df.columns):
        return pd.DataFrame()

    work = stress_df.copy()
    work["robustness_score"] = pd.to_numeric(work["robustness_score"], errors="coerce").fillna(0)
    return (
        work.sort_values("robustness_score", ascending=True)
        .groupby("model_profile", as_index=False)
        .first()
        .reset_index(drop=True)
    )


def write_manifest(settings: dict[str, Any], video_name: str, comparison_df: pd.DataFrame, stress_df: pd.DataFrame) -> Path:
    verdict = get_demo_verdict(comparison_df)
    weakest_stress = get_weakest_stress_rows(stress_df)

    manifest = {
        "generated_at": now_label(),
        "video_name": video_name,
        "pipeline": [
            "Model Benchmark",
            "Presentation Summary",
            "Failure Evidence Pack",
            "Final Demo Package",
        ],
        "settings": settings,
        "verdict": verdict,
        "weakest_stress_per_model": weakest_stress.to_dict(orient="records") if not weakest_stress.empty else [],
        "outputs": {
            "final_demo_dir": str(FINAL_DEMO_DIR),
            "benchmark_dir": str(BENCHMARK_DIR),
            "demo_report_dir": str(DEMO_REPORT_DIR),
            "evidence_dir": str(EVIDENCE_DIR),
        },
    }

    path = FINAL_DEMO_DIR / "demo_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def write_readme(verdict: dict[str, Any]) -> Path:
    lines = [
        "FailScope CV - Final Demo Package",
        "=================================",
        "",
        f"Generated: {now_label()}",
        "",
        "Main verdict",
        "------------",
        f"Best model: {verdict['best_model']} ({verdict['best_score']:.2f}/100)",
        f"Weakest model: {verdict['weakest_model']} ({verdict['weakest_score']:.2f}/100)",
        f"Models tested: {verdict['models_tested']}",
        f"Decision: {verdict['verdict']}",
        "",
        "Open these files first",
        "----------------------",
        "presentation/failscope_demo_report.html",
        "evidence/evidence_report.html",
        "benchmark/failscope_model_comparison.csv",
        "demo_manifest.json",
        "",
        "Folder meaning",
        "--------------",
        "benchmark/    -> Strong/Medium/Weak comparison outputs",
        "presentation/ -> judge-friendly report outputs",
        "evidence/     -> side-by-side failure proof and evidence pack",
        "",
    ]
    path = FINAL_DEMO_DIR / "README_FINAL_DEMO.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build_final_demo_html(comparison_df: pd.DataFrame, stress_df: pd.DataFrame, recommendations_df: pd.DataFrame, evidence_summary: dict[str, Any]) -> Path:
    verdict = get_demo_verdict(comparison_df)
    weakest_stress = get_weakest_stress_rows(stress_df)

    if not comparison_df.empty:
        comp = comparison_df.copy()
        if "final_score" in comp.columns:
            comp["final_score"] = pd.to_numeric(comp["final_score"], errors="coerce").fillna(0)
            comp = comp.sort_values("final_score", ascending=False)
        comp_html = comp.head(20).to_html(index=False, escape=True, classes="tbl")
    else:
        comp_html = "<p>No comparison table generated.</p>"

    stress_html = weakest_stress.to_html(index=False, escape=True, classes="tbl") if not weakest_stress.empty else "<p>No weakest stress data generated.</p>"
    rec_html = recommendations_df.head(20).to_html(index=False, escape=True, classes="tbl") if not recommendations_df.empty else "<p>No recommendations generated.</p>"

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>FailScope CV Final Demo</title>
<style>
body {{
  margin: 0;
  font-family: Arial, sans-serif;
  background: #08111f;
  color: #e5e7eb;
}}
.hero {{
  padding: 34px 42px;
  background: radial-gradient(circle at top left, rgba(59,130,246,.36), transparent 34%), linear-gradient(135deg,#020617,#111827);
  border-bottom: 1px solid #334155;
}}
.hero h1 {{ margin: 0; font-size: 34px; }}
.hero p {{ color: #cbd5e1; max-width: 980px; line-height: 1.55; }}
.wrap {{ padding: 28px 42px 48px; }}
.cards {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px; margin: 20px 0 28px; }}
.card {{ background: linear-gradient(135deg,#0f172a,#1e293b); border: 1px solid #334155; border-radius: 18px; padding: 18px; }}
.label {{ color: #93c5fd; font-size: 12px; text-transform: uppercase; letter-spacing: .08em; }}
.value {{ font-size: 24px; font-weight: 800; margin-top: 9px; color: #fff; }}
.sub {{ color: #94a3b8; margin-top: 6px; font-size: 13px; }}
h2 {{ margin-top: 34px; color: #f8fafc; }}
.tbl {{ border-collapse: collapse; width: 100%; background: #0f172a; font-size: 13px; border: 1px solid #334155; }}
.tbl th {{ background: #2563eb; color: white; padding: 10px; text-align: left; }}
.tbl td {{ border-top: 1px solid #334155; padding: 9px; color: #e5e7eb; }}
.verdict {{ padding: 18px 20px; border-radius: 18px; background: rgba(34,197,94,.12); border: 1px solid rgba(34,197,94,.3); }}
</style>
</head>
<body>
<div class="hero">
  <h1>FailScope CV Final Demo Report</h1>
  <p>One-click pipeline output: model benchmark, presentation summary, failure evidence pack, and final deployment verdict.</p>
</div>
<div class="wrap">
  <div class="cards">
    <div class="card"><div class="label">Best Model</div><div class="value">{verdict['best_model']}</div><div class="sub">{verdict['best_score']:.2f}/100</div></div>
    <div class="card"><div class="label">Weakest Model</div><div class="value">{verdict['weakest_model']}</div><div class="sub">{verdict['weakest_score']:.2f}/100</div></div>
    <div class="card"><div class="label">Models Tested</div><div class="value">{verdict['models_tested']}</div><div class="sub">same video</div></div>
    <div class="card"><div class="label">Failures</div><div class="value">{evidence_summary.get('total_failures', 0)}</div><div class="sub">detected evidence rows</div></div>
    <div class="card"><div class="label">Images</div><div class="value">{evidence_summary.get('images_available', 0)}</div><div class="sub">side-by-side proof</div></div>
  </div>

  <div class="verdict"><b>Deployment decision:</b> {verdict['verdict']}</div>

  <h2>Model Ranking</h2>
  {comp_html}

  <h2>Weakest Stress Per Model</h2>
  {stress_html}

  <h2>Recommendations</h2>
  {rec_html}
</div>
</body>
</html>"""

    path = FINAL_DEMO_DIR / "failscope_final_demo_report.html"
    path.write_text(html, encoding="utf-8")
    return path


def make_zip(zip_path: Path, source_dir: Path) -> Path:
    zip_path = Path(zip_path)
    source_dir = Path(source_dir)
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for path in source_dir.rglob("*"):
            if not path.is_file():
                continue
            if path.resolve() == zip_path.resolve():
                continue
            zip_file.write(path, arcname=str(path.relative_to(source_dir)))
    return zip_path


def create_final_demo_package(
    *,
    settings: dict[str, Any],
    video_name: str,
    comparison_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    recommendations_df: pd.DataFrame,
    evidence_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reset_final_demo_dir()

    benchmark_target = FINAL_DEMO_DIR / "benchmark"
    presentation_target = FINAL_DEMO_DIR / "presentation"
    evidence_target = FINAL_DEMO_DIR / "evidence"

    for name in IMPORTANT_BENCHMARK_FILES:
        copy_file_if_exists(BENCHMARK_DIR / name, benchmark_target)

    for name in IMPORTANT_DEMO_REPORT_FILES:
        copy_file_if_exists(DEMO_REPORT_DIR / name, presentation_target)

    for name in IMPORTANT_EVIDENCE_FILES:
        copy_file_if_exists(EVIDENCE_DIR / name, evidence_target)

    copy_folder_if_exists(EVIDENCE_DIR / "side_by_side_images", evidence_target / "side_by_side_images")

    evidence_summary = (evidence_result or {}).get("summary", {}) if isinstance(evidence_result, dict) else {}
    final_html = build_final_demo_html(comparison_df, stress_df, recommendations_df, evidence_summary)
    manifest_path = write_manifest(settings, video_name, comparison_df, stress_df)
    readme_path = write_readme(get_demo_verdict(comparison_df))

    zip_path = make_zip(FINAL_DEMO_DIR / "failscope_final_demo_package.zip", FINAL_DEMO_DIR)

    return {
        "final_demo_dir": FINAL_DEMO_DIR,
        "benchmark_dir": benchmark_target,
        "presentation_dir": presentation_target,
        "evidence_dir": evidence_target,
        "final_html": final_html,
        "manifest_path": manifest_path,
        "readme_path": readme_path,
        "zip_path": zip_path,
        "verdict": get_demo_verdict(comparison_df),
        "weakest_stress_df": get_weakest_stress_rows(stress_df),
    }
