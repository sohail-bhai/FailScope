
from pathlib import Path
from datetime import datetime
import html
import shutil
import zipfile

import pandas as pd


REPORT_DIR = Path("outputs/reports")
FAILURE_DIR = Path("outputs/failures")
BENCHMARK_DIR = Path("outputs/model_benchmark")
EVIDENCE_DIR = Path("outputs/evidence_pack")


def slugify(text):
    return (
        str(text)
        .lower()
        .strip()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("-", "_")
    )


def safe_read_csv(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def read_single_model_profile():
    report_path = REPORT_DIR / "failscope_reliability_report.txt"
    if not report_path.exists():
        return "Single Model"

    text = report_path.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        clean = line.strip()
        if clean.lower().startswith("model profile:"):
            return clean.split(":", 1)[1].strip() or "Single Model"

    return "Single Model"


def infer_single_failure_image(stress_type, stress_level, frame_number):
    pattern = f"failure_{stress_type}_L{int(stress_level)}_frame_{int(frame_number)}.jpg"
    path = FAILURE_DIR / pattern
    if path.exists():
        return str(path)

    matches = list(FAILURE_DIR.glob(f"failure_{stress_type}_L{int(stress_level)}_frame_{int(frame_number)}.*"))
    if matches:
        return str(matches[0])

    return ""


def normalize_failure_rows(df, source_mode, model_profile=None, base_dir=None):
    if df.empty:
        return pd.DataFrame()

    df = df.copy()

    if "status" in df.columns:
        df = df[df["status"].astype(str).str.lower() == "failed"].copy()

    if df.empty:
        return df

    if "model_profile" not in df.columns:
        df["model_profile"] = model_profile or "Single Model"

    df["source_mode"] = source_mode

    if "failure_reason" not in df.columns:
        df["failure_reason"] = "Detection failed after stress"

    if "stress_type" in df.columns:
        df["stress_label"] = df["stress_type"].astype(str).str.replace("_", " ", regex=False).str.title()
    else:
        df["stress_label"] = "Unknown"

    if "stress_level" in df.columns:
        df["severity"] = "L" + df["stress_level"].astype(str)
    else:
        df["severity"] = "L?"

    if "frame_number" not in df.columns:
        df["frame_number"] = 0

    if "confidence_drop" in df.columns:
        df["confidence_drop"] = pd.to_numeric(df["confidence_drop"], errors="coerce").fillna(0)

    if "baseline_confidence" in df.columns:
        df["baseline_confidence"] = pd.to_numeric(df["baseline_confidence"], errors="coerce").fillna(0)

    if "stressed_confidence" in df.columns:
        df["stressed_confidence"] = pd.to_numeric(df["stressed_confidence"], errors="coerce").fillna(0)

    if "evidence_image" not in df.columns:
        df["evidence_image"] = ""

    if source_mode == "single":
        df["evidence_image"] = df.apply(
            lambda row: infer_single_failure_image(
                row.get("stress_type", ""),
                row.get("stress_level", 0),
                row.get("frame_number", 0),
            ),
            axis=1,
        )
    else:
        if base_dir is not None:
            base_dir = Path(base_dir)
            df["evidence_image"] = df["evidence_image"].apply(
                lambda value: str((base_dir / value).resolve()) if value and not Path(str(value)).is_absolute() else str(value)
            )

    df["has_image"] = df["evidence_image"].apply(lambda value: bool(value) and Path(str(value)).exists())

    wanted = [
        "source_mode",
        "model_profile",
        "frame_number",
        "stress_type",
        "stress_label",
        "stress_level",
        "severity",
        "class_name",
        "baseline_confidence",
        "stressed_confidence",
        "confidence_drop",
        "iou",
        "failure_reason",
        "evidence_image",
        "has_image",
    ]

    existing = [column for column in wanted if column in df.columns]
    extra = [column for column in df.columns if column not in existing]
    return df[existing + extra].reset_index(drop=True)


def load_single_failures():
    match_path = REPORT_DIR / "failscope_match_results.csv"
    profile = read_single_model_profile()
    df = safe_read_csv(match_path)
    return normalize_failure_rows(df, source_mode="single", model_profile=profile)


def load_benchmark_failures():
    rows = []
    if not BENCHMARK_DIR.exists():
        return pd.DataFrame()

    for model_dir in sorted([path for path in BENCHMARK_DIR.iterdir() if path.is_dir()]):
        match_path = model_dir / "match_results.csv"
        evidence_index_path = model_dir / "failure_evidence_index.csv"

        if evidence_index_path.exists():
            df = safe_read_csv(evidence_index_path)
        else:
            df = safe_read_csv(match_path)

        if df.empty:
            continue

        if "model_profile" in df.columns and not df["model_profile"].dropna().empty:
            profile = str(df["model_profile"].dropna().iloc[0])
        else:
            profile = model_dir.name.replace("_", " ").title()

        normalized = normalize_failure_rows(df, source_mode="benchmark", model_profile=profile, base_dir=model_dir)
        if not normalized.empty:
            rows.append(normalized)

    if rows:
        return pd.concat(rows, ignore_index=True)

    return pd.DataFrame()


def load_all_failures():
    frames = []
    single = load_single_failures()
    benchmark = load_benchmark_failures()

    if not single.empty:
        frames.append(single)
    if not benchmark.empty:
        frames.append(benchmark)

    if frames:
        return pd.concat(frames, ignore_index=True)

    return pd.DataFrame()


def get_failure_summary(failures):
    if failures.empty:
        return {
            "total_failures": 0,
            "images_available": 0,
            "worst_model": "N/A",
            "worst_stress": "N/A",
            "worst_severity": "N/A",
        }

    images_available = int(failures["has_image"].sum()) if "has_image" in failures.columns else 0

    if "model_profile" in failures.columns:
        worst_model = failures["model_profile"].value_counts().index[0]
    else:
        worst_model = "N/A"

    if "stress_label" in failures.columns:
        worst_stress = failures["stress_label"].value_counts().index[0]
    else:
        worst_stress = "N/A"

    if "severity" in failures.columns:
        worst_severity = failures["severity"].value_counts().index[0]
    else:
        worst_severity = "N/A"

    return {
        "total_failures": int(len(failures)),
        "images_available": images_available,
        "worst_model": worst_model,
        "worst_stress": worst_stress,
        "worst_severity": worst_severity,
    }


def copy_evidence_images(selected, output_dir):
    image_dir = output_dir / "side_by_side_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    copied = []
    seen = set()

    if selected.empty or "evidence_image" not in selected.columns:
        return copied

    for _, row in selected.iterrows():
        source = Path(str(row.get("evidence_image", "")))
        if not source.exists() or source in seen:
            continue

        seen.add(source)
        model = slugify(row.get("model_profile", "model"))
        stress = slugify(row.get("stress_type", "stress"))
        level = str(row.get("stress_level", "x"))
        frame = str(row.get("frame_number", "0"))
        target_name = f"{model}_{stress}_L{level}_frame_{frame}_{source.name}"
        target = image_dir / target_name

        shutil.copy2(source, target)
        copied.append(target)

    return copied


def build_html_report(selected, copied_images, summary):
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rows_html = ""
    for _, row in selected.head(60).iterrows():
        rows_html += f"""
        <tr>
          <td>{html.escape(str(row.get("model_profile", "")))}</td>
          <td>{html.escape(str(row.get("stress_label", "")))} {html.escape(str(row.get("severity", "")))}</td>
          <td>{html.escape(str(row.get("frame_number", "")))}</td>
          <td>{html.escape(str(row.get("failure_reason", "")))}</td>
          <td>{float(row.get("baseline_confidence", 0) or 0):.3f}</td>
          <td>{float(row.get("stressed_confidence", 0) or 0):.3f}</td>
        </tr>
        """

    image_html = ""
    for image in copied_images[:30]:
        image_html += f"""
        <div class="img-card">
          <img src="side_by_side_images/{html.escape(image.name)}" />
          <div>{html.escape(image.name)}</div>
        </div>
        """

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>FailScope Evidence Report</title>
<style>
body {{
  font-family: Arial, sans-serif;
  background: #0f172a;
  color: #e5e7eb;
  margin: 32px;
}}
h1, h2 {{ color: #ffffff; }}
.sub {{ color: #94a3b8; margin-bottom: 24px; }}
.cards {{
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 14px;
  margin: 22px 0;
}}
.card {{
  background: linear-gradient(135deg, #111827, #1e293b);
  border: 1px solid #334155;
  border-radius: 16px;
  padding: 16px;
}}
.card .label {{
  color: #93c5fd;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-weight: bold;
}}
.card .value {{
  font-size: 24px;
  font-weight: bold;
  margin-top: 8px;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  background: #111827;
  border-radius: 14px;
  overflow: hidden;
}}
th {{
  background: #2563eb;
  color: white;
  text-align: left;
  padding: 10px;
}}
td {{
  border-bottom: 1px solid #334155;
  padding: 9px;
  color: #e5e7eb;
}}
.gallery {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
}}
.img-card {{
  background: #111827;
  border: 1px solid #334155;
  border-radius: 14px;
  padding: 12px;
  color: #cbd5e1;
  font-size: 12px;
}}
.img-card img {{
  width: 100%;
  border-radius: 10px;
  display: block;
  margin-bottom: 8px;
}}
</style>
</head>
<body>
<h1>FailScope Evidence Report</h1>
<div class="sub">Generated {generated}. Clean frame is shown beside stressed failure frame wherever evidence images are available.</div>

<div class="cards">
  <div class="card"><div class="label">Failures</div><div class="value">{summary["total_failures"]}</div></div>
  <div class="card"><div class="label">Images</div><div class="value">{summary["images_available"]}</div></div>
  <div class="card"><div class="label">Worst Model</div><div class="value">{html.escape(str(summary["worst_model"]))}</div></div>
  <div class="card"><div class="label">Worst Stress</div><div class="value">{html.escape(str(summary["worst_stress"]))}</div></div>
  <div class="card"><div class="label">Worst Level</div><div class="value">{html.escape(str(summary["worst_severity"]))}</div></div>
</div>

<h2>Top Failure Cases</h2>
<table>
<tr>
  <th>Model</th><th>Stress</th><th>Frame</th><th>Failure Reason</th><th>Baseline Conf</th><th>Stressed Conf</th>
</tr>
{rows_html}
</table>

<h2>Side-by-Side Evidence Gallery</h2>
<div class="gallery">
{image_html}
</div>
</body>
</html>"""


def create_evidence_pack(selected, output_dir=EVIDENCE_DIR):
    output_dir = Path(output_dir)

    if output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    selected = selected.copy() if selected is not None else pd.DataFrame()
    summary = get_failure_summary(selected)
    copied_images = copy_evidence_images(selected, output_dir)

    summary_csv = output_dir / "failure_summary.csv"
    selected.to_csv(summary_csv, index=False)

    html_report = output_dir / "evidence_report.html"
    html_report.write_text(build_html_report(selected, copied_images, summary), encoding="utf-8")

    readme = output_dir / "README_EVIDENCE_PACK.txt"
    readme.write_text(
        "FailScope Evidence Pack\\n"
        "Open evidence_report.html to view the failure proof report.\\n"
        "Images are stored in side_by_side_images/.\\n",
        encoding="utf-8",
    )

    zip_path = output_dir / "failscope_evidence_pack.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for path in output_dir.rglob("*"):
            if path.resolve() == zip_path.resolve():
                continue
            if path.is_file():
                zip_file.write(path, arcname=str(path.relative_to(output_dir)))

    return {
        "output_dir": output_dir,
        "summary_csv": summary_csv,
        "html_report": html_report,
        "zip_path": zip_path,
        "copied_images": copied_images,
        "summary": summary,
    }
