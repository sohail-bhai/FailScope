from pathlib import Path
from datetime import datetime
import html

import pandas as pd
import streamlit as st

from src.dashboard_charts import render_benchmark_graphs


BENCHMARK_DIR = Path("outputs/model_benchmark")
DEMO_REPORT_DIR = Path("outputs/demo_report")

COMPARISON_CSV = BENCHMARK_DIR / "failscope_model_comparison.csv"
STRESS_CSV = BENCHMARK_DIR / "failscope_model_comparison_stress_summary.csv"
RECOMMENDATIONS_CSV = BENCHMARK_DIR / "failscope_model_comparison_recommendations.csv"


def initialize_state():
    if "demo_report_html" not in st.session_state:
        st.session_state["demo_report_html"] = None

    if "demo_report_txt" not in st.session_state:
        st.session_state["demo_report_txt"] = None


def load_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def score_label(score: float) -> str:
    if score >= 85:
        return "Production-ready"
    if score >= 70:
        return "Acceptable with improvements"
    if score >= 45:
        return "Risky / needs improvement"
    return "Not deployment-ready"


def risk_level(score: float) -> str:
    if score >= 85:
        return "Low"
    if score >= 70:
        return "Medium"
    if score >= 45:
        return "High"
    return "Critical"


def safe_float(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def format_percent(value):
    value = safe_float(value)
    return f"{value * 100:.2f}%"


def format_score(value):
    value = safe_float(value)
    return f"{value:.2f}/100"


def normalize_comparison_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    df = df.copy()

    numeric_columns = [
        "final_score",
        "baseline_quality_score",
        "baseline_coverage_rate",
        "average_baseline_confidence",
        "average_robustness_score",
        "average_survival_rate",
        "average_failure_rate",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    if "final_score" in df.columns:
        df["deployment_decision"] = df["final_score"].apply(score_label)
        df["risk_level"] = df["final_score"].apply(risk_level)

    return df


def get_ranked_models(comparison_df: pd.DataFrame) -> pd.DataFrame:
    if comparison_df.empty or "final_score" not in comparison_df.columns:
        return comparison_df

    ranked = comparison_df.copy()
    if "rank" in ranked.columns:
        ranked = ranked.drop(columns=["rank"])

    ranked = ranked.sort_values("final_score", ascending=False).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked


def build_demo_summary_text(comparison_df, stress_df, recommendations_df):
    if comparison_df.empty:
        return "No benchmark comparison data found."

    ranked = get_ranked_models(comparison_df)
    best = ranked.iloc[0]
    weakest = ranked.iloc[-1]

    lines = []
    lines.append("FailScope CV Demo Report")
    lines.append("=" * 60)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("Executive Summary")
    lines.append("-" * 60)
    lines.append(
        f"FailScope tested {len(ranked)} model profile(s) on the same video using the same stress conditions."
    )
    lines.append(
        f"Best model: {best.get('model_profile', 'N/A')} with score {safe_float(best.get('final_score')):.2f}/100."
    )
    lines.append(
        f"Weakest model: {weakest.get('model_profile', 'N/A')} with score {safe_float(weakest.get('final_score')):.2f}/100."
    )
    lines.append("")
    lines.append("Model Ranking")
    lines.append("-" * 60)

    for _, row in ranked.iterrows():
        lines.append(
            f"{int(row['rank'])}. {row.get('model_profile', 'N/A')} | "
            f"Score: {safe_float(row.get('final_score')):.2f}/100 | "
            f"Baseline Coverage: {format_percent(row.get('baseline_coverage_rate'))} | "
            f"Failure Rate: {format_percent(row.get('average_failure_rate'))} | "
            f"Risk: {row.get('risk_level', 'N/A')}"
        )

    lines.append("")
    lines.append("Deployment Decision")
    lines.append("-" * 60)

    for _, row in ranked.iterrows():
        lines.append(
            f"{row.get('model_profile', 'N/A')}: {row.get('deployment_decision', 'N/A')}"
        )

    if not stress_df.empty and {"model_profile", "stress_type", "stress_level", "robustness_score"}.issubset(stress_df.columns):
        lines.append("")
        lines.append("Weakest Stress Per Model")
        lines.append("-" * 60)

        stress_work = stress_df.copy()
        stress_work["robustness_score"] = pd.to_numeric(stress_work["robustness_score"], errors="coerce").fillna(0)

        for profile, group in stress_work.groupby("model_profile"):
            weakest_row = group.sort_values("robustness_score", ascending=True).iloc[0]
            lines.append(
                f"{profile}: {weakest_row.get('stress_type', 'N/A')} L{int(weakest_row.get('stress_level', 0))} "
                f"with robustness {safe_float(weakest_row.get('robustness_score')):.2f}/100"
            )

    if not recommendations_df.empty:
        lines.append("")
        lines.append("Recommendations")
        lines.append("-" * 60)

        for _, row in recommendations_df.head(12).iterrows():
            model_name = row.get("model_profile", "N/A")
            priority = row.get("priority", row.get("severity", "N/A"))
            issue = row.get("issue", row.get("category", "N/A"))
            advice = row.get("recommendation", row.get("advice", "N/A"))
            lines.append(f"[{model_name}] {priority} - {issue}: {advice}")

    return "\n".join(lines)


def df_to_html_table(df: pd.DataFrame, max_rows=30):
    if df.empty:
        return "<p>No data available.</p>"

    return df.head(max_rows).to_html(index=False, escape=True, classes="report-table")


def build_demo_report_html(comparison_df, stress_df, recommendations_df):
    ranked = get_ranked_models(comparison_df)

    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if ranked.empty:
        body = "<p>No benchmark comparison data found.</p>"
    else:
        best = ranked.iloc[0]
        weakest = ranked.iloc[-1]

        cards = f"""
        <div class="cards">
            <div class="card">
                <div class="card-title">Best Model</div>
                <div class="card-value">{html.escape(str(best.get('model_profile', 'N/A')))}</div>
                <div class="card-sub">{format_score(best.get('final_score'))}</div>
            </div>
            <div class="card">
                <div class="card-title">Weakest Model</div>
                <div class="card-value">{html.escape(str(weakest.get('model_profile', 'N/A')))}</div>
                <div class="card-sub">{format_score(weakest.get('final_score'))}</div>
            </div>
            <div class="card">
                <div class="card-title">Models Tested</div>
                <div class="card-value">{len(ranked)}</div>
                <div class="card-sub">same video, same stress settings</div>
            </div>
        </div>
        """

        body = f"""
        {cards}

        <h2>Executive Summary</h2>
        <p>
            FailScope compares model reliability under real-world visual stress conditions.
            In this benchmark, <b>{html.escape(str(best.get('model_profile', 'N/A')))}</b>
            performed best with a score of <b>{format_score(best.get('final_score'))}</b>,
            while <b>{html.escape(str(weakest.get('model_profile', 'N/A')))}</b>
            showed the highest deployment risk.
        </p>

        <h2>Model Ranking</h2>
        {df_to_html_table(ranked)}

        <h2>Stress Summary</h2>
        {df_to_html_table(stress_df)}

        <h2>Recommendations</h2>
        {df_to_html_table(recommendations_df)}
        """

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>FailScope CV Demo Report</title>
<style>
body {{
    font-family: Arial, sans-serif;
    margin: 40px;
    background: #f6f8fb;
    color: #172033;
}}
h1 {{
    color: #0f172a;
    margin-bottom: 4px;
}}
h2 {{
    margin-top: 32px;
    color: #1e293b;
}}
.subtitle {{
    color: #64748b;
    margin-bottom: 28px;
}}
.cards {{
    display: flex;
    gap: 16px;
    margin: 24px 0;
}}
.card {{
    background: white;
    border-radius: 14px;
    padding: 18px;
    flex: 1;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    border: 1px solid #e2e8f0;
}}
.card-title {{
    color: #64748b;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}}
.card-value {{
    color: #0f172a;
    font-size: 26px;
    font-weight: 700;
    margin-top: 8px;
}}
.card-sub {{
    color: #475569;
    margin-top: 6px;
}}
.report-table {{
    border-collapse: collapse;
    width: 100%;
    background: white;
    font-size: 13px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
}}
.report-table th {{
    background: #0f172a;
    color: white;
    padding: 10px;
    text-align: left;
}}
.report-table td {{
    padding: 9px;
    border-bottom: 1px solid #e2e8f0;
}}
.report-table tr:nth-child(even) {{
    background: #f8fafc;
}}
.footer {{
    margin-top: 40px;
    color: #64748b;
    font-size: 12px;
}}
</style>
</head>
<body>
<h1>FailScope CV Demo Report</h1>
<div class="subtitle">Generated: {generated}</div>
{body}
<div class="footer">FailScope CV — Computer Vision Reliability Stress Testing</div>
</body>
</html>
"""


def save_demo_reports(comparison_df, stress_df, recommendations_df):
    DEMO_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    txt_report = build_demo_summary_text(comparison_df, stress_df, recommendations_df)
    html_report = build_demo_report_html(comparison_df, stress_df, recommendations_df)

    txt_path = DEMO_REPORT_DIR / "failscope_demo_summary.txt"
    html_path = DEMO_REPORT_DIR / "failscope_demo_report.html"

    txt_path.write_text(txt_report, encoding="utf-8")
    html_path.write_text(html_report, encoding="utf-8")

    st.session_state["demo_report_txt"] = txt_report
    st.session_state["demo_report_html"] = html_report

    return txt_path, html_path


def main():
    initialize_state()

    st.set_page_config(
        page_title="FailScope Presentation Mode",
        page_icon="🎤",
        layout="wide",
    )

    st.title("FailScope CV — Presentation Mode")
    st.subheader("Turn benchmark outputs into a clean demo story")

    st.markdown(
        """
        Run the model benchmark first, then open this page to get a judge-friendly comparison:
        ranking, risk level, deployment decision, weakest stress, recommendations, and downloadable demo report.
        """
    )

    comparison_df = normalize_comparison_df(load_csv_if_exists(COMPARISON_CSV))
    stress_df = load_csv_if_exists(STRESS_CSV)
    recommendations_df = load_csv_if_exists(RECOMMENDATIONS_CSV)

    if comparison_df.empty:
        st.error(
            "No model benchmark comparison found. Run `app_model_benchmark.py` first, "
            "then come back to Presentation Mode."
        )
        st.code(str(COMPARISON_CSV))
        return

    ranked_df = get_ranked_models(comparison_df)

    st.divider()
    st.header("Demo Verdict")

    best = ranked_df.iloc[0]
    weakest = ranked_df.iloc[-1]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best Model", best.get("model_profile", "N/A"))
    col2.metric("Best Score", format_score(best.get("final_score")))
    col3.metric("Weakest Model", weakest.get("model_profile", "N/A"))
    col4.metric("Weakest Score", format_score(weakest.get("final_score")))

    st.success(
        f"{best.get('model_profile', 'N/A')} is the strongest candidate with "
        f"{format_score(best.get('final_score'))}."
    )

    if safe_float(weakest.get("final_score")) < 45:
        st.warning(
            f"{weakest.get('model_profile', 'N/A')} is not deployment-ready. "
            "This is useful proof that FailScope can expose unreliable models."
        )

    st.subheader("Model Ranking")

    display_columns = [
        column for column in [
            "rank",
            "model_profile",
            "final_score",
            "label",
            "deployment_decision",
            "risk_level",
            "baseline_coverage_rate",
            "average_survival_rate",
            "average_failure_rate",
            "weakest_stress",
        ]
        if column in ranked_df.columns
    ]

    render_benchmark_graphs(
        comparison_df=ranked_df,
        stress_summary_df=stress_df,
        recommendations_df=recommendations_df,
    )

    st.dataframe(ranked_df[display_columns], use_container_width=True)

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Final Score Comparison")
        st.bar_chart(ranked_df.set_index("model_profile")["final_score"])

    with chart_col2:
        st.subheader("Failure Rate Comparison")
        if "average_failure_rate" in ranked_df.columns:
            st.bar_chart(ranked_df.set_index("model_profile")["average_failure_rate"])

    st.subheader("Judge Explanation")

    explanation = (
        "FailScope tested the same video across multiple model profiles under identical stress conditions. "
        "The benchmark shows how reliability changes from strong to weak models. "
        "A model is not judged only by clean detection; it is judged by whether it survives blur, low light, "
        "occlusion, camera shake, compression, noise, and distance degradation."
    )

    st.info(explanation)

    st.subheader("Weakest Stress Per Model")

    if not stress_df.empty and {"model_profile", "stress_type", "stress_level", "robustness_score"}.issubset(stress_df.columns):
        stress_work = stress_df.copy()
        stress_work["robustness_score"] = pd.to_numeric(stress_work["robustness_score"], errors="coerce").fillna(0)

        weakest_rows = (
            stress_work.sort_values("robustness_score", ascending=True)
            .groupby("model_profile", as_index=False)
            .first()
        )

        st.dataframe(
            weakest_rows[
                [
                    column for column in [
                        "model_profile",
                        "stress_type",
                        "stress_level",
                        "robustness_score",
                        "survival_rate",
                        "failure_rate",
                    ]
                    if column in weakest_rows.columns
                ]
            ],
            use_container_width=True,
        )
    else:
        st.info("Stress summary is not available or does not contain expected columns.")

    st.subheader("Recommendations")

    if recommendations_df.empty:
        st.info("No recommendation file found.")
    else:
        st.dataframe(recommendations_df, use_container_width=True)

    st.divider()
    st.header("Download Demo Report")

    txt_path, html_path = save_demo_reports(ranked_df, stress_df, recommendations_df)

    download_col1, download_col2, download_col3 = st.columns(3)

    with download_col1:
        st.download_button(
            "Download Demo Summary TXT",
            data=txt_path.read_bytes(),
            file_name="failscope_demo_summary.txt",
            mime="text/plain",
        )

    with download_col2:
        st.download_button(
            "Download Demo Report HTML",
            data=html_path.read_bytes(),
            file_name="failscope_demo_report.html",
            mime="text/html",
        )

    with download_col3:
        st.download_button(
            "Download Ranking CSV",
            data=ranked_df.to_csv(index=False).encode("utf-8"),
            file_name="failscope_demo_model_ranking.csv",
            mime="text/csv",
        )

    with st.expander("Preview Demo Summary Text"):
        st.text(txt_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
