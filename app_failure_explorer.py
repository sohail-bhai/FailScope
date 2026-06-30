
from pathlib import Path

import pandas as pd
import streamlit as st

from src.evidence_pack import (
    load_single_failures,
    load_benchmark_failures,
    load_all_failures,
    get_failure_summary,
    create_evidence_pack,
)


def add_card_style():
    st.markdown(
        """
        <style>
        .evidence-card {
            background: linear-gradient(135deg, rgba(15,23,42,0.04), rgba(59,130,246,0.07));
            border: 1px solid rgba(148,163,184,0.35);
            border-radius: 18px;
            padding: 18px;
            margin-bottom: 14px;
        }
        .evidence-title {
            font-size: 20px;
            font-weight: 800;
            margin-bottom: 8px;
        }
        .evidence-sub {
            color: #64748b;
            font-size: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_cards(summary):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Failures", summary["total_failures"])
    c2.metric("Evidence Images", summary["images_available"])
    c3.metric("Worst Model", summary["worst_model"])
    c4.metric("Worst Stress", summary["worst_stress"])
    c5.metric("Worst Level", summary["worst_severity"])


def filter_failures(df):
    if df.empty:
        return df

    st.sidebar.header("Evidence Filters")

    filtered = df.copy()

    if "source_mode" in filtered.columns:
        modes = sorted(filtered["source_mode"].dropna().unique().tolist())
        chosen = st.sidebar.multiselect("Source", modes, default=modes)
        if chosen:
            filtered = filtered[filtered["source_mode"].isin(chosen)]

    if "model_profile" in filtered.columns:
        models = sorted(filtered["model_profile"].dropna().unique().tolist())
        chosen = st.sidebar.multiselect("Model", models, default=models)
        if chosen:
            filtered = filtered[filtered["model_profile"].isin(chosen)]

    if "stress_label" in filtered.columns:
        stresses = sorted(filtered["stress_label"].dropna().unique().tolist())
        chosen = st.sidebar.multiselect("Stress type", stresses, default=stresses)
        if chosen:
            filtered = filtered[filtered["stress_label"].isin(chosen)]

    if "severity" in filtered.columns:
        levels = sorted(filtered["severity"].dropna().unique().tolist())
        chosen = st.sidebar.multiselect("Severity", levels, default=levels)
        if chosen:
            filtered = filtered[filtered["severity"].isin(chosen)]

    only_images = st.sidebar.checkbox("Show only rows with evidence image", value=False)
    if only_images and "has_image" in filtered.columns:
        filtered = filtered[filtered["has_image"] == True]

    max_rows = st.sidebar.slider("Rows to show/export", 5, 200, 50, 5)

    return filtered.head(max_rows).reset_index(drop=True)


def render_graphs(df):
    if df.empty:
        return

    st.subheader("Failure Statistics")

    col1, col2 = st.columns(2)

    with col1:
        if "stress_label" in df.columns:
            stress_counts = df["stress_label"].value_counts().reset_index()
            stress_counts.columns = ["stress", "failures"]
            st.write("Failures by Stress Type")
            st.bar_chart(stress_counts.set_index("stress")["failures"])

    with col2:
        if "model_profile" in df.columns:
            model_counts = df["model_profile"].value_counts().reset_index()
            model_counts.columns = ["model", "failures"]
            st.write("Failures by Model")
            st.bar_chart(model_counts.set_index("model")["failures"])

    if {"stress_label", "severity"}.issubset(df.columns):
        st.write("Failure Heatmap Data")
        heat = pd.crosstab(df["stress_label"], df["severity"])
        st.dataframe(heat, use_container_width=True)

    if {"baseline_confidence", "stressed_confidence"}.issubset(df.columns):
        st.write("Average Confidence Before vs After Stress")
        conf = (
            df.groupby("model_profile", as_index=False)[["baseline_confidence", "stressed_confidence"]]
            .mean()
            if "model_profile" in df.columns
            else pd.DataFrame(
                {
                    "model_profile": ["Selected failures"],
                    "baseline_confidence": [df["baseline_confidence"].mean()],
                    "stressed_confidence": [df["stressed_confidence"].mean()],
                }
            )
        )
        st.bar_chart(conf.set_index("model_profile"))


def row_label(row):
    return (
        f"{row.get('model_profile', 'Model')} | "
        f"{row.get('stress_label', 'Stress')} {row.get('severity', '')} | "
        f"Frame {row.get('frame_number', '')} | "
        f"{row.get('failure_reason', 'Failure')}"
    )


def render_visual_evidence(df):
    st.subheader("Side-by-Side Failure Viewer")

    if df.empty:
        st.info("No failure rows available.")
        return

    image_df = df[df["has_image"] == True].copy() if "has_image" in df.columns else pd.DataFrame()

    if image_df.empty:
        st.warning("No side-by-side images found yet. Run a single model test or rerun Model Benchmark after applying this patch.")
        st.dataframe(df, use_container_width=True)
        return

    labels = [row_label(row) for _, row in image_df.iterrows()]
    selected_label = st.selectbox("Choose a failure case", labels)

    selected_index = labels.index(selected_label)
    row = image_df.iloc[selected_index]

    st.markdown(
        f"""
        <div class="evidence-card">
            <div class="evidence-title">{row.get('model_profile', 'Model')} failed under {row.get('stress_label', 'Stress')} {row.get('severity', '')}</div>
            <div class="evidence-sub">
                Frame {row.get('frame_number', '')} | Reason: {row.get('failure_reason', '')}<br/>
                Baseline confidence: {float(row.get('baseline_confidence', 0) or 0):.3f}
                → Stressed confidence: {float(row.get('stressed_confidence', 0) or 0):.3f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    image_path = Path(str(row.get("evidence_image", "")))
    if image_path.exists():
        st.image(str(image_path), caption="Left: clean/baseline detection ✅ | Right: stressed failure ❌", use_container_width=True)

    with st.expander("Failure row details"):
        st.dataframe(pd.DataFrame([row]), use_container_width=True)

    st.subheader("Top Evidence Gallery")
    cols = st.columns(3)
    for index, (_, evidence_row) in enumerate(image_df.head(12).iterrows()):
        path = Path(str(evidence_row.get("evidence_image", "")))
        if not path.exists():
            continue
        with cols[index % 3]:
            st.image(str(path), caption=f"{evidence_row.get('stress_label', '')} {evidence_row.get('severity', '')} | Frame {evidence_row.get('frame_number', '')}", use_container_width=True)


def render_export(df):
    st.subheader("Export Evidence Pack")

    if df.empty:
        st.info("No failures selected for export.")
        return

    st.write(
        "This creates a ZIP containing failure_summary.csv, evidence_report.html, and side-by-side failure images."
    )

    if st.button("Generate Evidence Pack", type="primary"):
        pack = create_evidence_pack(df)
        st.success(f"Evidence pack created: {pack['zip_path']}")

        st.download_button(
            "Download Evidence Pack ZIP",
            data=pack["zip_path"].read_bytes(),
            file_name="failscope_evidence_pack.zip",
            mime="application/zip",
        )

        st.download_button(
            "Download Evidence Report HTML",
            data=pack["html_report"].read_bytes(),
            file_name="evidence_report.html",
            mime="text/html",
        )


def main():
    st.set_page_config(
        page_title="FailScope Evidence Explorer",
        page_icon="🧾",
        layout="wide",
    )
    add_card_style()

    st.title("FailScope CV — Failure Evidence Explorer")
    st.subheader("Show clean frame vs stressed failure and export proof for judges")

    source = st.sidebar.radio(
        "Load evidence from",
        ["All available outputs", "Single model run only", "Model benchmark only"],
        index=0,
    )

    if source == "Single model run only":
        failures = load_single_failures()
    elif source == "Model benchmark only":
        failures = load_benchmark_failures()
    else:
        failures = load_all_failures()

    if failures.empty:
        st.error("No failure evidence found yet.")
        st.markdown(
            """
            Run one of these first:

            ```text
            python -m streamlit run app.py
            python -m streamlit run app_model_benchmark.py
            ```

            Then return to this Failure Evidence Explorer.
            """
        )
        return

    filtered = filter_failures(failures)
    summary = get_failure_summary(filtered)

    metric_cards(summary)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Evidence Viewer", "Failure Statistics", "Export Evidence Pack", "Raw Failure Data"]
    )

    with tab1:
        render_visual_evidence(filtered)

    with tab2:
        render_graphs(filtered)

    with tab3:
        render_export(filtered)

    with tab4:
        st.dataframe(filtered, use_container_width=True)
        st.download_button(
            "Download Filtered Failure CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="filtered_failure_evidence.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
