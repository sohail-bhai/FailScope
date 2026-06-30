import math
import html
from collections import defaultdict

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PALETTE = ["#00D4FF", "#8B5CF6", "#FF3D9A", "#21E68A", "#FFB703", "#FB7185"]
TEXT = "#F8FBFF"
MUTED = "#9DB1C7"


def _num(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _score(value):
    value = _num(value)
    if 0 <= value <= 1:
        value *= 100
    return max(0.0, min(100.0, value))


def _rate(value):
    return _score(value)


def _safe(value):
    return html.escape(str(value))


def _risk_color(score):
    score = _score(score)
    if score >= 85:
        return "#21E68A"
    if score >= 70:
        return "#A3E635"
    if score >= 45:
        return "#FFB703"
    return "#FF4D6D"


def _risk_label(score):
    score = _score(score)
    if score >= 85:
        return "Strong"
    if score >= 70:
        return "Acceptable"
    if score >= 45:
        return "Risky"
    return "Weak"


def _to_numeric(df, columns):
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


def _case_label(df):
    if df is None or df.empty:
        return df
    df = df.copy()
    if "stress_type" in df.columns and "stress_level" in df.columns:
        df["stress_case"] = (
            df["stress_type"].astype(str).str.replace("_", " ", regex=False).str.title()
            + " L"
            + df["stress_level"].astype(str)
        )
    return df


def _normalize_summary_df(summary_df):
    return _case_label(
        _to_numeric(
            summary_df,
            [
                "stress_level",
                "baseline_objects",
                "survived_objects",
                "failed_objects",
                "survival_rate",
                "failure_rate",
                "average_confidence_drop",
                "confidence_retention",
                "robustness_score",
                "localization_quality",
            ],
        )
    )


def _normalize_benchmark_df(comparison_df):
    if comparison_df is None or comparison_df.empty:
        return pd.DataFrame()
    return _to_numeric(
        comparison_df,
        [
            "final_score",
            "baseline_quality_score",
            "baseline_coverage_rate",
            "average_baseline_confidence",
            "average_robustness_score",
            "average_survival_rate",
            "average_failure_rate",
            "baseline_detections",
            "expected_total_objects",
        ],
    )


def _component(body, height=1200):
    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <head>
          <meta charset="utf-8" />
          <style>
            * {{ box-sizing: border-box; }}
            body {{ margin: 0; background: transparent; font-family: Inter, Segoe UI, Arial, sans-serif; }}
            .dash {{
              background:
                radial-gradient(circle at 12% 8%, rgba(0,212,255,.25), transparent 25%),
                radial-gradient(circle at 78% 4%, rgba(255,61,154,.22), transparent 28%),
                radial-gradient(circle at 50% 105%, rgba(139,92,246,.22), transparent 30%),
                linear-gradient(135deg, #0A1021 0%, #111827 48%, #17122D 100%);
              border: 1px solid rgba(157,177,199,.22);
              border-radius: 30px;
              color: {TEXT};
              padding: 28px;
              box-shadow: 0 28px 90px rgba(0,0,0,.35);
              overflow: hidden;
            }}
            .title {{ font-size: 30px; font-weight: 950; letter-spacing: -.04em; margin: 0; }}
            .sub {{ color: {MUTED}; font-size: 14px; margin: 8px 0 22px; }}
            .kgrid {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 16px; margin-bottom: 20px; }}
            .card {{
              background: linear-gradient(145deg, rgba(255,255,255,.105), rgba(255,255,255,.035));
              border: 1px solid rgba(157,177,199,.20);
              border-radius: 24px;
              padding: 18px;
              box-shadow: inset 0 1px 0 rgba(255,255,255,.10), 0 16px 34px rgba(0,0,0,.18);
            }}
            .label {{ color:{MUTED}; font-size: 11px; text-transform: uppercase; letter-spacing: .09em; font-weight: 900; }}
            .value {{ font-size: 34px; line-height: 1; font-weight: 950; margin-top: 10px; }}
            .caption {{ color:{MUTED}; font-size: 12px; margin-top: 9px; }}
            .section {{ font-size: 20px; font-weight: 950; margin: 0 0 10px 0; }}
            .note {{ color:#CFE4FF; font-size: 13px; line-height:1.45; background: rgba(10,16,33,.55); border:1px solid rgba(157,177,199,.16); padding: 11px 13px; border-radius: 16px; margin-bottom: 12px; }}
            .twocol {{ display:grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 18px; }}
            .hm-row,.hm-col {{ font-size: 12px; font-weight: 900; color:#D7E8FF; }}
            .hm-col {{ text-align:center; }}
            .hm-cell {{ height: 47px; border-radius: 14px; display:flex; align-items:center; justify-content:center; color:white; font-weight:950; box-shadow: inset 0 -12px 16px rgba(0,0,0,.15), 0 8px 18px rgba(0,0,0,.13); }}
            .hm-cell span {{ text-shadow: 0 1px 4px rgba(0,0,0,.45); }}
            table {{ width:100%; border-collapse: collapse; color: {TEXT}; font-size: 13px; }}
            th, td {{ padding: 10px; border-bottom: 1px solid rgba(157,177,199,.15); text-align:left; }}
            th {{ color:{MUTED}; font-size:11px; text-transform:uppercase; letter-spacing:.08em; }}
            @media (max-width: 900px) {{ .kgrid,.twocol {{ grid-template-columns: 1fr 1fr; }} }}
          </style>
        </head>
        <body>{body}</body>
        </html>
        """,
        height=height,
        scrolling=True,
    )


def _kpi_cards(cards):
    html_cards = []
    for card in cards:
        html_cards.append(
            f"""
            <div class="card">
              <div class="label">{_safe(card.get('label',''))}</div>
              <div class="value" style="color:{card.get('color','#00D4FF')};">{_safe(card.get('value',''))}</div>
              <div class="caption">{_safe(card.get('caption',''))}</div>
            </div>
            """
        )
    return '<div class="kgrid">' + ''.join(html_cards) + '</div>'


def _donut(label, value, color=None):
    value = _score(value)
    color = color or _risk_color(value)
    r = 43
    c = 2 * math.pi * r
    d = c * value / 100
    return f"""
      <div style="text-align:center;">
        <svg width="132" height="132" viewBox="0 0 120 120">
          <circle cx="60" cy="60" r="{r}" fill="none" stroke="rgba(157,177,199,.20)" stroke-width="13"/>
          <circle cx="60" cy="60" r="{r}" fill="none" stroke="{color}" stroke-width="13" stroke-linecap="round" stroke-dasharray="{d:.2f} {c:.2f}" transform="rotate(-90 60 60)"/>
          <text x="60" y="58" text-anchor="middle" font-size="23" font-weight="950" fill="{TEXT}">{value:.0f}</text>
          <text x="60" y="77" text-anchor="middle" font-size="10" font-weight="800" fill="{MUTED}">/100</text>
        </svg>
        <div style="font-size:12px;font-weight:900;color:#E5F0FF;">{_safe(label)}</div>
      </div>
    """


def _radar(title, series, axes, note="Bigger shape means stronger reliability across more areas."):
    if not series or not axes:
        return ""
    cx, cy, radius = 200, 190, 128
    n = len(axes)
    grid = ''
    for level in [25, 50, 75, 100]:
        pts = []
        rr = radius * level / 100
        for idx in range(n):
            a = -math.pi / 2 + 2 * math.pi * idx / n
            pts.append(f"{cx + rr * math.cos(a):.2f},{cy + rr * math.sin(a):.2f}")
        grid += f'<polygon points="{" ".join(pts)}" fill="none" stroke="rgba(157,177,199,.18)" stroke-width="1"/>'
    spokes = ''
    labels = ''
    for idx, axis in enumerate(axes):
        a = -math.pi / 2 + 2 * math.pi * idx / n
        x, y = cx + radius * math.cos(a), cy + radius * math.sin(a)
        lx, ly = cx + (radius + 40) * math.cos(a), cy + (radius + 40) * math.sin(a)
        anchor = 'middle'
        if lx < cx - 20:
            anchor = 'end'
        elif lx > cx + 20:
            anchor = 'start'
        spokes += f'<line x1="{cx}" y1="{cy}" x2="{x:.2f}" y2="{y:.2f}" stroke="rgba(157,177,199,.14)"/>'
        labels += f'<text x="{lx:.2f}" y="{ly:.2f}" text-anchor="{anchor}" fill="#D7E8FF" font-size="11" font-weight="900">{_safe(axis)}</text>'
    polygons = ''
    legend = ''
    for sidx, item in enumerate(series):
        color = item.get('color', PALETTE[sidx % len(PALETTE)])
        vals = item.get('values', [])[:n]
        pts = []
        for idx, value in enumerate(vals):
            a = -math.pi / 2 + 2 * math.pi * idx / n
            rr = radius * _score(value) / 100
            pts.append(f"{cx + rr * math.cos(a):.2f},{cy + rr * math.sin(a):.2f}")
        polygons += f'<polygon points="{" ".join(pts)}" fill="{color}30" stroke="{color}" stroke-width="3"/>'
        for pt in pts:
            x, y = pt.split(',')
            polygons += f'<circle cx="{x}" cy="{y}" r="4" fill="{color}" stroke="#0A1021" stroke-width="2"/>'
        legend += f'<span style="display:inline-flex;align-items:center;margin-right:14px;color:#E5F0FF;font-size:12px;font-weight:900;"><i style="width:10px;height:10px;border-radius:50%;background:{color};display:inline-block;margin-right:6px;"></i>{_safe(item.get("name","Model"))}</span>'
    return f"""
      <div class="card">
        <div class="section">{_safe(title)}</div>
        <div class="note">{_safe(note)}</div>
        <svg width="100%" height="390" viewBox="0 0 400 380">
          <defs><radialGradient id="radarGlow" cx="50%" cy="50%" r="60%"><stop offset="0%" stop-color="rgba(0,212,255,.16)"/><stop offset="100%" stop-color="rgba(0,212,255,0)"/></radialGradient></defs>
          <circle cx="{cx}" cy="{cy}" r="{radius}" fill="url(#radarGlow)"/>
          {grid}{spokes}{polygons}<circle cx="{cx}" cy="{cy}" r="3" fill="#E5F0FF"/>{labels}
        </svg>
        <div>{legend}</div>
      </div>
    """


def _heatmap(title, df, row_key, col_key, value_key, note="Green = reliable, red = weak."):
    if df is None or df.empty or not {row_key, col_key, value_key}.issubset(df.columns):
        return ''
    work = df.copy()
    work[value_key] = pd.to_numeric(work[value_key], errors='coerce').fillna(0)
    rows = list(dict.fromkeys(work[row_key].astype(str).tolist()))
    cols = list(dict.fromkeys(work[col_key].astype(str).tolist()))
    if not rows or not cols:
        return ''
    header = '<div></div>' + ''.join([f'<div class="hm-col">{_safe(c)}</div>' for c in cols])
    cells = ''
    for row in rows:
        cells += f'<div class="hm-row">{_safe(row)}</div>'
        for col in cols:
            m = work[(work[row_key].astype(str) == row) & (work[col_key].astype(str) == col)]
            val = _score(m[value_key].mean()) if not m.empty else 0
            hue = int(val * 1.2)
            cells += f'<div class="hm-cell" style="background:hsl({hue},82%,45%);"><span>{val:.0f}</span></div>'
    grid_cols = '160px ' + ' '.join(['minmax(76px,1fr)' for _ in cols])
    return f"""
      <div class="card" style="overflow-x:auto;">
        <div class="section">{_safe(title)}</div>
        <div class="note">{_safe(note)}</div>
        <div style="display:grid;grid-template-columns:{grid_cols};gap:10px;align-items:center;min-width:720px;">{header}{cells}</div>
      </div>
    """


def _bars(title, rows, keys, colors, note=''):
    if not rows or not keys:
        return ''
    width, height = 980, 340
    left, top, plot_w, plot_h = 58, 35, 870, 230
    group_w = plot_w / max(1, len(rows))
    bar_w = min(30, group_w / (len(keys) + 1.25))
    grid = ''
    for tick in [0, 25, 50, 75, 100]:
        y = top + plot_h - plot_h * tick / 100
        grid += f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="rgba(157,177,199,.14)"/><text x="{left-12}" y="{y+4:.1f}" fill="#9DB1C7" text-anchor="end" font-size="10">{tick}</text>'
    bars = ''
    labels = ''
    for idx, row in enumerate(rows):
        bx = left + idx * group_w + group_w / 2
        for kidx, key in enumerate(keys):
            val = _score(row.get(key, 0))
            h = plot_h * val / 100
            x = bx - (len(keys) * bar_w) / 2 + kidx * bar_w
            y = top + plot_h - h
            bars += f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w-3:.1f}" height="{h:.1f}" rx="9" fill="{colors[kidx % len(colors)]}"/>'
        labels += f'<text x="{bx:.1f}" y="{top+plot_h+38}" text-anchor="middle" fill="#D7E8FF" font-size="11" font-weight="900">{_safe(row.get("label", idx))}</text>'
    legend = ''.join([f'<span style="display:inline-flex;align-items:center;margin-right:14px;color:#E5F0FF;font-size:12px;font-weight:900;"><i style="width:10px;height:10px;border-radius:3px;background:{colors[i % len(colors)]};display:inline-block;margin-right:6px;"></i>{_safe(keys[i].replace("_"," ").title())}</span>' for i in range(len(keys))])
    return f"""
      <div class="card">
        <div class="section">{_safe(title)}</div>
        <div class="note">{_safe(note)}</div>
        <svg width="100%" height="340" viewBox="0 0 {width} {height}">{grid}{bars}{labels}</svg>
        <div>{legend}</div>
      </div>
    """


def _area(title, series_dict, note=''):
    if not series_dict:
        return ''
    levels = sorted({lvl for values in series_dict.values() for lvl in values.keys()})
    if not levels:
        return ''
    width, height = 980, 340
    left, top, plot_w, plot_h = 58, 35, 870, 230
    def xy(level, value):
        idx = levels.index(level)
        x = left + plot_w * idx / max(1, len(levels) - 1)
        y = top + plot_h - plot_h * _score(value) / 100
        return x, y
    grid = ''
    for tick in [0, 25, 50, 75, 100]:
        y = top + plot_h - plot_h * tick / 100
        grid += f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="rgba(157,177,199,.14)"/><text x="{left-12}" y="{y+4:.1f}" fill="#9DB1C7" text-anchor="end" font-size="10">{tick}</text>'
    xlabel = ''
    for level in levels:
        x, _ = xy(level, 0)
        xlabel += f'<text x="{x:.1f}" y="{top+plot_h+38}" text-anchor="middle" fill="#D7E8FF" font-size="11" font-weight="900">L{_safe(level)}</text>'
    paths, legend = '', ''
    for idx, (name, values) in enumerate(series_dict.items()):
        color = PALETTE[idx % len(PALETTE)]
        coords = [xy(level, values.get(level, 0)) for level in levels]
        d = 'M ' + ' L '.join([f'{x:.1f} {y:.1f}' for x, y in coords])
        area = d + f' L {coords[-1][0]:.1f} {top+plot_h:.1f} L {coords[0][0]:.1f} {top+plot_h:.1f} Z'
        paths += f'<path d="{area}" fill="{color}24"/><path d="{d}" fill="none" stroke="{color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'
        for x, y in coords:
            paths += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="#0A1021" stroke-width="2"/>'
        legend += f'<span style="display:inline-flex;align-items:center;margin-right:14px;color:#E5F0FF;font-size:12px;font-weight:900;"><i style="width:10px;height:10px;border-radius:50%;background:{color};display:inline-block;margin-right:6px;"></i>{_safe(name)}</span>'
    return f"""
      <div class="card">
        <div class="section">{_safe(title)}</div>
        <div class="note">{_safe(note)}</div>
        <svg width="100%" height="340" viewBox="0 0 {width} {height}">{grid}{paths}{xlabel}</svg>
        <div>{legend}</div>
      </div>
    """


def render_single_model_graphs(summary_df, baseline_quality, overall, match_df=None, baseline_df=None):
    final_score = _score(overall.get('final_score'))
    baseline_score = _score(baseline_quality.get('baseline_quality_score'))
    coverage = _rate(baseline_quality.get('baseline_coverage_rate'))
    confidence = _rate(baseline_quality.get('average_baseline_confidence'))
    robustness = _score(overall.get('average_robustness_score'))
    survival = _rate(overall.get('average_survival_rate'))
    failure = _rate(overall.get('average_failure_rate'))
    summary = _normalize_summary_df(summary_df)
    cards = _kpi_cards([
        {'label':'Final reliability','value':f'{final_score:.1f}','caption':_risk_label(final_score),'color':_risk_color(final_score)},
        {'label':'Baseline quality','value':f'{baseline_score:.1f}','caption':f'Coverage {coverage:.0f}%','color':'#00D4FF'},
        {'label':'Stress robustness','value':f'{robustness:.1f}','caption':f'Survival {survival:.0f}%','color':'#8B5CF6'},
        {'label':'Failure rate','value':f'{failure:.1f}%','caption':'Lower is better','color':_risk_color(100-failure)},
    ])
    radar = _radar('Single Model Reliability Radar', [{'name':'Current model','color':'#00D4FF','values':[final_score, baseline_score, coverage, confidence, robustness, survival, 100-failure]}], ['Final','Baseline','Coverage','Confidence','Robust','Survival','Failure Ctrl'])
    heatmap, bars, trend, weak_note = '', '', '', ''
    if summary is not None and not summary.empty:
        if {'stress_type','stress_level','robustness_score'}.issubset(summary.columns):
            heat = summary.copy()
            heat['stress'] = heat['stress_type'].astype(str).str.replace('_',' ',regex=False).str.title()
            heat['level'] = 'L' + heat['stress_level'].astype(str)
            heatmap = _heatmap('Stress Robustness Heatmap', heat, 'stress', 'level', 'robustness_score', 'Green cells survive stress; red cells show exactly where the model fails.')
            trend_data = defaultdict(dict)
            for _, row in summary.iterrows():
                trend_data[str(row.get('stress_type','stress')).replace('_',' ').title()][int(_num(row.get('stress_level')))] = _score(row.get('robustness_score'))
            trend = _area('Robustness Trend by Stress Level', trend_data, 'A good model drops slowly from L1 to L3. A weak model collapses quickly.')
        if {'stress_case','robustness_score','survived_objects','failed_objects'}.issubset(summary.columns):
            weakest = summary.sort_values('robustness_score', ascending=True).head(8)
            rows = []
            for _, row in weakest.iterrows():
                rows.append({'label':row.get('stress_case','stress'), 'robustness_score':_score(row.get('robustness_score')), 'survived_objects':_num(row.get('survived_objects')), 'failed_objects':_num(row.get('failed_objects'))})
            bars = _bars('Weakest Stress Breakdown', rows, ['robustness_score','survived_objects','failed_objects'], ['#00D4FF','#21E68A','#FF4D6D'], 'Low robustness and high failed objects make the weakness obvious.')
            if not weakest.empty:
                row = weakest.iloc[0]
                weak_note = f"<div class='note'><b>Key finding:</b> Weakest condition is <b>{_safe(row.get('stress_case','N/A'))}</b> with robustness <b>{_score(row.get('robustness_score')):.1f}/100</b>.</div>"
    body = f"""
    <div class="dash">
      <h1 class="title">Premium Visual Analysis Dashboard</h1>
      <div class="sub">Judge-friendly visual statistics for one model run.</div>
      {cards}
      {weak_note}
      {radar}
      <div style="height:18px"></div>{heatmap}
      <div style="height:18px"></div>{trend}
      <div style="height:18px"></div>{bars}
    </div>
    """
    _component(body, height=1850)


def render_benchmark_graphs(comparison_df, stress_summary_df=None, recommendations_df=None):
    comparison = _normalize_benchmark_df(comparison_df)
    if comparison.empty:
        st.info('No benchmark graph data available yet.')
        return
    if 'final_score' in comparison.columns:
        comparison = comparison.sort_values('final_score', ascending=False)
    model_cards, radar_series, donuts = [], [], ''
    for idx, (_, row) in enumerate(comparison.iterrows()):
        name = str(row.get('model_profile', f'Model {idx+1}'))
        final_score = _score(row.get('final_score'))
        baseline = _score(row.get('baseline_quality_score'))
        coverage = _rate(row.get('baseline_coverage_rate'))
        confidence = _rate(row.get('average_baseline_confidence'))
        robustness = _score(row.get('average_robustness_score'))
        survival = _rate(row.get('average_survival_rate'))
        failure = _rate(row.get('average_failure_rate'))
        color = PALETTE[idx % len(PALETTE)]
        model_cards.append({'label':name,'value':f'{final_score:.1f}','caption':f'{_risk_label(final_score)} · Coverage {coverage:.0f}% · Failure {failure:.0f}%','color':_risk_color(final_score)})
        radar_series.append({'name':name,'color':color,'values':[final_score, baseline, coverage, confidence, robustness, survival, 100-failure]})
        donuts += _donut(name, final_score, _risk_color(final_score))
    cards = _kpi_cards(model_cards[:4])
    radar = _radar('Model Reliability Radar', radar_series, ['Final','Baseline','Coverage','Confidence','Robust','Survival','Failure Ctrl'], 'Overlaid shapes make Strong, Medium, and Weak model quality obvious.')
    donut_panel = f"""
    <div class="card">
      <div class="section">Final Score Donuts</div>
      <div class="note">Higher filled circles mean stronger reliability.</div>
      <div style="display:grid;grid-template-columns:repeat({max(1,min(4,len(model_cards)))},minmax(0,1fr));gap:10px;align-items:center;">{donuts}</div>
    </div>
    """
    score_bars = ''
    if {'model_profile','final_score','baseline_quality_score','average_robustness_score'}.issubset(comparison.columns):
        rows = []
        for _, row in comparison.iterrows():
            rows.append({'label':row.get('model_profile','Model'), 'final_score':_score(row.get('final_score')), 'baseline_quality_score':_score(row.get('baseline_quality_score')), 'average_robustness_score':_score(row.get('average_robustness_score'))})
        score_bars = _bars('Score Components by Model', rows, ['final_score','baseline_quality_score','average_robustness_score'], ['#00D4FF','#8B5CF6','#21E68A'], 'Shows whether the score comes from clean-video quality or stress robustness.')
    stress_heatmap, trend, weakest_table = '', '', ''
    if stress_summary_df is not None and not stress_summary_df.empty:
        stress = _normalize_summary_df(stress_summary_df)
        if {'model_profile','stress_case','robustness_score'}.issubset(stress.columns):
            stress_heatmap = _heatmap('Model vs Stress Robustness Heatmap', stress, 'stress_case', 'model_profile', 'robustness_score', 'Red cells instantly show which model fails under which stress.')
        if {'model_profile','stress_level','robustness_score'}.issubset(stress.columns):
            trend_data = defaultdict(dict)
            grouped = stress.groupby(['model_profile','stress_level'], as_index=False)['robustness_score'].mean()
            for _, row in grouped.iterrows():
                trend_data[str(row.get('model_profile'))][int(_num(row.get('stress_level')))] = _score(row.get('robustness_score'))
            trend = _area('Model Robustness Drop by Stress Level', trend_data, 'Strong models should drop slowly; weak models collapse quickly.')
        if {'model_profile','stress_type','stress_level','robustness_score'}.issubset(stress.columns):
            weakest = stress.sort_values('robustness_score', ascending=True).groupby('model_profile', as_index=False).first()
            rows_html = ''
            for _, row in weakest.iterrows():
                weakness = str(row.get('stress_type','N/A')).replace('_',' ').title() + ' L' + str(row.get('stress_level',''))
                value = _score(row.get('robustness_score'))
                rows_html += f"<tr><td>{_safe(row.get('model_profile'))}</td><td>{_safe(weakness)}</td><td><span style='color:{_risk_color(value)};font-weight:950'>{value:.1f}/100</span></td></tr>"
            weakest_table = f"""
            <div class="card">
              <div class="section">Weakest Stress Per Model</div>
              <div class="note">This table gives the improvement direction immediately.</div>
              <table><tr><th>Model</th><th>Weakest condition</th><th>Robustness</th></tr>{rows_html}</table>
            </div>
            """
    body = f"""
    <div class="dash">
      <h1 class="title">Premium Judge-Friendly Dashboard</h1>
      <div class="sub">Visual story: cards, radar, donuts, heatmap, trend lines, and improvement direction.</div>
      {cards}
      <div class="twocol">{radar}{donut_panel}</div>
      {stress_heatmap}
      <div style="height:18px"></div>{trend}
      <div style="height:18px"></div>{score_bars}
      <div style="height:18px"></div>{weakest_table}
    </div>
    """
    _component(body, height=2200)
