"""Deterministic, zero-LLM-token Dataset -> Executive Dashboard builder & exporters.

All calculations run inside EMMA's SQLGlot-validated, sandboxed DuckDB engine.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.engines.duckdb_engine import execute_sandboxed_query

NUMERIC_TYPE_TOKENS = ("INT", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC", "REAL", "HUGEINT", "BIGINT", "SMALLINT")
DATE_TYPE_TOKENS = ("DATE", "TIME", "TIMESTAMP")
METRIC_HINTS = ("total", "amount", "revenue", "sales", "price", "profit", "cost", "value", "score", "rating", "quantity", "qty", "count")
ID_HINTS = ("_id", "uuid", "guid", "hash", "token")


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _is_numeric(col_type: str) -> bool:
    upper = (col_type or "").upper()
    return any(tok in upper for tok in NUMERIC_TYPE_TOKENS)


def _is_date(col_type: str, col_name: str) -> bool:
    upper = (col_type or "").upper()
    if any(tok in upper for tok in DATE_TYPE_TOKENS):
        return True
    lname = col_name.lower()
    return any(tok in lname for tok in ("date", "timestamp", "month", "year")) and not _is_numeric(col_type)


def _is_id_like(col_name: str, distinct_count: int, row_count: int) -> bool:
    lname = col_name.lower()
    if lname == "id" or any(h in lname for h in ID_HINTS):
        return True
    if row_count >= 10 and distinct_count >= row_count * 0.95:
        return True
    return False


def _metric_score(col: dict[str, Any]) -> tuple[int, int]:
    name = str(col.get("name", "")).lower()
    hint_hit = 0
    for idx, hint in enumerate(METRIC_HINTS):
        if hint in name:
            hint_hit = len(METRIC_HINTS) - idx
            break
    return (hint_hit, int(col.get("distinct_count", 0) or 0))


def _fmt_num(val: Any) -> str:
    if val is None:
        return "—"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if abs(num) >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    if abs(num) >= 1_000:
        return f"{num:,.0f}" if num.is_integer() or abs(num) >= 10_000 else f"{num:,.1f}"
    return f"{num:.0f}" if num.is_integer() else f"{num:.2f}"


def build_dataset_dashboard(
    local_path: Path,
    *,
    dataset_id: str,
    dataset_name: str,
    file_format: str,
    profile: dict[str, Any],
    gaps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute a complete, exact, presentation-ready dashboard spec from DuckDB."""
    row_count = int(profile.get("row_count", 0) or 0)
    col_count = int(profile.get("column_count", 0) or 0)
    health_score = float(profile.get("health_score", 0.0) or 0.0)
    missing_pct = float(profile.get("missing_percent", 0.0) or 0.0)
    duplicate_pct = float(profile.get("duplicate_percent", 0.0) or 0.0)
    columns: list[dict[str, Any]] = list(profile.get("columns") or [])

    numeric_cols = [
        c for c in columns
        if _is_numeric(str(c.get("type", "")))
        and not _is_id_like(str(c.get("name", "")), int(c.get("distinct_count", 0) or 0), row_count)
    ]
    numeric_cols.sort(key=_metric_score, reverse=True)

    cat_cols = [
        c for c in columns
        if not _is_numeric(str(c.get("type", "")))
        and not _is_date(str(c.get("type", "")), str(c.get("name", "")))
        and int(c.get("distinct_count", 0) or 0) >= 2
        and not (str(c.get("name", "")).lower() == "id" or any(h in str(c.get("name", "")).lower() for h in ID_HINTS))
    ]
    # Prefer clean low/medium-cardinality columns first, then fall back to high-cardinality TOP-N columns (e.g. brand_name)
    cat_cols.sort(key=lambda c: (0 if int(c.get("distinct_count", 0) or 0) <= 25 else 1, int(c.get("distinct_count", 0) or 0)))

    date_cols = [c for c in columns if _is_date(str(c.get("type", "")), str(c.get("name", "")))]

    primary_metric = numeric_cols[0]["name"] if numeric_cols else None
    secondary_metric = numeric_cols[1]["name"] if len(numeric_cols) > 1 else None

    kpis: list[dict[str, str]] = [
        {"label": "Total Rows", "value": f"{row_count:,}", "sub": f"{col_count} columns"},
        {"label": "Data Health", "value": f"{health_score:.0f}/100", "sub": f"{missing_pct:.1f}% missing"},
    ]

    if duplicate_pct > 0:
        kpis.append({"label": "Duplicates", "value": f"{duplicate_pct:.1f}%", "sub": "of rows"})
    else:
        kpis.append({"label": "Data Quality", "value": "Clean", "sub": "0% duplicates"})

    charts: list[dict[str, Any]] = []
    takeaways: list[str] = []

    if primary_metric and row_count > 0:
        qm = _quote_ident(primary_metric)
        try:
            agg = execute_sandboxed_query(
                local_path,
                f"SELECT SUM({qm}) AS total_val, AVG({qm}) AS avg_val, MIN({qm}) AS min_val, MAX({qm}) AS max_val FROM data",
                max_rows=1,
            )
            if agg.rows:
                row = agg.rows[0]
                kpis.append({"label": f"Total {primary_metric}", "value": _fmt_num(row.get("total_val")), "sub": f"Avg {_fmt_num(row.get('avg_val'))}"})
                kpis.append({"label": f"Max {primary_metric}", "value": _fmt_num(row.get("max_val")), "sub": f"Min {_fmt_num(row.get('min_val'))}"})
        except Exception:
            pass

    if secondary_metric and row_count > 0 and len(kpis) < 6:
        qs = _quote_ident(secondary_metric)
        try:
            agg2 = execute_sandboxed_query(
                local_path,
                f"SELECT SUM({qs}) AS total_val, AVG({qs}) AS avg_val FROM data",
                max_rows=1,
            )
            if agg2.rows:
                row2 = agg2.rows[0]
                kpis.append({"label": f"Total {secondary_metric}", "value": _fmt_num(row2.get("total_val")), "sub": f"Avg {_fmt_num(row2.get('avg_val'))}"})
        except Exception:
            pass

    # Chart 1: Primary Category Bar Chart
    if cat_cols and row_count > 0:
        cat1 = str(cat_cols[0]["name"])
        qc1 = _quote_ident(cat1)
        if primary_metric:
            qm = _quote_ident(primary_metric)
            sql = (
                f"SELECT COALESCE(CAST({qc1} AS VARCHAR), 'Unknown') AS category, "
                f"ROUND(SUM({qm}), 2) AS metric_value "
                f"FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT 10"
            )
            title = f"{primary_metric} by {cat1}"
            y_label = primary_metric
        else:
            sql = (
                f"SELECT COALESCE(CAST({qc1} AS VARCHAR), 'Unknown') AS category, "
                f"COUNT(*) AS metric_value "
                f"FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT 10"
            )
            title = f"Records by {cat1}"
            y_label = "count"
        try:
            res = execute_sandboxed_query(local_path, sql, max_rows=10)
            if res.rows:
                charts.append({
                    "type": "bar",
                    "title": title,
                    "x": "category",
                    "y": "metric_value",
                    "data": res.rows,
                    "subtitle": f"Top {len(res.rows)} by {y_label}",
                })
                total_sum = sum(float(r.get("metric_value") or 0) for r in res.rows)
                top = res.rows[0]
                top_val = float(top.get("metric_value") or 0)
                if total_sum > 0:
                    share = (top_val / total_sum) * 100
                    takeaways.append(
                        f"Top {cat1} is '{top.get('category')}' with {_fmt_num(top_val)} ({share:.1f}% of top-10 {y_label})."
                    )
        except Exception:
            pass

    # Chart 2: Secondary Category Pie/Share Chart (falls back to primary category if only 1 exists)
    if cat_cols and row_count > 0:
        cat2 = str(cat_cols[1]["name"] if len(cat_cols) > 1 else cat_cols[0]["name"])
        qc2 = _quote_ident(cat2)
        if primary_metric:
            qm = _quote_ident(primary_metric)
            sql = (
                f"SELECT COALESCE(CAST({qc2} AS VARCHAR), 'Unknown') AS segment, "
                f"ROUND(SUM({qm}), 2) AS metric_value "
                f"FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT 6"
            )
            title = f"{primary_metric} share by {cat2}"
        else:
            sql = (
                f"SELECT COALESCE(CAST({qc2} AS VARCHAR), 'Unknown') AS segment, "
                f"COUNT(*) AS metric_value "
                f"FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT 6"
            )
            title = f"Distribution by {cat2}"
        try:
            res = execute_sandboxed_query(local_path, sql, max_rows=6)
            if len(res.rows) >= 2:
                charts.append({
                    "type": "pie",
                    "title": title,
                    "x": "segment",
                    "y": "metric_value",
                    "data": res.rows,
                    "subtitle": f"Top {len(res.rows)} segments",
                })
        except Exception:
            pass

    # Chart 2b: Average primary metric by top category (line comparison for trend/ranking readability)
    if cat_cols and primary_metric and row_count >= 5:
        cat_avg = str(cat_cols[0]["name"])
        qca = _quote_ident(cat_avg)
        qm = _quote_ident(primary_metric)
        try:
            res = execute_sandboxed_query(
                local_path,
                f"SELECT COALESCE(CAST({qca} AS VARCHAR), 'Unknown') AS category, "
                f"ROUND(AVG({qm}), 2) AS avg_value "
                f"FROM data GROUP BY 1 ORDER BY 2 DESC LIMIT 10",
                max_rows=10,
            )
            if len(res.rows) >= 2:
                charts.append({
                    "type": "line",
                    "title": f"Avg {primary_metric} by {cat_avg}",
                    "x": "category",
                    "y": "avg_value",
                    "data": res.rows,
                    "subtitle": f"Average comparison (top {len(res.rows)})",
                })
        except Exception:
            pass

    # Chart 3: Date trend line chart OR Numeric distribution histogram
    if date_cols and row_count > 0:
        dcol = str(date_cols[0]["name"])
        qd = _quote_ident(dcol)
        if primary_metric:
            qm = _quote_ident(primary_metric)
            sql = (
                f"SELECT CAST({qd} AS VARCHAR) AS period, ROUND(SUM({qm}), 2) AS metric_value "
                f"FROM data WHERE {qd} IS NOT NULL GROUP BY 1 ORDER BY 1 ASC LIMIT 60"
            )
            title = f"{primary_metric} trend over {dcol}"
        else:
            sql = (
                f"SELECT CAST({qd} AS VARCHAR) AS period, COUNT(*) AS metric_value "
                f"FROM data WHERE {qd} IS NOT NULL GROUP BY 1 ORDER BY 1 ASC LIMIT 60"
            )
            title = f"Volume trend over {dcol}"
        try:
            res = execute_sandboxed_query(local_path, sql, max_rows=60)
            if len(res.rows) >= 2:
                charts.append({
                    "type": "line",
                    "title": title,
                    "x": "period",
                    "y": "metric_value",
                    "data": res.rows,
                    "subtitle": f"{len(res.rows)} time periods",
                })
        except Exception:
            pass

    if primary_metric and row_count >= 5:
        qm = _quote_ident(primary_metric)
        try:
            bounds = execute_sandboxed_query(
                local_path,
                f"SELECT MIN({qm}) AS lo, MAX({qm}) AS hi FROM data WHERE {qm} IS NOT NULL",
                max_rows=1,
            )
            lo = float(bounds.rows[0]["lo"]) if bounds.rows and bounds.rows[0]["lo"] is not None else 0.0
            hi = float(bounds.rows[0]["hi"]) if bounds.rows and bounds.rows[0]["hi"] is not None else 0.0
            if hi > lo:
                step = (hi - lo) / 8.0
                sql = (
                    f"SELECT FLOOR(({qm} - {lo}) / {step}) AS bucket_idx, COUNT(*) AS frequency "
                    f"FROM data WHERE {qm} IS NOT NULL GROUP BY 1 ORDER BY 1"
                )
                res = execute_sandboxed_query(local_path, sql, max_rows=10)
                hist_rows = []
                for r in res.rows:
                    b = min(7, max(0, int(r.get("bucket_idx") or 0)))
                    label = f"{_fmt_num(lo + b * step)}–{_fmt_num(lo + (b + 1) * step)}"
                    hist_rows.append({"bucket": label, "frequency": int(r.get("frequency") or 0)})
                if len(hist_rows) >= 2:
                    charts.append({
                        "type": "histogram",
                        "title": f"{primary_metric} distribution",
                        "x": "bucket",
                        "y": "frequency",
                        "data": hist_rows,
                        "subtitle": f"Range {_fmt_num(lo)} to {_fmt_num(hi)}",
                    })
        except Exception:
            pass

    # Chart 4: Relationship scatter plot if 2+ numeric columns
    if primary_metric and secondary_metric and row_count >= 3 and len(charts) < 6:
        qx = _quote_ident(secondary_metric)
        qy = _quote_ident(primary_metric)
        sql = (
            f"SELECT {qx} AS x_val, {qy} AS y_val "
            f"FROM data WHERE {qx} IS NOT NULL AND {qy} IS NOT NULL LIMIT 150"
        )
        try:
            res = execute_sandboxed_query(local_path, sql, max_rows=150)
            if len(res.rows) >= 3:
                charts.append({
                    "type": "scatter",
                    "title": f"{primary_metric} vs {secondary_metric}",
                    "x": "x_val",
                    "y": "y_val",
                    "data": res.rows,
                    "subtitle": f"Showing {len(res.rows)} rows" + (" (sampled)" if row_count > 150 else ""),
                })
        except Exception:
            pass

    # Health & gap takeaways
    takeaways.append(
        f"Dataset contains {row_count:,} rows and {col_count} columns with a {health_score:.0f}/100 health score ({missing_pct:.1f}% missing, {duplicate_pct:.1f}% duplicate)."
    )
    for g in gaps[:3]:
        title = str(g.get("title", "")).strip()
        detail = str(g.get("detail", "")).strip()
        if title:
            takeaways.append(f"{title}: {detail}" if detail else title)

    column_summary = [
        {
            "name": c.get("name", ""),
            "type": c.get("type", ""),
            "distinct_count": int(c.get("distinct_count", 0) or 0),
            "null_percent": round(float(c.get("null_percent", 0.0) or 0.0), 1),
            "min": c.get("min"),
            "max": c.get("max"),
            "mean": round(float(c["mean"]), 2) if c.get("mean") is not None else None,
        }
        for c in columns
    ]

    return {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "file_format": file_format,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "row_count": row_count,
        "column_count": col_count,
        "health_score": health_score,
        "kpis": kpis[:6],
        "takeaways": takeaways[:5],
        "charts": charts[:6],
        "column_summary": column_summary,
    }


def render_dashboard_html(dashboard: dict[str, Any]) -> str:
    """Render a standalone, self-contained HTML dashboard ready to open in any browser or print to PDF."""
    title = html.escape(str(dashboard.get("dataset_name", "Dataset Dashboard")))
    generated = html.escape(str(dashboard.get("generated_at", "")))
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(str(k.get("label", "")))}</div>'
        f'<div class="kpi-val">{html.escape(str(k.get("value", "")))}</div>'
        f'<div class="kpi-sub">{html.escape(str(k.get("sub", "")))}</div></div>'
        for k in dashboard.get("kpis", [])
    )
    takeaway_html = "".join(
        f"<li>{html.escape(str(t))}</li>" for t in dashboard.get("takeaways", [])
    )
    col_rows = "".join(
        "<tr>"
        f"<td><strong>{html.escape(str(c['name']))}</strong></td>"
        f"<td>{html.escape(str(c['type']))}</td>"
        f"<td>{c['distinct_count']:,}</td>"
        f"<td>{c['null_percent']}%</td>"
        f"<td>{html.escape(_fmt_num(c['min']))}</td>"
        f"<td>{html.escape(_fmt_num(c['max']))}</td>"
        f"<td>{html.escape(_fmt_num(c['mean']))}</td>"
        "</tr>"
        for c in dashboard.get("column_summary", [])
    )
    charts_json = json.dumps(dashboard.get("charts", []), default=str).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title} — EMMA Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #fff; color: #0a0a0a; line-height: 1.5; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 32px 24px 56px; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 1px solid #e5e5e5; padding-bottom: 16px; gap: 12px; flex-wrap: wrap; }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: -0.02em; }}
  .meta {{ font-size: 12px; color: #666; margin-top: 4px; }}
  .btn {{ border: 1px solid #d4d4d4; background: #fff; color: #000; padding: 7px 14px; border-radius: 8px; font-size: 12px; font-weight: 500; cursor: pointer; }}
  .btn:hover {{ background: #f5f5f5; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-top: 24px; }}
  .kpi {{ border: 1px solid #e5e5e5; border-radius: 12px; padding: 16px; }}
  .kpi-label {{ font-size: 11px; color: #666; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 24px; font-weight: 600; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ font-size: 11px; color: #888; margin-top: 2px; }}
  .card {{ border: 1px solid #e5e5e5; border-radius: 12px; padding: 18px; margin-top: 20px; }}
  .card h2 {{ margin: 0 0 10px; font-size: 14px; }}
  ul {{ margin: 0; padding-left: 18px; font-size: 13px; color: #333; }}
  li + li {{ margin-top: 6px; }}
  .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; margin-top: 20px; }}
  .chart-box {{ border: 1px solid #e5e5e5; border-radius: 12px; padding: 16px; break-inside: avoid; }}
  .chart-title {{ font-size: 13px; font-weight: 600; }}
  .chart-sub {{ font-size: 11px; color: #777; margin-bottom: 8px; }}
  .chart-canvas {{ width: 100%; height: 280px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #efefef; }}
  th {{ font-size: 11px; color: #666; text-transform: uppercase; letter-spacing: 0.03em; }}
  footer {{ margin-top: 32px; text-align: center; font-size: 11px; color: #888; }}
  @media print {{ .no-print {{ display: none; }} .wrap {{ padding: 0; }} .charts {{ grid-template-columns: 1fr 1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{title}</h1>
      <div class="meta">EMMA Executive Dashboard · Generated {generated} · Exact DuckDB Calculations</div>
    </div>
    <button class="btn no-print" onclick="window.print()">Print / Save PDF</button>
  </header>
  <section class="kpis">{kpi_html}</section>
  <section class="card">
    <h2>Key Takeaways</h2>
    <ul>{takeaway_html}</ul>
  </section>
  <section class="charts" id="charts"></section>
  <section class="card">
    <h2>Column Summary</h2>
    <div style="overflow-x:auto">
      <table>
        <thead><tr><th>Column</th><th>Type</th><th>Distinct</th><th>Missing</th><th>Min</th><th>Max</th><th>Mean</th></tr></thead>
        <tbody>{col_rows}</tbody>
      </table>
    </div>
  </section>
  <footer>Generated by EMMA Analytics Workbench · Open in any browser or print to PDF/slides</footer>
</div>
<script>
const charts = {charts_json};
const container = document.getElementById('charts');
const palette = ['#2563EB', '#D4A373', '#E11D48', '#7C3AED', '#059669', '#0891B2', '#D97706', '#4F46E5'];
function pickColor(seed) {{ let h = 0; for (let i = 0; i < seed.length; i++) h = (h * 31 + seed.charCodeAt(i)) >>> 0; return palette[h % palette.length]; }}
charts.forEach((c, idx) => {{
  const box = document.createElement('div');
  box.className = 'chart-box';
  box.innerHTML = `<div class="chart-title"></div><div class="chart-sub"></div><div class="chart-canvas" id="c-${{idx}}"></div>`;
  box.querySelector('.chart-title').textContent = c.title || '';
  box.querySelector('.chart-sub').textContent = c.subtitle || '';
  container.appendChild(box);
  if (typeof echarts === 'undefined') {{
    box.querySelector('.chart-canvas').textContent = 'Chart library offline — see Column Summary or JSON export.';
    return;
  }}
  const chart = echarts.init(document.getElementById(`c-${{idx}}`));
  const rows = c.data || [];
  const cColor = pickColor(`${{c.title}}|${{idx}}|${{c.type}}`);
  let opt = {{ color: palette, tooltip: {{ trigger: c.type === 'pie' ? 'item' : 'axis' }} }};
  if (c.type === 'pie') {{
    opt.series = [{{ type: 'pie', radius: ['42%', '70%'], data: rows.map(r => ({{ name: String(r[c.x] ?? ''), value: Number(r[c.y] ?? 0) }})) }}];
  }} else if (c.type === 'scatter') {{
    opt.xAxis = {{ type: 'value', name: c.x }};
    opt.yAxis = {{ type: 'value', name: c.y }};
    opt.series = [{{ type: 'scatter', itemStyle: {{ color: cColor, opacity: 0.78 }}, data: rows.map(r => [Number(r[c.x] ?? 0), Number(r[c.y] ?? 0)]) }}];
  }} else {{
    opt.grid = {{ left: 48, right: 16, top: 18, bottom: 48 }};
    opt.xAxis = {{ type: 'category', data: rows.map(r => String(r[c.x] ?? '')), axisLabel: {{ rotate: rows.length > 5 ? 24 : 0 }} }};
    opt.yAxis = {{ type: 'value' }};
    opt.series = [{{ type: c.type === 'line' ? 'line' : 'bar', smooth: true, barMaxWidth: 42, itemStyle: {{ color: cColor, borderRadius: c.type === 'line' ? 0 : [4, 4, 0, 0] }}, lineStyle: c.type === 'line' ? {{ color: cColor, width: 2.5 }} : undefined, data: rows.map(r => Number(r[c.y] ?? 0)) }}];
  }}
  chart.setOption(opt);
  window.addEventListener('resize', () => chart.resize());
}});
</script>
</body>
</html>"""
