"""Context-Aware AI Analyst Service.

Combines:
- Company & Domain Context ('Semantic Brain': KPIs, glossary, goals)
- Dataset schema & Gap Scanner warnings
- Free LLM router (Gemini -> Groq -> Ollama) generating strict JSON plans
- Read-only sandboxed DuckDB SQL execution with 1 automatic repair pass
- Verifiable Proof Cards (SQL, rows returned, warnings, provider/model)
- Analyst vs Executive response framing
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.db.models import Dataset, Workspace
from app.engines.duckdb_engine import QueryResult, QuerySafetyError, execute_sandboxed_query
from app.llm.router import LLMRouterError, generate_json


@dataclass
class AnalysisOutput:
    answer: str
    table: list[dict[str, Any]] | None
    chart: dict[str, Any] | None
    proof: dict[str, Any]
    followups: list[str]


SYSTEM_PROMPT = """You are EMMA, a senior AI Data Analyst and Business Analytics partner.
Always return a single strict JSON object matching the requested schema. No markdown outside JSON."""


def run_analysis(
    *,
    question: str,
    mode: str,  # "analyst" | "executive"
    workspace: Workspace,
    dataset: Dataset | None,
) -> AnalysisOutput:
    normalized_mode = "executive" if mode == "executive" else "analyst"
    context_block = _format_workspace_context(workspace)

    # Pure business discussion when no dataset is attached
    if dataset is None or not dataset.file_path or not Path(dataset.file_path).exists():
        prompt = f"""
{context_block}

Mode: {normalized_mode}
User question: {question}

No dataset is attached right now. Answer as a strategic analytics partner grounded in the company context above.
Return JSON:
{{
  "answer": "Clear, structured business & analytics guidance tailored to the company context.",
  "assumptions": ["assumption 1"],
  "followups": ["high-value next question 1", "high-value next question 2"]
}}
"""
        plan, provider, model = generate_json(prompt, SYSTEM_PROMPT)
        return AnalysisOutput(
            answer=str(plan.get("answer", "")),
            table=None,
            chart=None,
            proof={
                "source": "workspace_context_only",
                "sql": None,
                "row_count": 0,
                "truncated": False,
                "warnings": ["No dataset attached — response is based on workspace context only."],
                "assumptions": plan.get("assumptions", []),
                "provider": provider,
                "model": model,
                "mode": normalized_mode,
            },
            followups=[str(f) for f in plan.get("followups", [])[:3]],
        )

    profile = json.loads(dataset.profile_json or "{}")
    gaps = json.loads(dataset.gaps_json or "[]")
    schema_summary = [
        {
            "name": col.get("name"),
            "type": col.get("type"),
            "null_percent": col.get("null_percent"),
            "distinct_count": col.get("distinct_count"),
            "samples": col.get("samples", []),
        }
        for col in profile.get("columns", [])
    ]

    plan_prompt = f"""
{context_block}

Dataset: "{dataset.name}" ({profile.get('row_count', 0):,} rows, health score {profile.get('health_score', 100)}/100)
SQL table name: data (DuckDB SQL dialect)
Columns:
{json.dumps(schema_summary, indent=2)}

Known data gaps:
{json.dumps(gaps[:5], indent=2)}

Mode: {normalized_mode}
User question: {question}

Instructions:
- Write ONE read-only DuckDB SELECT or WITH query against table `data` to compute real numbers for the question.
- Always double-quote column names that contain spaces or special characters.
- Do NOT use comments, semicolons, DML, DDL, or file-reading functions.
- If the user asks for a chart (or a chart clearly aids comparison/trend), specify `chart_spec` with type in ["bar", "line", "scatter", "pie", "histogram"].
- In `analyst` mode: emphasize statistical precision, edge cases, and caveats.
- In `executive` mode: lead with the business takeaway ("so what?"), impact, risks, and action.
- Return ONLY valid JSON:
{{
  "sql": "SELECT ...",
  "answer": "Concise explanation of what we are measuring (exact numbers will be verified from SQL).",
  "chart_spec": null OR {{"type": "bar|line|scatter|pie|histogram", "title": "Chart Title", "x": "col_from_sql_result", "y": "numeric_col_from_sql_result"}},
  "assumptions": ["assumption 1"],
  "followups": ["next question 1", "next question 2", "next question 3"]
}}
"""
    plan, provider, model = generate_json(plan_prompt, SYSTEM_PROMPT)
    sql = str(plan.get("sql") or "").strip()
    if not sql:
        raise LLMRouterError("LLM did not generate a SQL query for the dataset.")

    file_path = Path(dataset.file_path)
    warnings: list[str] = []
    if profile.get("duplicate_percent", 0) >= 1.0:
        warnings.append(f"Dataset has {profile['duplicate_percent']}% duplicate rows.")
    high_null_cols = [c["name"] for c in schema_summary if (c.get("null_percent") or 0) >= 10]
    if high_null_cols:
        warnings.append(f"High missingness (>=10%) in: {', '.join(high_null_cols[:4])}.")

    # Execute sandboxed DuckDB query with 1 self-repair pass on error
    try:
        qres = execute_sandboxed_query(file_path, sql)
    except (QuerySafetyError, Exception) as first_err:
        repair_prompt = f"""
{plan_prompt}

The previous DuckDB SQL failed with error:
{first_err}

Previous SQL:
{sql}

Fix the SQL so it is a valid read-only DuckDB SELECT/WITH query against `data`.
Return the same JSON format.
"""
        plan, provider, model = generate_json(repair_prompt, SYSTEM_PROMPT)
        sql = str(plan.get("sql") or "").strip()
        qres = execute_sandboxed_query(file_path, sql)
        warnings.append("Query was auto-repaired after an initial SQL error.")

    if qres.truncated:
        warnings.append(f"Result truncated to top {qres.row_count} rows.")

    chart = _build_chart_spec(qres, plan.get("chart_spec"))
    answer = _compose_answer(plan.get("answer", ""), qres, normalized_mode)

    return AnalysisOutput(
        answer=answer,
        table=qres.rows,
        chart=chart,
        proof={
            "source": f"duckdb:{dataset.name}",
            "sql": qres.sql,
            "row_count": qres.row_count,
            "total_dataset_rows": profile.get("row_count", 0),
            "truncated": qres.truncated,
            "warnings": warnings,
            "assumptions": [str(a) for a in plan.get("assumptions", [])],
            "provider": provider,
            "model": model,
            "mode": normalized_mode,
        },
        followups=[str(f) for f in plan.get("followups", [])[:3]],
    )


def _format_workspace_context(workspace: Workspace) -> str:
    kpis = json.loads(workspace.kpis_json or "[]")
    glossary = json.loads(workspace.glossary_json or "{}")
    return (
        f"Company / Workspace Context:\n"
        f"- Name: {workspace.name}\n"
        f"- Industry: {workspace.industry or 'Not specified'}\n"
        f"- Fiscal year starts: {workspace.fiscal_year_start}\n"
        f"- Overview: {workspace.company_summary or 'Not specified'}\n"
        f"- Business goals: {workspace.goals or 'Not specified'}\n"
        f"- KPI definitions: {json.dumps(kpis)}\n"
        f"- Glossary: {json.dumps(glossary)}"
    )


def _compose_answer(llm_answer: str, qres: QueryResult, mode: str) -> str:
    if not qres.rows:
        return f"{llm_answer}\n\nNote: The verified query returned 0 matching rows."
    if len(qres.rows) == 1 and len(qres.columns) == 1:
        col = qres.columns[0]
        val = qres.rows[0][col]
        prefix = "Executive takeaway" if mode == "executive" else "Computed result"
        return f"{prefix}: **{col} = {val}**.\n\n{llm_answer}".strip()
    summary = f"Verified across {qres.row_count:,} result row(s)"
    if qres.truncated:
        summary += " (display capped)"
    return f"{llm_answer}\n\n_{summary}._".strip()


def _build_chart_spec(qres: QueryResult, raw_spec: Any) -> dict[str, Any] | None:
    if not isinstance(raw_spec, dict) or not qres.rows:
        return None
    chart_type = str(raw_spec.get("type", "")).lower()
    if chart_type not in {"bar", "line", "scatter", "pie", "histogram"}:
        return None

    x_col = raw_spec.get("x")
    y_col = raw_spec.get("y")
    if x_col not in qres.columns:
        x_col = qres.columns[0]
    if y_col not in qres.columns:
        numeric_cols = [
            c for c in qres.columns
            if c != x_col and any(isinstance(r.get(c), (int, float)) for r in qres.rows)
        ]
        y_col = numeric_cols[0] if numeric_cols else (qres.columns[1] if len(qres.columns) > 1 else qres.columns[0])

    return {
        "type": chart_type,
        "title": str(raw_spec.get("title") or f"{y_col} by {x_col}"),
        "x": x_col,
        "y": y_col,
        "data": qres.rows,
    }
