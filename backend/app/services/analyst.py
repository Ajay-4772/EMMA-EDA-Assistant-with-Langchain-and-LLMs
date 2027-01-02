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
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.db.models import Dataset, Workspace
from app.engines.duckdb_engine import (
    QueryResult,
    QuerySafetyError,
    execute_sandboxed_multi_query,
    execute_sandboxed_query,
)
from app.engines.sql_validator import validate_sql_ast
from app.engines.storage_router import ensure_local_copy
from app.llm.router import LLMRouterError, generate_json


class ChartSpecModel(BaseModel):
    type: Literal["bar", "line", "scatter", "pie", "histogram"]
    title: str = ""
    x: str = ""
    y: str = ""


class ContextAnswerPlan(BaseModel):
    answer: str
    assumptions: list[str] = Field(default_factory=list)
    followups: list[str] = Field(default_factory=list)


class DatasetAnalysisPlan(BaseModel):
    sql: str
    answer: str = ""
    chart_spec: ChartSpecModel | None = None
    assumptions: list[str] = Field(default_factory=list)
    followups: list[str] = Field(default_factory=list)


def _validate_plan_dict(raw: dict[str, Any], *, require_sql: bool) -> DatasetAnalysisPlan | ContextAnswerPlan:
    # Drop malformed chart_spec safely rather than failing a valid verified SQL answer
    cleaned = dict(raw)
    if require_sql and cleaned.get("chart_spec") is not None:
        try:
            ChartSpecModel.model_validate(cleaned["chart_spec"])
        except ValidationError:
            cleaned["chart_spec"] = None
    for key in ("assumptions", "followups"):
        val = cleaned.get(key)
        if not isinstance(val, list):
            cleaned[key] = []
        else:
            cleaned[key] = [str(item)[:300] for item in val if item is not None][:5]
    try:
        return (
            DatasetAnalysisPlan.model_validate(cleaned)
            if require_sql
            else ContextAnswerPlan.model_validate(cleaned)
        )
    except ValidationError as exc:
        raise LLMRouterError(f"LLM returned an invalid response schema: {exc.errors()[0]['msg']}") from exc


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
    secondary_dataset: Dataset | None = None,
) -> AnalysisOutput:
    normalized_mode = "executive" if mode == "executive" else "analyst"
    context_block = _format_workspace_context(workspace)

    # Restore datasets from owning remote provider (R2 or B2) if evicted locally
    for _ds in (dataset, secondary_dataset):
        if _ds is not None and _ds.file_path:
            try:
                _storage = json.loads(_ds.profile_json or "{}").get("storage") or {}
                ensure_local_copy(Path(_ds.file_path), _storage.get("object_key"), _storage.get("provider"))
            except Exception:
                pass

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
        raw_plan, provider, model = generate_json(prompt, SYSTEM_PROMPT)
        plan_obj = _validate_plan_dict(raw_plan, require_sql=False)
        return AnalysisOutput(
            answer=plan_obj.answer,
            table=None,
            chart=None,
            proof={
                "source": "workspace_context_only",
                "sql": None,
                "row_count": 0,
                "truncated": False,
                "exact": False,
                "warnings": ["No dataset attached — response is based on workspace context only."],
                "assumptions": plan_obj.assumptions,
                "provider": provider,
                "model": model,
                "mode": normalized_mode,
                "executed_at": datetime.now(timezone.utc).isoformat(),
            },
            followups=plan_obj.followups[:3],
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

    has_secondary = (
        secondary_dataset is not None
        and secondary_dataset.id != dataset.id
        and bool(secondary_dataset.file_path)
        and Path(secondary_dataset.file_path).exists()
    )
    secondary_block = ""
    if has_secondary and secondary_dataset is not None:
        sec_profile = json.loads(secondary_dataset.profile_json or "{}")
        sec_schema = [
            {
                "name": col.get("name"),
                "type": col.get("type"),
                "null_percent": col.get("null_percent"),
                "distinct_count": col.get("distinct_count"),
                "samples": col.get("samples", []),
            }
            for col in sec_profile.get("columns", [])
        ]
        secondary_block = f"""

Secondary Dataset for Comparison / Joins: "{secondary_dataset.name}" ({sec_profile.get('row_count', 0):,} rows, health score {sec_profile.get('health_score', 100)}/100)
SQL table name: data_2 (DuckDB SQL dialect)
Columns:
{json.dumps(sec_schema, indent=2)}
"""
    tables_instruction = (
        "Write ONE read-only DuckDB SELECT or WITH query using tables `data` and `data_2` (you may JOIN, UNION ALL, or compare aggregates across both tables)."
        if has_secondary
        else "Write ONE read-only DuckDB SELECT or WITH query against table `data` to compute real numbers for the question."
    )
    allowed_tables = {"data", "data_2"} if has_secondary else {"data"}

    plan_prompt = f"""
{context_block}

Dataset: "{dataset.name}" ({profile.get('row_count', 0):,} rows, health score {profile.get('health_score', 100)}/100)
SQL table name: data (DuckDB SQL dialect)
Columns:
{json.dumps(schema_summary, indent=2)}{secondary_block}

Known data gaps:
{json.dumps(gaps[:5], indent=2)}

Mode: {normalized_mode}
User question: {question}

Instructions:
- {tables_instruction}
- Always double-quote column names that contain spaces or special characters.
- Do NOT use comments, semicolons, DML, DDL, or file-reading functions.
- ONLY include `chart_spec` when the user EXPLICITLY asks for a chart, graph, plot, bar chart, line chart, pie chart, or visualization. For simple "list", "show", "top", "count", or "how many" questions, ALWAYS set `chart_spec` to `null`.
- Keep `answer` short, direct, and easy to read (1-2 crisp sentences max — do NOT repeat the full table or add filler).
- In `analyst` mode: be concise and accurate.
- In `executive` mode: lead with the one-line takeaway and action.
- Return ONLY valid JSON:
{{
  "sql": "SELECT ...",
  "answer": "Short 1-2 sentence direct answer.",
  "chart_spec": null OR {{"type": "bar|line|scatter|pie|histogram", "title": "Chart Title", "x": "col_from_sql_result", "y": "numeric_col_from_sql_result"}},
  "assumptions": ["short assumption"],
  "followups": []
}}
"""
    raw_plan, provider, model = generate_json(plan_prompt, SYSTEM_PROMPT)
    plan_obj = _validate_plan_dict(raw_plan, require_sql=True)
    assert isinstance(plan_obj, DatasetAnalysisPlan)
    sql = plan_obj.sql.strip()
    if not sql:
        raise LLMRouterError("LLM did not generate a SQL query for the dataset.")

    file_path = Path(dataset.file_path)
    file_map = {"data": file_path, "data_2": Path(secondary_dataset.file_path)} if (has_secondary and secondary_dataset) else {"data": file_path}

    def _run_sql(q: str) -> QueryResult:
        if has_secondary:
            return execute_sandboxed_multi_query(file_map, q)
        return execute_sandboxed_query(file_path, q)

    warnings: list[str] = []
    if profile.get("duplicate_percent", 0) >= 1.0:
        warnings.append(f"Dataset has {profile['duplicate_percent']}% duplicate rows.")
    high_null_cols = [c["name"] for c in schema_summary if (c.get("null_percent") or 0) >= 10]
    if high_null_cols:
        warnings.append(f"High missingness (>=10%) in: {', '.join(high_null_cols[:4])}.")

    # Execute sandboxed DuckDB query with 1 self-repair pass (re-validated via SQLGlot AST!)
    started = time.perf_counter()
    try:
        qres = _run_sql(sql)
    except (QuerySafetyError, Exception) as first_err:
        repair_prompt = f"""
{plan_prompt}

The previous DuckDB SQL failed with error:
{first_err}

Previous SQL:
{sql}

Fix the SQL so it is a valid read-only DuckDB SELECT/WITH query against {', '.join(sorted(allowed_tables))}.
Return the same JSON format.
"""
        raw_plan, provider, model = generate_json(repair_prompt, SYSTEM_PROMPT)
        plan_obj = _validate_plan_dict(raw_plan, require_sql=True)
        assert isinstance(plan_obj, DatasetAnalysisPlan)
        sql = plan_obj.sql.strip()
        qres = _run_sql(sql)
        warnings.append("Query was auto-repaired after an initial SQL error.")

    execution_ms = round((time.perf_counter() - started) * 1000, 2)
    if qres.truncated:
        warnings.append(f"Result truncated to top {qres.row_count} rows.")

    # Extract lineage columns from the actual executed SQL
    lineage_cols: list[str] = []
    try:
        lineage_cols = validate_sql_ast(qres.sql, dialect="duckdb", allowed_tables=allowed_tables, block_qualified_tables=True).columns
    except Exception:
        lineage_cols = []

    raw_chart = plan_obj.chart_spec.model_dump() if (plan_obj.chart_spec and _user_requested_chart(question)) else None
    chart = _build_chart_spec(qres, raw_chart)
    answer = _compose_answer(plan_obj.answer, qres, normalized_mode)

    source_label = (
        f"duckdb:{dataset.name} vs {secondary_dataset.name}"
        if (has_secondary and secondary_dataset)
        else f"duckdb:{dataset.name}"
    )

    return AnalysisOutput(
        answer=answer,
        table=qres.rows,
        chart=chart,
        proof={
            "source": source_label,
            "dataset_id": dataset.id,
            "dataset_sha256": dataset.sha256 or None,
            "sql": qres.sql,
            "row_count": qres.row_count,
            "total_dataset_rows": profile.get("row_count", 0),
            "truncated": qres.truncated,
            "exact": not qres.truncated,
            "execution_ms": execution_ms,
            "executed_at": datetime.now(timezone.utc).isoformat(),
            "referenced_columns": lineage_cols,
            "warnings": warnings,
            "assumptions": plan_obj.assumptions,
            "provider": provider,
            "model": model,
            "mode": normalized_mode,
        },
        followups=plan_obj.followups[:3],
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


def _user_requested_chart(question: str) -> bool:
    q = (question or "").lower()
    keywords = ("chart", "graph", "plot", "visual", "visualize", "visualise", "diagram", "bar", "line", "pie", "histogram", "scatter")
    return any(kw in q for kw in keywords)


def _compose_answer(llm_answer: str, qres: QueryResult, mode: str) -> str:
    if not qres.rows:
        return f"{llm_answer}\n\nNo matching rows found."
    if len(qres.rows) == 1 and len(qres.columns) == 1:
        col = qres.columns[0]
        val = qres.rows[0][col]
        prefix = "Takeaway" if mode == "executive" else "Result"
        return f"{prefix}: **{col} = {val}**.\n\n{llm_answer}".strip()
    return (llm_answer or "").strip()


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
