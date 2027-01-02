"""Out-of-core DuckDB analytics engine ($0, Apache 2.0).

Replaces in-memory Pandas with vectorized columnar SQL execution,
strict read-only sandboxing, automated dataset profiling, and Gap Scanning.
"""

import logging
import math
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator

import duckdb

from app.config import settings
from app.engines.sql_validator import SQLValidationError, validate_sql_ast

logger = logging.getLogger("emma.duckdb")


class QuerySafetyError(ValueError):
    """Raised when generated or user SQL violates read-only sandbox rules."""


class QueryTimeoutError(TimeoutError):
    """Raised when a DuckDB query exceeds configured execution timeout."""


class EngineBusyError(RuntimeError):
    """Raised when max concurrent DuckDB analytical executions are saturated."""


# Concurrency guard shared across analytical queries in this worker process.
_concurrency_lock = threading.Lock()
_concurrency_sem = threading.BoundedSemaphore(settings.duckdb_max_concurrency)
_concurrency_limit = settings.duckdb_max_concurrency


def _get_semaphore() -> threading.BoundedSemaphore:
    """Recreate semaphore only if configuration changed dynamically (e.g., in tests)."""
    global _concurrency_sem, _concurrency_limit
    if _concurrency_limit != settings.duckdb_max_concurrency:
        with _concurrency_lock:
            if _concurrency_limit != settings.duckdb_max_concurrency:
                _concurrency_limit = settings.duckdb_max_concurrency
                _concurrency_sem = threading.BoundedSemaphore(_concurrency_limit)
    return _concurrency_sem


@contextmanager
def _managed_duckdb_connection(
    timeout_seconds: int | None = None,
    acquire_timeout: float = 2.0,
) -> Generator[tuple[duckdb.DuckDBPyConnection, threading.Event], None, None]:
    """Acquire a concurrency slot, configure resource limits & temp dir, and enforce timeout cancellation."""
    sem = _get_semaphore()
    if not sem.acquire(timeout=acquire_timeout):
        logger.warning("duckdb_engine_busy max_concurrency=%s", settings.duckdb_max_concurrency)
        raise EngineBusyError("Analytics engine is busy processing other queries. Please retry shortly.")

    timeout = max(1, int(timeout_seconds or settings.query_timeout_seconds))
    timed_out = threading.Event()
    temp_dir = tempfile.TemporaryDirectory(prefix="emma_duck_", dir=str(settings.duckdb_temp_dir))
    # Use a scoped temp DuckDB database file so DuckDB can materialize & spill out-of-core
    # while allowing `SET enable_external_access = false` to completely lock down file I/O.
    work_db = Path(temp_dir.name) / "work.duckdb"
    conn = duckdb.connect(database=str(work_db))
    timer: threading.Timer | None = None

    def _cancel() -> None:
        timed_out.set()
        try:
            conn.interrupt()
        except Exception:
            pass

    try:
        conn.execute(f"SET threads = {int(settings.duckdb_threads)}")
        mem = settings.duckdb_memory_limit.replace("'", "")
        conn.execute(f"SET memory_limit = '{mem}'")
        tmp_sql = temp_dir.name.replace("'", "''")
        conn.execute(f"SET temp_directory = '{tmp_sql}'")

        timer = threading.Timer(timeout, _cancel)
        timer.daemon = True
        timer.start()
        yield conn, timed_out
    finally:
        if timer is not None:
            timer.cancel()
        try:
            conn.close()
        finally:
            try:
                temp_dir.cleanup()
            except Exception as cleanup_err:
                logger.debug("duckdb_temp_cleanup_warning error=%s", type(cleanup_err).__name__)
            sem.release()


# Block mutating, DDL, file-I/O, extension-loading, or system SQL keywords.
FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|MERGE|"
    r"COPY|EXPORT|IMPORT|ATTACH|DETACH|INSTALL|LOAD|PRAGMA|SET|"
    r"CALL|CHECKPOINT|VACUUM|READ_CSV|READ_CSV_AUTO|READ_PARQUET|"
    r"READ_JSON|READ_JSON_AUTO|READ_TEXT|READ_BLOB|GLOB|EXCEL|HTTPFS|"
    r"WRITE_CSV|WRITE_PARQUET|SYSTEM|EXEC"
    r")\b",
    flags=re.IGNORECASE,
)

SUPPORTED_FORMATS = {".csv", ".tsv", ".parquet", ".json", ".ndjson", ".jsonl", ".xlsx", ".xls"}


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    sql: str


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, 6)
    if isinstance(value, (int, bool, str)):
        return value
    return str(value)


def _load_file_into_connection(conn: duckdb.DuckDBPyConnection, file_path: Path, table_name: str = "data") -> None:
    """Load CSV/TSV/Parquet/JSON/Excel into the isolated temp DuckDB file (out-of-core, disk-backed)."""
    if not file_path.exists():
        raise ValueError("Dataset file is missing or was deleted.")

    suffix = file_path.suffix.lower()
    posix_path = str(file_path.resolve()).replace("'", "''")
    tbl = _quote_ident(table_name)

    if suffix in {".csv", ".tsv"}:
        conn.execute(f"CREATE TABLE {tbl} AS SELECT * FROM read_csv_auto('{posix_path}', ignore_errors=true)")
    elif suffix == ".parquet":
        conn.execute(f"CREATE TABLE {tbl} AS SELECT * FROM read_parquet('{posix_path}')")
    elif suffix in {".json", ".ndjson", ".jsonl"}:
        conn.execute(f"CREATE TABLE {tbl} AS SELECT * FROM read_json_auto('{posix_path}', ignore_errors=true)")
    elif suffix in {".xlsx", ".xls"}:
        # Read Excel via openpyxl with zero pandas overhead, then insert rows.
        from openpyxl import load_workbook

        wb = load_workbook(filename=str(file_path), read_only=True, data_only=True)
        try:
            ws = wb.active
            rows_iter = ws.iter_rows(values_only=True)
            header = next(rows_iter, None)
            if not header:
                raise ValueError("Excel sheet is empty.")
            cols = [str(c).strip() if c is not None else f"col_{i + 1}" for i, c in enumerate(header)]
            # Deduplicate column names
            seen: dict[str, int] = {}
            unique_cols: list[str] = []
            for col in cols:
                if col in seen:
                    seen[col] += 1
                    unique_cols.append(f"{col}_{seen[col]}")
                else:
                    seen[col] = 1
                    unique_cols.append(col)

            col_defs = ", ".join(f"{_quote_ident(c)} VARCHAR" for c in unique_cols)
            conn.execute(f"CREATE TABLE {tbl} ({col_defs})")
            placeholders = ", ".join("?" for _ in unique_cols)
            batch: list[list[Any]] = []
            for r in rows_iter:
                padded = list(r[: len(unique_cols)]) + [None] * max(0, len(unique_cols) - len(r))
                batch.append([None if v is None else str(v) for v in padded])
                if len(batch) >= 1000:
                    conn.executemany(f"INSERT INTO {tbl} VALUES ({placeholders})", batch)
                    batch.clear()
            if batch:
                conn.executemany(f"INSERT INTO {tbl} VALUES ({placeholders})", batch)
        finally:
            wb.close()
    else:
        raise ValueError(f"Unsupported file format: {suffix}")


def validate_readonly_sql(
    sql: str,
    *,
    allowed_tables: set[str] | None = None,
    dialect: str = "duckdb",
    block_qualified_tables: bool = False,
) -> str:
    """Validate SQL via SQLGlot AST parser (allowlist SELECT/WITH, block DML/DDL/IO/catalogs)."""
    cleaned = sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise QuerySafetyError("SQL query is empty.")
    try:
        validated = validate_sql_ast(
            cleaned,
            dialect=dialect,
            allowed_tables=allowed_tables,
            block_qualified_tables=block_qualified_tables,
        )
    except SQLValidationError as exc:
        raise QuerySafetyError(str(exc)) from exc
    return validated.sql


def execute_sandboxed_query(
    file_path: Path,
    sql: str,
    max_rows: int | None = None,
    timeout_seconds: int | None = None,
) -> QueryResult:
    """Execute a validated read-only SQL query against the dataset in an isolated DuckDB instance."""
    safe_sql = validate_readonly_sql(
        sql,
        allowed_tables={"data"},
        dialect="duckdb",
        block_qualified_tables=True,
    )
    limit = max(1, int(max_rows or settings.max_result_rows))
    started = time.perf_counter()

    with _managed_duckdb_connection(timeout_seconds=timeout_seconds) as (conn, timed_out):
        try:
            _load_file_into_connection(conn, file_path, "data")
            # Lock down external file/network access immediately after attaching the dataset
            conn.execute("SET enable_external_access = false")

            wrapped_sql = f"SELECT * FROM ({safe_sql}) AS _emma_subq LIMIT {limit + 1}"
            cursor = conn.execute(wrapped_sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            raw_rows = cursor.fetchall()
        except Exception as exc:
            if timed_out.is_set() or isinstance(exc, duckdb.InterruptException):
                logger.warning("duckdb_query_timeout format=%s", file_path.suffix.lower())
                raise QueryTimeoutError(
                    f"Query exceeded the {timeout_seconds or settings.query_timeout_seconds}s time limit."
                ) from exc
            raise

        truncated = len(raw_rows) > limit
        sliced = raw_rows[:limit]
        rows = [
            {col: _json_safe(val) for col, val in zip(columns, row)}
            for row in sliced
        ]
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "duckdb_query_ok format=%s rows=%s truncated=%s duration_ms=%s",
            file_path.suffix.lower(),
            len(rows),
            truncated,
            elapsed_ms,
        )
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            sql=safe_sql,
        )


def execute_sandboxed_multi_query(
    file_map: dict[str, Path],
    sql: str,
    max_rows: int | None = None,
    timeout_seconds: int | None = None,
) -> QueryResult:
    """Execute a validated read-only SQL query across multiple isolated datasets (e.g. `data`, `data_2`)."""
    if not file_map:
        raise ValueError("At least one dataset table is required.")
    allowed = {k.lower() for k in file_map.keys()}
    safe_sql = validate_readonly_sql(
        sql,
        allowed_tables=allowed,
        dialect="duckdb",
        block_qualified_tables=True,
    )
    limit = max(1, int(max_rows or settings.max_result_rows))
    started = time.perf_counter()

    with _managed_duckdb_connection(timeout_seconds=timeout_seconds) as (conn, timed_out):
        try:
            for tbl_name, fpath in file_map.items():
                _load_file_into_connection(conn, fpath, tbl_name)
            conn.execute("SET enable_external_access = false")

            wrapped_sql = f"SELECT * FROM ({safe_sql}) AS _emma_subq LIMIT {limit + 1}"
            cursor = conn.execute(wrapped_sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            raw_rows = cursor.fetchall()
        except Exception as exc:
            if timed_out.is_set() or isinstance(exc, duckdb.InterruptException):
                logger.warning("duckdb_multi_query_timeout tables=%s", sorted(allowed))
                raise QueryTimeoutError(
                    f"Query exceeded the {timeout_seconds or settings.query_timeout_seconds}s time limit."
                ) from exc
            raise

        truncated = len(raw_rows) > limit
        sliced = raw_rows[:limit]
        rows = [{col: _json_safe(val) for col, val in zip(columns, row)} for row in sliced]
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "duckdb_multi_query_ok tables=%s rows=%s truncated=%s duration_ms=%s",
            sorted(allowed),
            len(rows),
            truncated,
            elapsed_ms,
        )
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            sql=safe_sql,
        )


def profile_and_scan_gaps(file_path: Path, preview_rows: int = 10) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build a rich dataset profile and automated Gap Scanner findings using DuckDB."""
    with _managed_duckdb_connection() as (conn, timed_out):
        try:
            _load_file_into_connection(conn, file_path, "data")
            conn.execute("SET enable_external_access = false")

            row_count = int(conn.execute("SELECT COUNT(*) FROM data").fetchone()[0])
            schema_rows = conn.execute("DESCRIBE data").fetchall()
            if not schema_rows:
                raise ValueError("Dataset contains no readable columns.")
        except Exception as exc:
            if timed_out.is_set() or isinstance(exc, duckdb.InterruptException):
                raise QueryTimeoutError("Dataset profiling timed out.") from exc
            raise
        columns_info: list[dict[str, Any]] = []
        gaps: list[dict[str, Any]] = []

        total_cells = max(row_count * max(len(schema_rows), 1), 1)
        total_missing = 0

        for col_name, col_type, *_ in schema_rows:
            qcol = _quote_ident(col_name)
            stats_row = conn.execute(
                f"SELECT COUNT(*) - COUNT({qcol}), COUNT(DISTINCT {qcol}) FROM data"
            ).fetchone()
            null_count = int(stats_row[0])
            distinct_count = int(stats_row[1])
            total_missing += null_count
            null_pct = round((null_count / max(row_count, 1)) * 100, 2)

            samples_raw = conn.execute(
                f"SELECT DISTINCT {qcol} FROM data WHERE {qcol} IS NOT NULL LIMIT 3"
            ).fetchall()
            samples = [_json_safe(r[0]) for r in samples_raw]

            col_meta: dict[str, Any] = {
                "name": col_name,
                "type": col_type,
                "null_count": null_count,
                "null_percent": null_pct,
                "distinct_count": distinct_count,
                "samples": samples,
            }

            is_numeric = any(t in col_type.upper() for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "BIGINT", "REAL"))
            if is_numeric and row_count > 0:
                num_stats = conn.execute(
                    f"SELECT MIN({qcol}), MAX({qcol}), AVG({qcol}), STDDEV({qcol}) FROM data"
                ).fetchone()
                col_meta["min"] = _json_safe(num_stats[0])
                col_meta["max"] = _json_safe(num_stats[1])
                col_meta["mean"] = _json_safe(num_stats[2])
                col_meta["stddev"] = _json_safe(num_stats[3])

                # Check IQR outliers for gap detection
                if row_count >= 20:
                    try:
                        q1, q3 = conn.execute(
                            f"SELECT quantile_cont({qcol}, 0.25), quantile_cont({qcol}, 0.75) FROM data"
                        ).fetchone()
                        if q1 is not None and q3 is not None and q3 > q1:
                            iqr = q3 - q1
                            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                            outliers = int(
                                conn.execute(
                                    f"SELECT COUNT(*) FROM data WHERE {qcol} < ? OR {qcol} > ?",
                                    [low, high],
                                ).fetchone()[0]
                            )
                            if outliers > 0 and (outliers / row_count) >= 0.01:
                                gaps.append({
                                    "severity": "medium",
                                    "category": "outliers",
                                    "column": col_name,
                                    "title": f"Outlier spike in '{col_name}'",
                                    "detail": f"{outliers:,} rows ({round(outliers / row_count * 100, 1)}%) lie outside the IQR range [{_json_safe(low)}, {_json_safe(high)}].",
                                    "recommendation": f"Investigate extreme values in '{col_name}' before using averages in executive reporting.",
                                })
                    except Exception:
                        pass

            # Gap Scanner rules
            if null_pct >= 20:
                gaps.append({
                    "severity": "high",
                    "category": "missing_data",
                    "column": col_name,
                    "title": f"High missingness in '{col_name}' ({null_pct}%)",
                    "detail": f"{null_count:,} of {row_count:,} rows are NULL. Metrics grouped by this column may be biased.",
                    "recommendation": f"Audit upstream capture for '{col_name}' or explicitly bucket NULLs as 'Unknown'.",
                })
            elif null_pct >= 5:
                gaps.append({
                    "severity": "low",
                    "category": "missing_data",
                    "column": col_name,
                    "title": f"Missing values in '{col_name}' ({null_pct}%)",
                    "detail": f"{null_count:,} rows are missing values.",
                    "recommendation": "Check whether missingness correlates with a specific cohort or time window.",
                })

            if row_count > 10 and distinct_count == 1:
                gaps.append({
                    "severity": "low",
                    "category": "low_signal",
                    "column": col_name,
                    "title": f"Constant column '{col_name}'",
                    "detail": "Every non-null row contains the exact same value; provides no segmentation power.",
                    "recommendation": "Consider dropping or verifying upstream ingestion mapping.",
                })

            columns_info.append(col_meta)

        # Duplicate row check
        col_list = ", ".join(_quote_ident(c[0]) for c in schema_rows)
        distinct_rows = int(conn.execute(f"SELECT COUNT(*) FROM (SELECT DISTINCT {col_list} FROM data)").fetchone()[0])
        duplicate_rows = max(0, row_count - distinct_rows)
        duplicate_pct = round((duplicate_rows / max(row_count, 1)) * 100, 2)
        if duplicate_pct >= 1.0:
            gaps.append({
                "severity": "high" if duplicate_pct >= 5 else "medium",
                "category": "duplicates",
                "column": None,
                "title": f"Duplicate records detected ({duplicate_pct}%)",
                "detail": f"{duplicate_rows:,} duplicate rows found. Sums and counts may be inflated.",
                "recommendation": "Deduplicate using a primary key or event timestamp before KPI rollups.",
            })

        missing_pct = round((total_missing / total_cells) * 100, 2)
        health_score = round(max(0.0, 100.0 - missing_pct * 0.7 - duplicate_pct * 0.3), 2)

        preview_cursor = conn.execute(f"SELECT * FROM data LIMIT {int(preview_rows)}")
        preview_cols = [d[0] for d in (preview_cursor.description or [])]
        preview = [
            {col: _json_safe(val) for col, val in zip(preview_cols, r)}
            for r in preview_cursor.fetchall()
        ]

        profile = {
            "row_count": row_count,
            "column_count": len(schema_rows),
            "missing_percent": missing_pct,
            "duplicate_rows": duplicate_rows,
            "duplicate_percent": duplicate_pct,
            "health_score": health_score,
            "columns": columns_info,
            "preview": preview,
        }
        return profile, gaps


def run_instant_eda(file_path: Path) -> dict[str, Any]:
    """Run zero-cost deterministic EDA in DuckDB (summary stats, top categories, correlations)."""
    with _managed_duckdb_connection() as (conn, timed_out):
        try:
            _load_file_into_connection(conn, file_path, "data")
            conn.execute("SET enable_external_access = false")

            row_count = int(conn.execute("SELECT COUNT(*) FROM data").fetchone()[0])
            schema_rows = conn.execute("DESCRIBE data").fetchall()
        except Exception as exc:
            if timed_out.is_set() or isinstance(exc, duckdb.InterruptException):
                raise QueryTimeoutError("Instant EDA timed out.") from exc
            raise

        numeric_cols: list[str] = []
        categorical_cols: list[str] = []
        for col_name, col_type, *_ in schema_rows:
            upper = col_type.upper()
            if any(t in upper for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "BIGINT", "REAL")):
                numeric_cols.append(col_name)
            elif any(t in upper for t in ("VARCHAR", "CHAR", "TEXT", "BOOL")):
                categorical_cols.append(col_name)

        numeric_summary: list[dict[str, Any]] = []
        for col in numeric_cols[:16]:
            qc = _quote_ident(col)
            row = conn.execute(
                f"""
                SELECT COUNT({qc}),
                       COUNT(*) - COUNT({qc}),
                       COUNT(DISTINCT {qc}),
                       SUM(CASE WHEN {qc} = 0 THEN 1 ELSE 0 END),
                       MIN({qc}),
                       quantile_cont({qc}, 0.05),
                       quantile_cont({qc}, 0.25),
                       quantile_cont({qc}, 0.5),
                       quantile_cont({qc}, 0.75),
                       quantile_cont({qc}, 0.95),
                       MAX({qc}),
                       AVG({qc}),
                       VAR_SAMP({qc}),
                       STDDEV_SAMP({qc}),
                       SKEWNESS({qc}),
                       KURTOSIS({qc})
                FROM data
                """
            ).fetchone()
            mode_row = conn.execute(
                f"SELECT {qc}, COUNT(*) FROM data WHERE {qc} IS NOT NULL GROUP BY {qc} ORDER BY 2 DESC LIMIT 1"
            ).fetchone()
            count_val = int(row[0] or 0)
            null_val = int(row[1] or 0)
            q1 = _json_safe(row[6])
            q3 = _json_safe(row[8])
            iqr = round(float(q3) - float(q1), 4) if (q1 is not None and q3 is not None) else None
            outlier_count = 0
            if iqr is not None and iqr > 0:
                lo = float(q1) - 1.5 * iqr
                hi = float(q3) + 1.5 * iqr
                outlier_count = int(
                    conn.execute(f"SELECT COUNT(*) FROM data WHERE {qc} IS NOT NULL AND ({qc} < {lo} OR {qc} > {hi})").fetchone()[0]
                )
            numeric_summary.append({
                "column": col,
                "count": count_val,
                "null_count": null_val,
                "null_percent": round(null_val / max(row_count, 1) * 100, 1),
                "distinct": int(row[2] or 0),
                "zeros": int(row[3] or 0),
                "min": _json_safe(row[4]),
                "p5": _json_safe(row[5]),
                "q1": q1,
                "median": _json_safe(row[7]),
                "mode": _json_safe(mode_row[0]) if mode_row else None,
                "mean": _json_safe(row[11]),
                "q3": q3,
                "iqr": iqr,
                "p95": _json_safe(row[9]),
                "max": _json_safe(row[10]),
                "variance": _json_safe(row[12]),
                "stddev": _json_safe(row[13]),
                "skewness": _json_safe(row[14]),
                "kurtosis": _json_safe(row[15]),
                "outliers": outlier_count,
            })

        top_categories: list[dict[str, Any]] = []
        for col in categorical_cols[:8]:
            qc = _quote_ident(col)
            distinct = int(conn.execute(f"SELECT COUNT(DISTINCT {qc}) FROM data").fetchone()[0])
            if 1 < distinct <= 500:
                vals = conn.execute(
                    f"""
                    SELECT {qc}, COUNT(*) AS cnt
                    FROM data
                    WHERE {qc} IS NOT NULL
                    GROUP BY {qc}
                    ORDER BY cnt DESC
                    LIMIT 5
                    """
                ).fetchall()
                top_categories.append({
                    "column": col,
                    "distinct_count": distinct,
                    "top_values": [
                        {
                            "value": _json_safe(v[0]),
                            "count": int(v[1]),
                            "percent": round(int(v[1]) / max(row_count, 1) * 100, 1),
                        }
                        for v in vals
                    ],
                })

        correlations: list[dict[str, Any]] = []
        if row_count >= 5 and len(numeric_cols) >= 2:
            sample_num = numeric_cols[:8]
            for i in range(len(sample_num)):
                for j in range(i + 1, len(sample_num)):
                    c1, c2 = sample_num[i], sample_num[j]
                    q1, q2 = _quote_ident(c1), _quote_ident(c2)
                    try:
                        r = conn.execute(f"SELECT corr({q1}, {q2}) FROM data").fetchone()[0]
                        val = _json_safe(r)
                        if val is not None:
                            correlations.append({"col_a": c1, "col_b": c2, "r": val})
                    except Exception:
                        continue
            correlations.sort(key=lambda item: abs(item["r"]), reverse=True)

        return {
            "row_count": row_count,
            "numeric_summary": numeric_summary,
            "top_categories": top_categories,
            "correlations": correlations[:10],
        }
