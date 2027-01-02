"""Defense-in-depth SQL AST validator powered by SQLGlot.

Pipeline:
  AI / User SQL -> Lex/comment guard -> SQLGlot AST parse ->
  Statement allowlist -> Forbidden node/function scan ->
  CTE-aware table authorization -> Canonical SQL output.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

logger = logging.getLogger("emma.sql_security")


class SQLValidationError(ValueError):
    """Raised when SQL fails AST security or authorization validation."""


ALLOWED_ROOT_NODES = (exp.Select, exp.Union, exp.Intersect, exp.Except)

# Build forbidden node tuple defensively across sqlglot versions.
_FORBIDDEN_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "Merge",
    "Command",
    "Copy",
    "Pragma",
    "Set",
    "LoadData",
    "Transaction",
    "Commit",
    "Rollback",
    "Grant",
    "Revoke",
    "TruncateTable",
    "Use",
    "Attach",
    "Detach",
    "Show",
    "Describe",
    "Into",
    "ReadCSV",
)
FORBIDDEN_NODES = tuple(
    getattr(exp, name) for name in _FORBIDDEN_NODE_NAMES if hasattr(exp, name)
)

BLOCKED_SCHEMAS = {
    "information_schema",
    "pg_catalog",
    "pg_toast",
    "pg_temp",
    "sys",
    "system",
    "mysql",
}

BLOCKED_FUNCTIONS = {
    # DuckDB file, glob, and scan functions
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "read_json",
    "read_json_auto",
    "read_ndjson",
    "read_ndjson_auto",
    "read_text",
    "read_blob",
    "read_xlsx",
    "sniff_csv",
    "glob",
    "scan_parquet",
    "parquet_scan",
    "csv_scan",
    "json_scan",
    "sqlite_scan",
    "postgres_scan",
    "mysql_scan",
    "iceberg_scan",
    "delta_scan",
    "excel_scan",
    "write_csv",
    "write_parquet",
    "export_database",
    # DuckDB system/metadata/extension functions
    "duckdb_settings",
    "duckdb_tables",
    "duckdb_columns",
    "duckdb_databases",
    "duckdb_extensions",
    "duckdb_functions",
    "duckdb_memory",
    "duckdb_secrets",
    "duckdb_temporary_files",
    "duckdb_views",
    "duckdb_indexes",
    "duckdb_types",
    "current_setting",
    "set_config",
    "query",
    "query_table",
    "httpfs",
    "http_get",
    "http_post",
    # PostgreSQL file / OS / network functions
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_stat_file",
    "pg_execute_server_program",
    "pg_sleep",
    "dblink",
    "dblink_exec",
    "lo_import",
    "lo_export",
    "copy_to",
    "copy_from",
    # Generic dangerous execution functions
    "system",
    "shell",
    "exec",
    "eval",
    "install",
    "load",
}

BLOCKED_FUNCTION_PREFIXES = ("pragma_", "duckdb_", "read_", "write_", "pg_read_", "pg_ls_")


@dataclass(frozen=True)
class ValidatedSQL:
    sql: str
    tables: list[str]
    columns: list[str]
    ctes: list[str]


def _func_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name or "").strip().lower()
    if isinstance(node, exp.Func):
        sql_name = getattr(node, "sql_name", None)
        if callable(sql_name):
            try:
                return str(sql_name()).strip().lower()
            except Exception:
                pass
        return str(node.key or "").strip().lower()
    return ""


def _is_blocked_function(name: str) -> bool:
    if not name:
        return False
    if name in BLOCKED_FUNCTIONS:
        return True
    return any(name.startswith(prefix) for prefix in BLOCKED_FUNCTION_PREFIXES)


def validate_sql_ast(
    sql: str,
    *,
    dialect: str = "duckdb",
    allowed_tables: set[str] | None = None,
    block_qualified_tables: bool = False,
) -> ValidatedSQL:
    """Parse and strictly validate a single read-only SQL query using SQLGlot."""
    cleaned = (sql or "").strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise SQLValidationError("SQL query is empty.")

    # Reject SQL comments to prevent parser-differential obfuscation
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise SQLValidationError("SQL comments are not allowed.")

    try:
        statements = sqlglot.parse(cleaned, read=dialect)
    except ParseError as exc:
        logger.warning("sql_parse_rejected dialect=%s reason=ParseError", dialect)
        raise SQLValidationError("SQL query could not be parsed safely.") from exc

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise SQLValidationError("Only a single SQL statement is allowed.")

    tree = statements[0]
    if not isinstance(tree, ALLOWED_ROOT_NODES):
        raise SQLValidationError("Only read-only SELECT or WITH queries are permitted.")

    # 1. Block forbidden statement/clause nodes anywhere inside AST (including nested CTEs/subqueries)
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise SQLValidationError(f"Forbidden SQL construct detected: {type(node).__name__}.")

        # 2. Block SELECT ... INTO
        if isinstance(node, exp.Select) and node.args.get("into") is not None:
            raise SQLValidationError("SELECT INTO is not allowed.")

        # 3. Block dangerous functions (file I/O, network, system catalogs, extensions)
        if isinstance(node, (exp.Func, exp.Anonymous)):
            fn = _func_name(node)
            if _is_blocked_function(fn):
                raise SQLValidationError(f"Forbidden SQL function detected: {fn}.")

    # 4. Collect CTE names so they aren't mistaken for unauthorized physical tables
    cte_names: list[str] = []
    cte_set: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        alias = cte.alias_or_name.strip().lower()
        if alias:
            cte_names.append(alias)
            cte_set.add(alias)

    # 5. Authorize every table reference
    allowed_lower = {t.lower() for t in allowed_tables} if allowed_tables is not None else None
    referenced_tables: list[str] = []
    for tbl in tree.find_all(exp.Table):
        catalog = (tbl.catalog or "").strip().lower()
        db = (tbl.db or "").strip().lower()
        name = (tbl.name or "").strip().lower()

        if not name:
            raise SQLValidationError("Unnamed or function-based table reference is not allowed.")
        if catalog in BLOCKED_SCHEMAS or db in BLOCKED_SCHEMAS or name in BLOCKED_SCHEMAS:
            raise SQLValidationError("Access to system catalog tables is not allowed.")
        if block_qualified_tables and (catalog or db):
            raise SQLValidationError("Qualified external table references are not allowed.")
        if "/" in name or "\\" in name or ".." in name:
            raise SQLValidationError("File path table references are not allowed.")

        if name in cte_set:
            continue
        if allowed_lower is not None and name not in allowed_lower:
            raise SQLValidationError(f"Unauthorized table reference: '{name}'.")
        if name not in referenced_tables:
            referenced_tables.append(name)

    # 6. Collect referenced columns for lineage metadata
    columns: list[str] = []
    for col in tree.find_all(exp.Column):
        col_name = col.name.strip()
        if col_name and col_name not in columns:
            columns.append(col_name)

    return ValidatedSQL(
        sql=cleaned,
        tables=referenced_tables,
        columns=columns,
        ctes=cte_names,
    )
