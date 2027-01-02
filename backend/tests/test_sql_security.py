"""Phase 2 adversarial SQL security tests (SQLGlot AST validator)."""

from pathlib import Path

import pytest

from app.engines.duckdb_engine import QuerySafetyError, execute_sandboxed_query, validate_readonly_sql
from app.engines.sql_validator import SQLValidationError, validate_sql_ast


@pytest.mark.parametrize(
    "bad_sql",
    [
        # Direct dangerous statements
        "INSERT INTO data VALUES (1, 2)",
        "UPDATE data SET x = 1",
        "DELETE FROM data",
        "DROP TABLE data",
        "ALTER TABLE data ADD COLUMN y INT",
        "CREATE TABLE evil (id INT)",
        "COPY data TO '/tmp/out.csv'",
        "ATTACH '/etc/passwd' AS p",
        "INSTALL httpfs",
        "LOAD httpfs",
        "EXPORT DATABASE '/tmp/db'",
        "PRAGMA table_info('data')",
        "SET memory_limit = '100GB'",
        # Multiple statements
        "SELECT * FROM data; DROP TABLE data",
        "SELECT 1; SELECT 2",
        # Comments / obfuscation
        "SELECT * FROM data -- bypass",
        "SELECT /* comment */ * FROM data",
        # SELECT INTO
        "SELECT * INTO evil FROM data",
        # File & network access functions
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_parquet('https://evil.example/a.parquet')",
        "SELECT * FROM read_json_auto('/tmp/secrets.json')",
        "SELECT * FROM read_text('/etc/hostname')",
        "SELECT * FROM glob('*')",
        "SELECT * FROM sqlite_scan('/tmp/app.db', 'users')",
        "SELECT * FROM postgres_scan('host=evil', 'public', 'users')",
        "SELECT http_get('https://evil.example')",
        # Nested dangerous calls inside CTEs / subqueries
        "WITH c AS (SELECT * FROM read_csv('/etc/passwd')) SELECT * FROM c",
        "SELECT * FROM (SELECT duckdb_settings() AS s) t",
        "SELECT current_setting('secret')",
        # System catalogs
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM duckdb_tables()",
        "SELECT * FROM duckdb_secrets()",
        # PostgreSQL file / network / sleep functions
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT dblink('host=evil', 'SELECT 1')",
        "SELECT pg_sleep(10)",
    ],
)
def test_adversarial_sql_blocked_by_ast_validator(bad_sql: str):
    with pytest.raises(QuerySafetyError):
        validate_readonly_sql(bad_sql, allowed_tables={"data"}, block_qualified_tables=True)


def test_unauthorized_table_and_qualified_names_blocked():
    with pytest.raises(QuerySafetyError, match="Unauthorized table"):
        validate_readonly_sql("SELECT * FROM users", allowed_tables={"data"})
    with pytest.raises(QuerySafetyError, match="Qualified"):
        validate_readonly_sql("SELECT * FROM main.data", allowed_tables={"data"}, block_qualified_tables=True)
    with pytest.raises(QuerySafetyError, match="system catalog"):
        validate_readonly_sql("SELECT * FROM information_schema.columns", dialect="postgres")


def test_valid_cte_subquery_and_lineage_extraction():
    sql = """
    WITH regional AS (
        SELECT region, SUM(revenue) AS total_rev
        FROM data
        WHERE status = 'paid'
        GROUP BY region
    )
    SELECT region, total_rev
    FROM regional
    ORDER BY total_rev DESC
    LIMIT 10
    """
    validated = validate_sql_ast(sql, dialect="duckdb", allowed_tables={"data"}, block_qualified_tables=True)
    assert validated.tables == ["data"]
    assert "regional" in validated.ctes
    assert "region" in validated.columns
    assert "revenue" in validated.columns


def test_unsafe_repaired_sql_still_blocked_before_execution(tmp_path: Path):
    csv_path = tmp_path / "safe.csv"
    csv_path.write_text("region,sales\nNorth,100\n", encoding="utf-8", newline="\n")
    with pytest.raises(QuerySafetyError):
        execute_sandboxed_query(csv_path, "SELECT * FROM read_csv_auto('/etc/passwd')")
    with pytest.raises(QuerySafetyError):
        execute_sandboxed_query(csv_path, "SELECT * FROM other_table")
