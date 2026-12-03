"""SQLite Text-to-SQL RLVR composite reward and execution verifier."""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)


def _ro_authorizer(action: int, arg1: str | None, arg2: str | None, db: str | None, trig: str | None) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def extract_sql(text: str) -> str | None:
    if not text or not text.strip():
        return None
    matches = _SQL_FENCE_RE.findall(text)
    if matches:
        for block in reversed(matches):
            s = block.strip()
            if s:
                return s
    m = re.findall(r"((?:WITH|SELECT)\b[\s\S]*?)(?:;|$)", text, re.IGNORECASE)
    if m:
        return m[-1].strip()
    return None


def _norm_cell(v: Any) -> tuple[int, Any]:
    if v is None:
        return (0, None)
    if isinstance(v, bool):
        return (1, int(v))
    if isinstance(v, (int, float)):
        if math.isnan(v) or math.isinf(v):
            return (2, str(v))
        if abs(v - round(v)) <= 1e-6:
            return (1, int(round(v)))
        return (1, round(float(v), 5))
    return (3, str(v))


def _norm_row(row: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    return tuple(_norm_cell(v) for v in row)


def execute_readonly(db_path: Path, sql: str, max_steps: int = 100_000) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True, timeout=2.0)
    steps = 0

    def _progress() -> int:
        nonlocal steps
        steps += 1000
        return 1 if steps > max_steps else 0

    try:
        conn.set_authorizer(_ro_authorizer)
        conn.set_progress_handler(_progress, 1000)
        cur = conn.cursor()
        cur.execute(sql.strip().rstrip(";"))
        if cur.description is None:
            raise ValueError("no result set")
        return cur.fetchall()
    finally:
        conn.close()


def rows_match_strict(pred_rows: list[tuple[Any, ...]], gold_rows: list[tuple[Any, ...]]) -> bool:
    if len(pred_rows) != len(gold_rows):
        return False
    return Counter(_norm_row(r) for r in pred_rows) == Counter(_norm_row(r) for r in gold_rows)


def score_sql_response(
    response_text: str,
    db_root: Path,
    db_id: str,
    gold_sql: str,
    db_snapshots: list[str],
    gold_cache: dict[tuple[str, str, str], list[tuple[Any, ...]]] | None = None,
) -> tuple[float, bool]:
    """Return (composite_reward, exact_match).

    Composite reward tiers:
      - 0.0: no extractable SQL query
      - 0.2: SQL query fails execution on any database snapshot
      - 0.6: SQL query executes cleanly across all snapshots, wrong result
      - 1.0: exact multiset match across all database snapshots
    """
    sql = extract_sql(response_text)
    if not sql:
        return 0.0, False

    db_dir = db_root / db_id
    all_matched = True
    for snap in db_snapshots:
        path = db_dir / snap
        ckey = (db_id, gold_sql, snap)
        try:
            if gold_cache is not None and ckey in gold_cache:
                gold_rows = gold_cache[ckey]
            else:
                gold_rows = execute_readonly(path, gold_sql)
                if gold_cache is not None:
                    gold_cache[ckey] = gold_rows
            pred_rows = execute_readonly(path, sql)
        except Exception:
            return 0.2, False
        if not rows_match_strict(pred_rows, gold_rows):
            all_matched = False

    return (1.0, True) if all_matched else (0.6, False)


def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        for msg in reversed(completion):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                c = msg.get("content") or ""
                if isinstance(c, str) and c.strip():
                    return c
    return ""


def make_reward_func(db_root: Path):
    gold_cache: dict[tuple[str, str, str], list[tuple[Any, ...]]] = {}

    def sql_execution_reward(
        completions: list[Any],
        db_id: list[str],
        gold_sql: list[str],
        db_snapshots: list[list[str]],
        **kwargs: Any,
    ) -> list[float]:
        out: list[float] = []
        for comp, did, gsql, snaps in zip(completions, db_id, gold_sql, db_snapshots, strict=True):
            r, _ = score_sql_response(_extract_text(comp), db_root, did, gsql, snaps, gold_cache=gold_cache)
            out.append(r)
        return out

    return sql_execution_reward
