"""SQLite persistence and in-memory activity/history helpers for reply_merge."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path


def _load_sibling(name: str):
    import importlib.util
    import sys

    mod_key = f"astrbot_plugin_reply_merge_{name}"
    path = (Path(__file__).resolve().parent / f"{name}.py").resolve()
    cached = sys.modules.get(mod_key)
    if cached is not None:
        cached_file = getattr(cached, "__file__", None)
        if cached_file and Path(cached_file).resolve() == path:
            return cached
    spec = importlib.util.spec_from_file_location(mod_key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load sibling module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_key] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_key, None)
        raise
    return mod


if __package__:
    from .utils import _clean_utf8
else:
    _utils = _load_sibling("utils")
    _clean_utf8 = _utils._clean_utf8

DEFAULT_THOUGHT_HISTORY_LIMIT = 100
ACTIVITY_MEM_LIMIT = 300
PROACTIVE_ACTIONS = ("proactive_send", "proactive_keep")


def _record_matches_query(record: dict, q_lower: str) -> bool:
    """Return True if any user-visible text field in ``record`` contains ``q_lower``."""
    needle = (q_lower or "").casefold()
    if not needle:
        return True
    for field in ("session_label", "sender_label"):
        val = record.get(field)
        if val and needle in str(val).casefold():
            return True
    for list_field in ("messages", "ambient"):
        for item in record.get(list_field) or ():
            if item is not None and needle in str(item).casefold():
                return True
    for thought in record.get("thoughts") or ():
        if not isinstance(thought, dict):
            continue
        for key in ("thought", "summary"):
            val = thought.get(key)
            if val and needle in str(val).casefold():
                return True
        for list_key in ("points", "questions"):
            vals = thought.get(list_key)
            if isinstance(vals, str):
                if needle in vals.casefold():
                    return True
            elif isinstance(vals, (list, tuple)):
                for item in vals:
                    if item is not None and needle in str(item).casefold():
                        return True
    return False


class ThoughtHistoryStore:
    """Lightweight SQLite store for persisted thought chains (stdlib-only)."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS thought_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_key TEXT NOT NULL,
                    session_label TEXT NOT NULL,
                    sender_label TEXT NOT NULL DEFAULT '',
                    is_group INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    time_str TEXT NOT NULL,
                    messages_json TEXT NOT NULL,
                    ambient_json TEXT NOT NULL,
                    thoughts_json TEXT NOT NULL,
                    final_action TEXT NOT NULL DEFAULT 'reply',
                    total_wait REAL NOT NULL DEFAULT 0.0,
                    merged_count INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            cols = {
                str(r[1])
                for r in self._conn.execute("PRAGMA table_info(thought_records)").fetchall()
            }
            if "sender_label" not in cols:
                self._conn.execute(
                    "ALTER TABLE thought_records ADD COLUMN sender_label TEXT NOT NULL DEFAULT ''"
                )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_thought_records_session_time
                ON thought_records (session_key, created_at DESC, id DESC)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_thought_records_created
                ON thought_records (created_at DESC, id DESC)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_activity (
                    umo TEXT PRIMARY KEY,
                    session_key TEXT NOT NULL DEFAULT '',
                    session_label TEXT NOT NULL DEFAULT '',
                    sender_label TEXT NOT NULL DEFAULT '',
                    is_group INTEGER NOT NULL DEFAULT 0,
                    platform_name TEXT NOT NULL DEFAULT '',
                    last_user_at REAL NOT NULL DEFAULT 0.0,
                    last_bot_at REAL NOT NULL DEFAULT 0.0,
                    last_proactive_at REAL NOT NULL DEFAULT 0.0,
                    proactive_unanswered INTEGER NOT NULL DEFAULT 0,
                    proactive_today_date TEXT NOT NULL DEFAULT '',
                    proactive_today_count INTEGER NOT NULL DEFAULT 0,
                    last_bot_preview TEXT NOT NULL DEFAULT ''
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interaction_memories (
                    umo TEXT PRIMARY KEY,
                    session_key TEXT NOT NULL DEFAULT '',
                    session_label TEXT NOT NULL DEFAULT '',
                    impressions_json TEXT NOT NULL DEFAULT '[]',
                    threads_json TEXT NOT NULL DEFAULT '[]',
                    pending_turns_json TEXT NOT NULL DEFAULT '[]',
                    unrefined_count INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL DEFAULT 0.0
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_interaction_memories_sess
                ON interaction_memories (session_key)
                """
            )
            self._conn.commit()

    @staticmethod
    def _activity_row_to_dict(row: sqlite3.Row) -> dict:
        return {
            "umo": str(row["umo"]),
            "session_key": str(row["session_key"]),
            "session_label": str(row["session_label"]),
            "sender_label": str(row["sender_label"]),
            "is_group": bool(row["is_group"]),
            "platform_name": str(row["platform_name"]),
            "last_user_at": float(row["last_user_at"]),
            "last_bot_at": float(row["last_bot_at"]),
            "last_proactive_at": float(row["last_proactive_at"]),
            "proactive_unanswered": int(row["proactive_unanswered"]),
            "proactive_today_date": str(row["proactive_today_date"]),
            "proactive_today_count": int(row["proactive_today_count"]),
            "last_bot_preview": str(row["last_bot_preview"]),
        }

    def record_user_activity(
        self,
        umo: str,
        *,
        session_key: str,
        session_label: str,
        sender_label: str = "",
        is_group: bool = False,
        platform_name: str = "",
        now: float | None = None,
    ) -> None:
        target = _clean_utf8(str(umo or "").strip())
        if not target:
            return
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO session_activity (
                    umo, session_key, session_label, sender_label, is_group,
                    platform_name, last_user_at, proactive_unanswered
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(umo) DO UPDATE SET
                    session_key = CASE WHEN excluded.session_key != '' THEN excluded.session_key ELSE session_activity.session_key END,
                    session_label = CASE WHEN excluded.session_label != '' THEN excluded.session_label ELSE session_activity.session_label END,
                    sender_label = CASE WHEN excluded.sender_label != '' THEN excluded.sender_label ELSE session_activity.sender_label END,
                    platform_name = CASE WHEN excluded.platform_name != '' THEN excluded.platform_name ELSE session_activity.platform_name END,
                    is_group = excluded.is_group,
                    last_user_at = excluded.last_user_at,
                    proactive_unanswered = 0
                """,
                (
                    target,
                    _clean_utf8(session_key or ""),
                    _clean_utf8(session_label or ""),
                    _clean_utf8(sender_label or ""),
                    1 if is_group else 0,
                    _clean_utf8(platform_name or ""),
                    ts,
                ),
            )
            self._conn.commit()

    def record_bot_reply(
        self,
        umo: str,
        *,
        preview: str = "",
        now: float | None = None,
        session_key: str = "",
        session_label: str = "",
        is_group: bool = False,
        platform_name: str = "",
    ) -> None:
        target = _clean_utf8(str(umo or "").strip())
        if not target:
            return
        ts = time.time() if now is None else float(now)
        clean_preview = _clean_utf8(" ".join(str(preview or "").split())[:140])
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO session_activity (
                    umo, session_key, session_label, is_group,
                    platform_name, last_bot_at, last_bot_preview
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(umo) DO UPDATE SET
                    last_bot_at = excluded.last_bot_at,
                    last_bot_preview = CASE WHEN excluded.last_bot_preview != '' THEN excluded.last_bot_preview ELSE session_activity.last_bot_preview END,
                    session_key = CASE WHEN excluded.session_key != '' THEN excluded.session_key ELSE session_activity.session_key END,
                    session_label = CASE WHEN excluded.session_label != '' THEN excluded.session_label ELSE session_activity.session_label END,
                    platform_name = CASE WHEN excluded.platform_name != '' THEN excluded.platform_name ELSE session_activity.platform_name END,
                    is_group = CASE WHEN excluded.session_key != '' OR excluded.session_label != '' THEN excluded.is_group ELSE session_activity.is_group END
                """,
                (
                    target,
                    _clean_utf8(session_key or ""),
                    _clean_utf8(session_label or ""),
                    1 if is_group else 0,
                    _clean_utf8(platform_name or ""),
                    ts,
                    clean_preview,
                ),
            )
            self._conn.commit()

    def record_proactive_attempt(
        self,
        umo: str,
        *,
        sent: bool,
        now: float | None = None,
        today: str | None = None,
    ) -> None:
        target = _clean_utf8(str(umo or "").strip())
        if not target:
            return
        ts = time.time() if now is None else float(now)
        day = _clean_utf8(
            str(today) if today else time.strftime("%Y-%m-%d", time.localtime(ts))
        )
        with self._lock:
            existing = self._conn.execute(
                """
                SELECT last_bot_at, proactive_unanswered, proactive_today_date, proactive_today_count
                FROM session_activity WHERE umo = ?
                """,
                (target,),
            ).fetchone()
            if existing is None:
                last_bot_at = ts if sent else 0.0
                unanswered = 1 if sent else 0
                today_date = day if sent else ""
                today_count = 1 if sent else 0
                self._conn.execute(
                    """
                    INSERT INTO session_activity (
                        umo, last_bot_at, last_proactive_at,
                        proactive_unanswered, proactive_today_date, proactive_today_count
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        _clean_utf8(target),
                        last_bot_at,
                        ts,
                        unanswered,
                        _clean_utf8(today_date),
                        today_count,
                    ),
                )
            else:
                if sent:
                    last_bot_at = ts
                    unanswered = int(existing["proactive_unanswered"]) + 1
                    if str(existing["proactive_today_date"]) == day:
                        today_count = int(existing["proactive_today_count"]) + 1
                    else:
                        today_count = 1
                    today_date = day
                else:
                    last_bot_at = float(existing["last_bot_at"])
                    unanswered = int(existing["proactive_unanswered"])
                    today_date = str(existing["proactive_today_date"])
                    today_count = int(existing["proactive_today_count"])
                self._conn.execute(
                    """
                    UPDATE session_activity SET
                        last_bot_at = ?,
                        last_proactive_at = ?,
                        proactive_unanswered = ?,
                        proactive_today_date = ?,
                        proactive_today_count = ?
                    WHERE umo = ?
                    """,
                    (
                        last_bot_at,
                        ts,
                        unanswered,
                        _clean_utf8(today_date),
                        today_count,
                        _clean_utf8(target),
                    ),
                )
            self._conn.commit()

    def get_activity(self, umo: str) -> dict | None:
        target = str(umo or "").strip()
        if not target:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM session_activity WHERE umo = ?",
                (target,),
            ).fetchone()
        return self._activity_row_to_dict(row) if row is not None else None

    def clear_proactive_unanswered(self, umo: str) -> None:
        target = str(umo or "").strip()
        if not target:
            return
        with self._lock:
            self._conn.execute(
                "UPDATE session_activity SET proactive_unanswered = 0 WHERE umo = ?",
                (target,),
            )
            self._conn.commit()

    def list_activities(self, limit: int = 200) -> list[dict]:
        lim = max(1, min(int(limit), 1000))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM session_activity
                ORDER BY MAX(last_user_at, last_bot_at) DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()
        return [self._activity_row_to_dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        def _loads(raw: str) -> list:
            try:
                val = json.loads(raw)
                return val if isinstance(val, list) else []
            except Exception:
                return []

        sender_label = ""
        try:
            sender_label = str(row["sender_label"] or "")
        except (KeyError, IndexError):
            sender_label = ""
        return {
            "id": int(row["id"]),
            "session_key": str(row["session_key"]),
            "session_label": str(row["session_label"]),
            "sender_label": sender_label,
            "is_group": bool(row["is_group"]),
            "created_at": float(row["created_at"]),
            "time": str(row["time_str"]),
            "messages": _loads(row["messages_json"]),
            "ambient": _loads(row["ambient_json"]),
            "thoughts": _loads(row["thoughts_json"]),
            "final_action": str(row["final_action"]),
            "total_wait": float(row["total_wait"]),
            "merged_count": int(row["merged_count"]),
        }

    def append(self, record: dict, max_records: int = DEFAULT_THOUGHT_HISTORY_LIMIT) -> int | None:
        if max_records <= 0:
            return None
        sess_key = _clean_utf8(str(record.get("session_key") or ""))
        raw_mc = record.get("merged_count")
        merged_count = int(raw_mc) if raw_mc is not None else 1
        final_action = str(record.get("final_action") or "reply")
        is_proactive_rec = final_action in PROACTIVE_ACTIONS
        keep_limit = max(1, int(max_records))
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO thought_records (
                    session_key, session_label, sender_label, is_group, created_at, time_str,
                    messages_json, ambient_json, thoughts_json,
                    final_action, total_wait, merged_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _clean_utf8(sess_key),
                    _clean_utf8(record.get("session_label") or ""),
                    _clean_utf8(record.get("sender_label") or ""),
                    1 if record.get("is_group") else 0,
                    float(record.get("created_at") or time.time()),
                    _clean_utf8(record.get("time") or time.strftime("%m-%d %H:%M:%S")),
                    _clean_utf8(
                        json.dumps(record.get("messages") or [], ensure_ascii=False)
                    ),
                    _clean_utf8(
                        json.dumps(record.get("ambient") or [], ensure_ascii=False)
                    ),
                    _clean_utf8(
                        json.dumps(record.get("thoughts") or [], ensure_ascii=False)
                    ),
                    _clean_utf8(final_action),
                    float(record.get("total_wait") or 0.0),
                    merged_count,
                ),
            )
            row_id = cur.lastrowid
            # Per-session quota, separated between proactive and normal records so
            # repeated proactive_keep/send entries never evict /思维链 history.
            if is_proactive_rec:
                self._conn.execute(
                    """
                    DELETE FROM thought_records
                    WHERE session_key = ?
                      AND final_action IN ('proactive_send', 'proactive_keep')
                      AND id NOT IN (
                          SELECT id FROM thought_records
                          WHERE session_key = ?
                            AND final_action IN ('proactive_send', 'proactive_keep')
                          ORDER BY created_at DESC, id DESC
                          LIMIT ?
                      )
                    """,
                    (sess_key, sess_key, keep_limit),
                )
            else:
                self._conn.execute(
                    """
                    DELETE FROM thought_records
                    WHERE session_key = ?
                      AND final_action NOT IN ('proactive_send', 'proactive_keep')
                      AND id NOT IN (
                          SELECT id FROM thought_records
                          WHERE session_key = ?
                            AND final_action NOT IN ('proactive_send', 'proactive_keep')
                          ORDER BY created_at DESC, id DESC
                          LIMIT ?
                      )
                    """,
                    (sess_key, sess_key, keep_limit),
                )
            self._conn.commit()
            return int(row_id) if row_id is not None else None

    def get_latest(self, session_key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM thought_records
                WHERE session_key = ?
                  AND final_action NOT IN ('proactive_send', 'proactive_keep')
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (session_key,),
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def list_sessions(self, limit: int = 100) -> dict:
        with self._lock:
            stat_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_records,
                    COALESCE(SUM(merged_count), 0) AS total_messages,
                    COALESCE(SUM(CASE WHEN merged_count > 1 THEN merged_count - 1 ELSE 0 END), 0) AS saved_calls,
                    COALESCE(SUM(CASE WHEN final_action = 'ignore' THEN 1 ELSE 0 END), 0) AS ignore_count,
                    COALESCE(SUM(CASE WHEN final_action = 'fallback' THEN 1 ELSE 0 END), 0) AS fallback_count,
                    COALESCE(AVG(CASE WHEN final_action NOT IN ('proactive_send', 'proactive_keep') THEN total_wait ELSE NULL END), 0.0) AS avg_wait
                FROM thought_records
                """
            ).fetchone()
            rows = self._conn.execute(
                """
                SELECT
                    r.session_key,
                    r.session_label,
                    r.is_group,
                    r.created_at,
                    r.time_str,
                    r.final_action,
                    r.messages_json,
                    r.thoughts_json,
                    agg.record_count
                FROM thought_records r
                INNER JOIN (
                    SELECT
                        session_key,
                        COUNT(*) AS record_count,
                        (
                            SELECT t2.id
                            FROM thought_records t2
                            WHERE t2.session_key = thought_records.session_key
                            ORDER BY t2.created_at DESC, t2.id DESC
                            LIMIT 1
                        ) AS latest_id
                    FROM thought_records
                    GROUP BY session_key
                ) agg ON r.id = agg.latest_id
                ORDER BY r.created_at DESC, r.id DESC
                LIMIT ?
                """,
                (max(1, min(int(limit), 500)),),
            ).fetchall()

        sessions = []
        for row in rows:
            item = self._row_to_dict(
                {
                    "id": 0,
                    "session_key": row["session_key"],
                    "session_label": row["session_label"],
                    "is_group": row["is_group"],
                    "created_at": row["created_at"],
                    "time_str": row["time_str"],
                    "messages_json": row["messages_json"],
                    "ambient_json": "[]",
                    "thoughts_json": row["thoughts_json"],
                    "final_action": row["final_action"],
                    "total_wait": 0.0,
                    "merged_count": 1,
                }
            )
            preview = ""
            for t in reversed(item["thoughts"]):
                preview = str(t.get("thought") or t.get("summary") or "").strip()
                if preview:
                    break
            if not preview and item["messages"]:
                preview = str(item["messages"][0])
            sessions.append(
                {
                    "session_key": item["session_key"],
                    "session_label": item["session_label"] or item["session_key"],
                    "is_group": item["is_group"],
                    "record_count": int(row["record_count"]),
                    "last_time": item["time"],
                    "last_created_at": item["created_at"],
                    "last_action": item["final_action"],
                    "preview": " ".join(preview.split())[:80],
                }
            )

        stats = {
            "total_records": int(stat_row["total_records"] or 0),
            "total_messages": int(stat_row["total_messages"] or 0),
            "saved_calls": int(stat_row["saved_calls"] or 0),
            "ignore_count": int(stat_row["ignore_count"] or 0),
            "fallback_count": int(stat_row["fallback_count"] or 0),
            "avg_wait": round(float(stat_row["avg_wait"] or 0.0), 1),
        }
        return {"sessions": sessions, "stats": stats}

    def list_records(
        self,
        session_key: str = "",
        action: str = "",
        query: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> dict:
        clauses: list[str] = []
        params: list[object] = []
        if session_key:
            clauses.append("session_key = ?")
            params.append(session_key)
        if action == "proactive":
            clauses.append("final_action IN ('proactive_send', 'proactive_keep')")
        elif action in ("reply", "ignore", "fallback", *PROACTIVE_ACTIONS):
            clauses.append("final_action = ?")
            params.append(action)
        q = (query or "").strip()
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(int(limit), 200))
        off = max(0, int(offset))
        with self._lock:
            if not q:
                total = int(
                    self._conn.execute(
                        f"SELECT COUNT(*) FROM thought_records {where}", params
                    ).fetchone()[0]
                )
                rows = self._conn.execute(
                    f"""
                    SELECT * FROM thought_records
                    {where}
                    ORDER BY created_at DESC, id DESC
                    LIMIT ? OFFSET ?
                    """,
                    [*params, lim, off],
                ).fetchall()
                records = [self._row_to_dict(r) for r in rows]
            else:
                rows = self._conn.execute(
                    f"""
                    SELECT * FROM thought_records
                    {where}
                    ORDER BY created_at DESC, id DESC
                    """,
                    params,
                ).fetchall()
                q_folded = q.casefold()
                matched = [
                    rec
                    for rec in (self._row_to_dict(r) for r in rows)
                    if _record_matches_query(rec, q_folded)
                ]
                total = len(matched)
                records = matched[off : off + lim]
        return {
            "records": records,
            "total": total,
            "limit": lim,
            "offset": off,
        }

    def clear(self, session_key: str = "") -> int:
        with self._lock:
            if session_key:
                cur = self._conn.execute(
                    "DELETE FROM thought_records WHERE session_key = ?",
                    (session_key,),
                )
            else:
                cur = self._conn.execute("DELETE FROM thought_records")
            self._conn.commit()
            return int(cur.rowcount or 0)

    @staticmethod
    def _memory_row_to_dict(row: sqlite3.Row) -> dict:
        def _loads_list(raw: str) -> list:
            try:
                val = json.loads(raw)
                return val if isinstance(val, list) else []
            except Exception:
                return []

        return {
            "umo": str(row["umo"]),
            "session_key": str(row["session_key"]),
            "session_label": str(row["session_label"]),
            "impressions": _loads_list(row["impressions_json"]),
            "threads": _loads_list(row["threads_json"]),
            "pending_turns": _loads_list(row["pending_turns_json"]),
            "unrefined_count": int(row["unrefined_count"]),
            "updated_at": float(row["updated_at"]),
        }

    def get_interaction_memory(self, key_or_umo: str) -> dict | None:
        target = _clean_utf8(str(key_or_umo or "").strip())
        if not target:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM interaction_memories
                WHERE umo = ? OR (session_key != '' AND session_key = ?)
                ORDER BY CASE WHEN umo = ? THEN 0 ELSE 1 END, updated_at DESC
                LIMIT 1
                """,
                (target, target, target),
            ).fetchone()
        return self._memory_row_to_dict(row) if row is not None else None

    def upsert_interaction_memory(self, record: dict) -> None:
        if not isinstance(record, dict):
            return
        umo = _clean_utf8(str(record.get("umo") or "").strip())
        if not umo:
            return
        session_key = _clean_utf8(str(record.get("session_key") or "").strip())
        session_label = _clean_utf8(str(record.get("session_label") or "").strip())
        impressions = record.get("impressions")
        threads = record.get("threads")
        pending_turns = record.get("pending_turns")
        impressions_json = _clean_utf8(
            json.dumps(impressions if isinstance(impressions, list) else [], ensure_ascii=False)
        )
        threads_json = _clean_utf8(
            json.dumps(threads if isinstance(threads, list) else [], ensure_ascii=False)
        )
        pending_turns_json = _clean_utf8(
            json.dumps(
                pending_turns if isinstance(pending_turns, list) else [],
                ensure_ascii=False,
            )
        )
        try:
            unrefined_count = max(0, int(record.get("unrefined_count") or 0))
        except (TypeError, ValueError):
            unrefined_count = 0
        try:
            updated_at = float(record.get("updated_at") or time.time())
        except (TypeError, ValueError):
            updated_at = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO interaction_memories (
                    umo, session_key, session_label,
                    impressions_json, threads_json, pending_turns_json,
                    unrefined_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(umo) DO UPDATE SET
                    session_key = CASE WHEN excluded.session_key != '' THEN excluded.session_key ELSE interaction_memories.session_key END,
                    session_label = CASE WHEN excluded.session_label != '' THEN excluded.session_label ELSE interaction_memories.session_label END,
                    impressions_json = excluded.impressions_json,
                    threads_json = excluded.threads_json,
                    pending_turns_json = excluded.pending_turns_json,
                    unrefined_count = excluded.unrefined_count,
                    updated_at = excluded.updated_at
                """,
                (
                    umo,
                    session_key,
                    session_label,
                    impressions_json,
                    threads_json,
                    pending_turns_json,
                    unrefined_count,
                    updated_at,
                ),
            )
            self._conn.commit()

    def delete_interaction_memory_item(
        self,
        key_or_umo: str,
        item_id: str = "",
        *,
        clear_all: bool = False,
    ) -> dict:
        target = _clean_utf8(str(key_or_umo or "").strip())
        if not target:
            return {"deleted": 0, "found": False}
        target_id = _clean_utf8(str(item_id or "").strip())
        ts = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM interaction_memories
                WHERE umo = ? OR (session_key != '' AND session_key = ?)
                ORDER BY CASE WHEN umo = ? THEN 0 ELSE 1 END, updated_at DESC
                LIMIT 1
                """,
                (target, target, target),
            ).fetchone()
            if row is None:
                return {"deleted": 0, "found": False}
            parsed = self._memory_row_to_dict(row)
            umo = parsed["umo"]
            impressions = parsed["impressions"]
            threads = parsed["threads"]
            if clear_all:
                prev_count = len(impressions) + len(threads)
                self._conn.execute(
                    """
                    UPDATE interaction_memories
                    SET impressions_json = '[]',
                        threads_json = '[]',
                        pending_turns_json = '[]',
                        unrefined_count = 0,
                        updated_at = ?
                    WHERE umo = ?
                    """,
                    (ts, umo),
                )
                self._conn.commit()
                return {"deleted": prev_count, "found": True}
            if not target_id:
                return {"deleted": 0, "found": True}
            new_impressions = [
                item
                for item in impressions
                if not (isinstance(item, dict) and str(item.get("id") or "") == target_id)
            ]
            new_threads = [
                item
                for item in threads
                if not (isinstance(item, dict) and str(item.get("id") or "") == target_id)
            ]
            deleted = (len(impressions) - len(new_impressions)) + (
                len(threads) - len(new_threads)
            )
            if deleted > 0:
                self._conn.execute(
                    """
                    UPDATE interaction_memories
                    SET impressions_json = ?,
                        threads_json = ?,
                        updated_at = ?
                    WHERE umo = ?
                    """,
                    (
                        _clean_utf8(json.dumps(new_impressions, ensure_ascii=False)),
                        _clean_utf8(json.dumps(new_threads, ensure_ascii=False)),
                        ts,
                        umo,
                    ),
                )
                self._conn.commit()
            return {"deleted": deleted, "found": True}

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass


def make_empty_activity(umo: str) -> dict:
    """Return a blank session-activity dictionary for ``umo``."""
    return {
        "umo": umo,
        "session_key": "",
        "session_label": "",
        "sender_label": "",
        "is_group": False,
        "platform_name": "",
        "last_user_at": 0.0,
        "last_bot_at": 0.0,
        "last_proactive_at": 0.0,
        "proactive_unanswered": 0,
        "proactive_today_date": "",
        "proactive_today_count": 0,
        "last_bot_preview": "",
    }


def ensure_activity_mem(
    activity_mem: dict[str, dict],
    umo: str,
    store: ThoughtHistoryStore | None = None,
    *,
    limit: int = ACTIVITY_MEM_LIMIT,
) -> dict:
    """Fetch or initialize the LRU-bounded in-memory activity entry for ``umo``."""
    rec = activity_mem.pop(umo, None)
    if rec is None:
        if store is not None:
            try:
                db_row = store.get_activity(umo)
            except Exception:
                db_row = None
            if db_row is not None:
                rec = dict(db_row)
        if rec is None:
            rec = make_empty_activity(umo)
    activity_mem[umo] = rec
    cap = max(1, int(limit))
    while len(activity_mem) > cap:
        activity_mem.pop(next(iter(activity_mem)))
    return rec


def update_activity_mem(
    activity_mem: dict[str, dict],
    umo: str,
    *,
    store: ThoughtHistoryStore | None = None,
    session_key: str = "",
    session_label: str = "",
    sender_label: str = "",
    is_group: bool = False,
    platform_name: str = "",
    last_user_at: float | None = None,
    last_bot_at: float | None = None,
    last_bot_preview: str = "",
    reset_unanswered: bool = False,
    limit: int = ACTIVITY_MEM_LIMIT,
) -> dict:
    """Update and refresh an LRU-bounded in-memory session-activity record."""
    rec = ensure_activity_mem(activity_mem, umo, store=store, limit=limit)
    has_meta = bool(session_key or session_label)
    if session_key:
        rec["session_key"] = session_key
    if session_label:
        rec["session_label"] = session_label
    if sender_label:
        rec["sender_label"] = sender_label
    if platform_name:
        rec["platform_name"] = platform_name
    if has_meta:
        rec["is_group"] = bool(is_group)
    if last_user_at is not None:
        rec["last_user_at"] = float(last_user_at)
    if reset_unanswered:
        rec["proactive_unanswered"] = 0
    if last_bot_at is not None:
        rec["last_bot_at"] = float(last_bot_at)
    if last_bot_preview:
        rec["last_bot_preview"] = last_bot_preview
    return rec


def list_sessions_from_memory(
    last_chain: dict[str, dict],
    limit: int = 100,
) -> dict:
    """Aggregate session summaries and stats from the in-memory chain table."""
    lim = max(1, min(int(limit), 500))
    grouped: dict[str, dict] = {}
    total_records = 0
    total_messages = 0
    saved_calls = 0
    ignore_count = 0
    fallback_count = 0
    wait_records = 0
    total_wait_sum = 0.0
    for seq_idx, (key, chain) in enumerate(last_chain.items(), start=1):
        if not isinstance(chain, dict):
            continue
        total_records += 1
        msgs = chain.get("messages") or []
        thoughts = chain.get("thoughts") or []
        raw_mc = chain.get("merged_count")
        merged_count = int(raw_mc) if raw_mc is not None else len(msgs)
        total_messages += merged_count
        if merged_count > 1:
            saved_calls += merged_count - 1
        action = str(chain.get("final_action") or "reply")
        if action == "ignore":
            ignore_count += 1
        elif action == "fallback":
            fallback_count += 1
        if action not in PROACTIVE_ACTIONS:
            total_wait_sum += float(chain.get("total_wait") or 0.0)
            wait_records += 1

        sess_key = str(chain.get("session_key") or key)
        created_at = float(chain.get("created_at") or 0.0)
        preview = ""
        for t in reversed(thoughts):
            if isinstance(t, dict):
                preview = str(t.get("thought") or t.get("summary") or "").strip()
                if preview:
                    break
        if not preview and msgs:
            preview = str(msgs[0])
        order_key = (created_at, seq_idx)
        existing = grouped.get(sess_key)
        if existing is None:
            grouped[sess_key] = {
                "_order": order_key,
                "session_key": sess_key,
                "session_label": str(chain.get("session_label") or sess_key),
                "is_group": bool(chain.get("is_group")),
                "record_count": 1,
                "last_time": str(chain.get("time") or ""),
                "last_created_at": created_at,
                "last_action": action,
                "preview": " ".join(preview.split())[:80],
            }
        else:
            existing["record_count"] += 1
            if order_key >= existing["_order"]:
                existing["_order"] = order_key
                existing["session_label"] = str(
                    chain.get("session_label") or existing["session_label"] or sess_key
                )
                existing["is_group"] = bool(chain.get("is_group"))
                existing["last_time"] = str(chain.get("time") or "")
                existing["last_created_at"] = created_at
                existing["last_action"] = action
                existing["preview"] = " ".join(preview.split())[:80]

    ordered_sessions = sorted(
        grouped.values(),
        key=lambda item: item["_order"],
        reverse=True,
    )
    sessions = [
        {k: v for k, v in item.items() if k != "_order"}
        for item in ordered_sessions[:lim]
    ]
    avg_wait = round(total_wait_sum / wait_records, 1) if wait_records else 0.0
    return {
        "sessions": sessions,
        "stats": {
            "total_records": total_records,
            "total_messages": total_messages,
            "saved_calls": saved_calls,
            "ignore_count": ignore_count,
            "fallback_count": fallback_count,
            "avg_wait": avg_wait,
        },
    }


def list_records_from_memory(
    last_chain: dict[str, dict],
    *,
    session_key: str = "",
    action: str = "",
    query: str = "",
    limit: int = 50,
    offset: int = 0,
) -> dict:
    """Filter and paginate thought records stored in memory."""
    lim = max(1, min(int(limit), 200))
    off = max(0, int(offset))
    items = []
    q_folded = (query or "").strip().casefold()
    for fallback_id, (key, chain) in enumerate(last_chain.items(), start=1):
        if not isinstance(chain, dict):
            continue
        sess_key = str(chain.get("session_key") or key)
        if session_key and sess_key != session_key:
            continue
        final_action = str(chain.get("final_action") or "reply")
        if action == "proactive":
            if final_action not in PROACTIVE_ACTIONS:
                continue
        elif action in ("reply", "ignore", "fallback", *PROACTIVE_ACTIONS):
            if final_action != action:
                continue
        raw_id = chain.get("id")
        rec_id = (
            raw_id
            if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0
            else fallback_id
        )
        msgs = list(chain.get("messages") or [])
        raw_mc = chain.get("merged_count")
        merged_count = int(raw_mc) if raw_mc is not None else len(msgs)
        record = {
            "id": rec_id,
            "session_key": sess_key,
            "session_label": str(chain.get("session_label") or sess_key),
            "sender_label": str(chain.get("sender_label") or ""),
            "is_group": bool(chain.get("is_group")),
            "created_at": float(chain.get("created_at") or 0.0),
            "time": str(chain.get("time") or ""),
            "messages": msgs,
            "ambient": list(chain.get("ambient") or []),
            "thoughts": list(chain.get("thoughts") or []),
            "final_action": final_action,
            "total_wait": float(chain.get("total_wait") or 0.0),
            "merged_count": merged_count,
        }
        if q_folded and not _record_matches_query(record, q_folded):
            continue
        items.append((record["created_at"], rec_id, fallback_id, record))
    items.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    total = len(items)
    return {
        "records": [t[3] for t in items[off : off + lim]],
        "total": total,
        "limit": lim,
        "offset": off,
    }


def clear_memory_chains(
    last_chain: dict[str, dict],
    session_key: str = "",
) -> int:
    """Clear matching entries (or all entries) from the in-memory chain table."""
    if session_key:
        to_remove = [
            k
            for k, v in last_chain.items()
            if k == session_key
            or (isinstance(v, dict) and v.get("session_key") == session_key)
        ]
        for k in to_remove:
            last_chain.pop(k, None)
        return len(to_remove)
    mem_count = len(last_chain)
    last_chain.clear()
    return mem_count


def snapshot_activities_from_memory(
    activity_mem: dict[str, dict],
    umo: str = "",
    limit: int = 200,
) -> list[dict]:
    """Return defensive copies of in-memory activity rows ordered by recency."""
    target = str(umo or "").strip()
    if target:
        item = activity_mem.get(target)
        return [dict(item)] if item else []
    lim = max(1, min(int(limit), 1000))
    items = [dict(v) for v in activity_mem.values()]
    items.sort(
        key=lambda r: max(
            float(r.get("last_user_at") or 0.0),
            float(r.get("last_bot_at") or 0.0),
        ),
        reverse=True,
    )
    return items[:lim]


__all__ = [
    "DEFAULT_THOUGHT_HISTORY_LIMIT",
    "ACTIVITY_MEM_LIMIT",
    "PROACTIVE_ACTIONS",
    "_record_matches_query",
    "ThoughtHistoryStore",
    "make_empty_activity",
    "ensure_activity_mem",
    "update_activity_mem",
    "list_sessions_from_memory",
    "list_records_from_memory",
    "clear_memory_chains",
    "snapshot_activities_from_memory",
]
