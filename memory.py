"""Private-chat subjective interaction memory manager for reply_merge.

Layer 1 module: depends strictly on ``utils`` and communicates with the host
plugin exclusively through the public ``MemoryHost`` protocol.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import re
import time
from typing import Any, Protocol, runtime_checkable

from astrbot.api import logger


def _load_sibling(name: str):
    import importlib.util
    from pathlib import Path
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
    from .utils import (
        _clean_utf8,
        _strip_think_tags,
        clamped_int,
        escape_framing,
        sanitize_inline,
    )
else:
    _utils = _load_sibling("utils")
    _clean_utf8 = _utils._clean_utf8
    _strip_think_tags = _utils._strip_think_tags
    clamped_int = _utils.clamped_int
    escape_framing = _utils.escape_framing
    sanitize_inline = _utils.sanitize_inline

THREAD_TTL_SECONDS = 7 * 86400.0
MAX_IMPRESSIONS = 5
MAX_IMPRESSION_CHARS = 48
MAX_THREADS = 2
MAX_THREAD_CHARS = 52
MAX_PENDING_TURNS = 12
TURN_SNIPPET_CHARS = 120
REFINE_CALL_TIMEOUT = 30.0
REFINE_ERROR_COOLDOWN = 300.0
DEFAULT_REFINE_TURNS = 6
VALID_MEMORY_MODES = frozenset({"off", "think_only", "full"})

_MEM_STORE_LIMIT = 100
_MAX_MEMORY_BLOCK_BODY_CHARS = 240
_MAX_PERSONA_CHARS = 600
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_GROUP_MARKER = ":GroupMessage:"
_FRIEND_MARKER = ":FriendMessage:"


def _is_group_key(key_or_umo: str) -> bool:
    return _GROUP_MARKER in str(key_or_umo or "")


def _normalize_text(text: str) -> str:
    return " ".join(str(text or "").split()).casefold()


def _collapse_clip(text: object, limit: int) -> str:
    if text is None or isinstance(text, bool):
        return ""
    lim = max(0, int(limit))
    return _clean_utf8(" ".join(str(text).split())[:lim].strip())


def _short_item_id(prefix: str, text: str) -> str:
    norm = _normalize_text(text)
    digest = hashlib.blake2b(norm.encode("utf-8"), digest_size=3).hexdigest()
    return f"{prefix}_{digest}"


def _extract_json_dict(raw_text: str) -> dict[str, Any] | None:
    cleaned = _strip_think_tags(str(raw_text or ""))
    if not cleaned:
        return None

    candidates: list[str] = [cleaned]
    for match in _FENCE_RE.finditer(cleaned):
        inner = match.group(1).strip()
        if inner:
            candidates.append(inner)

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except (ValueError, TypeError):
            pass

    decoder = json.JSONDecoder()
    fallback: dict[str, Any] | None = None
    for cand in candidates:
        idx = cand.find("{")
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(cand, idx)
            except (ValueError, TypeError):
                obj = None
            if isinstance(obj, dict):
                if "impressions" in obj or "threads" in obj:
                    return obj
                if fallback is None:
                    fallback = obj
            idx = cand.find("{", idx + 1)
    return fallback


def resolve_private_umo(key_or_umo: str) -> str:
    """Normalize a private-chat UMO or return empty string for group/blank keys."""
    raw = str(key_or_umo or "").strip()
    if not raw or _GROUP_MARKER in raw:
        return ""
    if _FRIEND_MARKER not in raw:
        return raw
    prefix, tail = raw.split(_FRIEND_MARKER, 1)
    if not tail:
        return raw
    # Exact duplicated half: e.g. ``default:FriendMessage:123:123`` or
    # Matrix ``matrix:FriendMessage:@a:m.org:@a:m.org``.
    if len(tail) % 2 == 1:
        mid = len(tail) // 2
        if tail[mid] == ":":
            left = tail[:mid]
            right = tail[mid + 1 :]
            if left and left == right:
                return f"{prefix}{_FRIEND_MARKER}{left}"
    # Two simple non-colon segments ``sid:uid`` (guard Matrix ``@user:server``).
    parts = tail.split(":")
    if (
        len(parts) == 2
        and parts[0]
        and parts[1]
        and not parts[0].startswith("@")
    ):
        return f"{prefix}{_FRIEND_MARKER}{parts[0]}"
    return raw


def parse_refinement_output(
    raw_text: str,
    *,
    now: float | None = None,
    prev_threads: list[dict] | None = None,
) -> tuple[list[dict], list[dict]] | None:
    """Parse LLM refinement JSON into bounded impressions and active threads."""
    data = _extract_json_dict(raw_text)
    if not isinstance(data, dict):
        return None

    has_imp = "impressions" in data
    has_thd = "threads" in data
    imp_raw = data.get("impressions")
    thd_raw = data.get("threads")
    if not isinstance(imp_raw, list) and not isinstance(thd_raw, list):
        return None
    if has_imp and imp_raw is not None and not isinstance(imp_raw, list):
        return None
    if has_thd and thd_raw is not None and not isinstance(thd_raw, list):
        return None

    now_ts = time.time() if now is None else float(now)

    prev_map: dict[str, tuple[float, int]] = {}
    for prev in prev_threads or ():
        if not isinstance(prev, dict):
            continue
        p_text = _collapse_clip(prev.get("text"), MAX_THREAD_CHARS)
        p_key = _normalize_text(p_text)
        if not p_key:
            continue
        try:
            created = float(prev.get("created_at") or now_ts)
            if not math.isfinite(created):
                created = now_ts
        except (TypeError, ValueError):
            created = now_ts
        try:
            used = max(0, int(prev.get("proactive_used") or 0))
        except (TypeError, ValueError):
            used = 0
        prev_map[p_key] = (created, used)
        raw_norm = _normalize_text(str(prev.get("text") or ""))
        if raw_norm and raw_norm not in prev_map:
            prev_map[raw_norm] = (created, used)

    impressions: list[dict] = []
    seen_imp: set[str] = set()
    for entry in (imp_raw if isinstance(imp_raw, list) else ()):
        if not isinstance(entry, str):
            continue
        text = _collapse_clip(entry, MAX_IMPRESSION_CHARS)
        key = _normalize_text(text)
        if not key or key in seen_imp:
            continue
        seen_imp.add(key)
        impressions.append(
            {
                "id": _short_item_id("imp", text),
                "text": text,
                "updated_at": now_ts,
            }
        )
        if len(impressions) >= MAX_IMPRESSIONS:
            break

    threads: list[dict] = []
    seen_thd: set[str] = set()
    for entry in (thd_raw if isinstance(thd_raw, list) else ()):
        if not isinstance(entry, str):
            continue
        text = _collapse_clip(entry, MAX_THREAD_CHARS)
        key = _normalize_text(text)
        if not key or key in seen_thd:
            continue
        seen_thd.add(key)
        prev_meta = prev_map.get(key)
        if prev_meta is not None:
            created_at, proactive_used = prev_meta
        else:
            created_at, proactive_used = now_ts, 0
        if (now_ts - created_at) > THREAD_TTL_SECONDS:
            continue
        threads.append(
            {
                "id": _short_item_id("thd", text),
                "text": text,
                "created_at": created_at,
                "proactive_used": proactive_used,
            }
        )
        if len(threads) >= MAX_THREADS:
            break

    return impressions, threads


def _clone_dict_list(raw: Any) -> list[dict]:
    if not isinstance(raw, list):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)]


def _clone_record(raw: dict) -> dict:
    return {
        "umo": str(raw.get("umo") or ""),
        "session_key": str(raw.get("session_key") or ""),
        "session_label": str(raw.get("session_label") or ""),
        "impressions": _clone_dict_list(raw.get("impressions")),
        "threads": _clone_dict_list(raw.get("threads")),
        "pending_turns": _clone_dict_list(raw.get("pending_turns")),
        "unrefined_count": max(0, int(raw.get("unrefined_count") or 0)),
        "updated_at": float(raw.get("updated_at") or 0.0),
    }


def _prune_threads_list(
    threads: list[dict],
    now_ts: float,
    *,
    with_days_left: bool = False,
) -> list[dict]:
    active: list[dict] = []
    for raw in threads:
        if not isinstance(raw, dict):
            continue
        text = _collapse_clip(raw.get("text"), MAX_THREAD_CHARS)
        if not text:
            continue
        try:
            created_at = float(raw.get("created_at") or 0.0)
            if not math.isfinite(created_at) or created_at <= 0.0:
                created_at = now_ts
        except (TypeError, ValueError):
            created_at = now_ts
        age = now_ts - created_at
        if age > THREAD_TTL_SECONDS:
            continue
        try:
            proactive_used = max(0, int(raw.get("proactive_used") or 0))
        except (TypeError, ValueError):
            proactive_used = 0
        item: dict[str, Any] = {
            "id": str(raw.get("id") or _short_item_id("thd", text)),
            "text": text,
            "created_at": created_at,
            "proactive_used": proactive_used,
        }
        if with_days_left:
            remaining = max(0.0, THREAD_TTL_SECONDS - max(0.0, age))
            item["days_left"] = max(1, math.ceil(remaining / 86400.0))
        active.append(item)
    return active


def _clean_impressions_list(impressions: list[dict]) -> list[dict]:
    out: list[dict] = []
    for raw in impressions:
        if not isinstance(raw, dict):
            continue
        text = _collapse_clip(raw.get("text"), MAX_IMPRESSION_CHARS)
        if not text:
            continue
        try:
            updated_at = float(raw.get("updated_at") or 0.0)
            if not math.isfinite(updated_at):
                updated_at = 0.0
        except (TypeError, ValueError):
            updated_at = 0.0
        out.append(
            {
                "id": str(raw.get("id") or _short_item_id("imp", text)),
                "text": text,
                "updated_at": updated_at,
            }
        )
    return out


def _build_refine_prompts(
    *,
    persona: str,
    impressions: list[dict],
    threads: list[dict],
    pending_turns: list[dict],
) -> tuple[str, str]:
    system_prompt = (
        "你正在用第一人称整理你心里对这位私聊对象的私人小本本。"
        "你不是在做百科建档，也不是在写冷冰冰的用户画像。"
        "只记录真正影响相处感的关系印象、互动习惯、共同梗，以及对方提到但还没聊完的小话头。\n"
        "严格要求：\n"
        "1. 结合你的人设视角用自然简短的中文第一人称来记，每条都要短小克制。\n"
        f"2. impressions 最多 {MAX_IMPRESSIONS} 条，每条不超过 {MAX_IMPRESSION_CHARS} 字；不要写身份百科、客套话，不要把对方在玩笑或你的内心吐槽里说的话当字面事实。\n"
        f"3. threads 最多 {MAX_THREADS} 条，每条不超过 {MAX_THREAD_CHARS} 字；如果旧的未完话头在最近对话里已经聊完、回应过或失去时效，必须直接丢弃。\n"
        "4. 只输出严格合法的 JSON 对象，不要包含任何解释、前后缀或 Markdown：\n"
        '{"impressions": ["..."], "threads": ["..."]}'
    )

    sections: list[str] = []
    if persona:
        clipped_persona = escape_framing(persona[:_MAX_PERSONA_CHARS].strip())
        sections.append(f"【你的人设】\n{clipped_persona}")

    imp_lines = [
        f"- {sanitize_inline(item['text'], MAX_IMPRESSION_CHARS)}"
        for item in impressions
        if item.get("text")
    ]
    sections.append(
        "【你心里对他的既有印象】\n" + ("\n".join(imp_lines) if imp_lines else "（暂无）")
    )

    thd_lines = [
        f"- {sanitize_inline(item['text'], MAX_THREAD_CHARS)}"
        for item in threads
        if item.get("text")
    ]
    sections.append(
        "【旧的未完话头】\n" + ("\n".join(thd_lines) if thd_lines else "（暂无）")
    )

    turn_lines: list[str] = []
    for idx, turn in enumerate(pending_turns, start=1):
        u_txt = sanitize_inline(turn.get("user", ""), TURN_SNIPPET_CHARS) or "（空）"
        t_txt = sanitize_inline(turn.get("thought", ""), TURN_SNIPPET_CHARS) or "（无）"
        b_txt = sanitize_inline(turn.get("bot", ""), TURN_SNIPPET_CHARS) or "（无）"
        turn_lines.append(
            f"{idx}. 对方原话：{u_txt}\n"
            f"   你当时的内心OS：{t_txt}\n"
            f"   你的回复：{b_txt}"
        )
    sections.append("【待整理的最近私聊片段】\n" + "\n".join(turn_lines))
    sections.append('请输出更新后的 JSON：{"impressions": [...], "threads": [...]}')
    return system_prompt, "\n\n".join(sections)


def _format_body_bounded(impressions: list[dict], threads: list[dict]) -> str:
    sections: list[str] = []
    if impressions:
        lines = [
            f"- {sanitize_inline(item['text'], MAX_IMPRESSION_CHARS)}"
            for item in impressions[:MAX_IMPRESSIONS]
            if item.get("text")
        ]
        if lines:
            sections.append("你心里对他的既有印象：\n" + "\n".join(lines))
    if threads:
        lines = [
            f"- {sanitize_inline(item['text'], MAX_THREAD_CHARS)}"
            for item in threads[:MAX_THREADS]
            if item.get("text")
        ]
        if lines:
            sections.append("你心里还记挂的未完话头：\n" + "\n".join(lines))
    body = "\n".join(sections).strip()
    if len(body) <= _MAX_MEMORY_BLOCK_BODY_CHARS:
        return body
    # Trim cleanly by character budget while preserving line boundaries when possible.
    clipped = body[: _MAX_MEMORY_BLOCK_BODY_CHARS - 1].rstrip()
    return f"{clipped}…"


@runtime_checkable
class MemoryHost(Protocol):
    """Public host contract consumed by ``InteractionMemoryManager``."""

    context: Any
    config: Any

    @property
    def is_closing(self) -> bool: ...

    @property
    def think_gate(self) -> Any: ...

    @property
    def history_store_for_memory(self) -> Any: ...

    def resolve_private_umo_and_session(self, key_or_umo: str) -> tuple[str, str, str]: ...

    def get_think_provider_for_umo(self, umo: str) -> Any: ...

    async def resolve_persona_for_umo(self, umo: str, platform_name: str = "") -> str: ...


class InteractionMemoryManager:
    """Manage private-chat subjective impressions and short-lived open threads."""

    def __init__(self, host: MemoryHost | Any) -> None:
        self.host = host
        self._mem_store: dict[str, dict] = {}
        self._tasks: set[asyncio.Task[Any]] = set()
        self._refining: set[str] = set()
        self._cooldown: dict[str, float] = {}
        self._generation: dict[str, int] = {}

    def _get_config_value(self, key: str, default: Any = None) -> Any:
        cfg = getattr(self.host, "config", None)
        if cfg is None:
            return default
        getter = getattr(cfg, "get", None)
        if callable(getter):
            try:
                return getter(key, default)
            except Exception:
                return default
        return getattr(cfg, key, default)

    def _host_is_closing(self) -> bool:
        try:
            return bool(getattr(self.host, "is_closing", False))
        except Exception:
            return False

    def _host_think_gate(self) -> Any:
        try:
            return getattr(self.host, "think_gate", None)
        except Exception:
            return None

    def _get_store(self) -> Any:
        try:
            return getattr(self.host, "history_store_for_memory", None)
        except Exception:
            return None

    def mode(self) -> str:
        raw = str(self._get_config_value("memory_mode", "think_only") or "").strip().lower()
        return raw if raw in VALID_MEMORY_MODES else "think_only"

    def enabled(self) -> bool:
        return self.mode() != "off"

    def refine_turns_threshold(self) -> int:
        return clamped_int(
            self._get_config_value("memory_refine_turns", DEFAULT_REFINE_TURNS),
            DEFAULT_REFINE_TURNS,
            3,
            20,
        )

    def _resolve_target(self, key_or_umo: str) -> tuple[str, str, str]:
        raw = str(key_or_umo or "").strip()
        if not raw or _is_group_key(raw):
            return "", "", ""
        resolver = getattr(self.host, "resolve_private_umo_and_session", None)
        umo = ""
        sess_key = ""
        sess_label = ""
        if callable(resolver):
            try:
                result = resolver(raw)
                if isinstance(result, tuple) and len(result) >= 3:
                    umo = str(result[0] or "").strip()
                    sess_key = str(result[1] or "").strip()
                    sess_label = str(result[2] or "").strip()
            except Exception as exc:
                logger.warning(f"[memory] resolve_private_umo_and_session failed: {exc}")
        if not umo:
            umo = resolve_private_umo(raw)
        else:
            umo = resolve_private_umo(umo)
        if not umo:
            return "", "", ""
        return umo, sess_key, sess_label

    def _put_mem(self, record: dict) -> None:
        umo = str(record.get("umo") or "").strip()
        if not umo:
            return
        self._mem_store.pop(umo, None)
        self._mem_store[umo] = _clone_record(record)
        while len(self._mem_store) > _MEM_STORE_LIMIT:
            self._mem_store.pop(next(iter(self._mem_store)))

    def _find_mem(self, key_or_umo: str) -> dict | None:
        target = str(key_or_umo or "").strip()
        if not target:
            return None
        direct = self._mem_store.get(target)
        if direct is not None:
            return _clone_record(direct)
        best: dict | None = None
        for rec in self._mem_store.values():
            if rec.get("session_key") and rec.get("session_key") == target:
                if best is None or float(rec.get("updated_at") or 0.0) >= float(
                    best.get("updated_at") or 0.0
                ):
                    best = rec
        return _clone_record(best) if best is not None else None

    def _load_record(
        self,
        key_or_umo: str,
        *,
        resolved_umo: str = "",
        resolved_session_key: str = "",
    ) -> dict | None:
        candidates: list[str] = []
        for cand in (resolved_umo, str(key_or_umo or "").strip(), resolved_session_key):
            if cand and cand not in candidates:
                candidates.append(cand)
        store = self._get_store()
        if store is not None:
            for cand in candidates:
                try:
                    row = store.get_interaction_memory(cand)
                except Exception as exc:
                    logger.warning(f"[memory] store read failed: {exc}")
                    row = None
                if isinstance(row, dict):
                    return _clone_record(row)
            return None
        for cand in candidates:
            rec = self._find_mem(cand)
            if rec is not None:
                return rec
        return None

    def _save_record(self, record: dict) -> None:
        umo = resolve_private_umo(str(record.get("umo") or ""))
        if not umo:
            return
        clean_rec = _clone_record(record)
        clean_rec["umo"] = umo
        store = self._get_store()
        if store is not None:
            try:
                store.upsert_interaction_memory(clean_rec)
            except Exception as exc:
                logger.warning(f"[memory] store write failed: {exc}")
        else:
            self._put_mem(clean_rec)

    def _bump_generation(self, *keys: str) -> None:
        for key in keys:
            k = str(key or "").strip()
            if k:
                self._generation[k] = self._generation.get(k, 0) + 1

    def _empty_notebook(self, *, enabled_override: bool | None = None) -> dict[str, Any]:
        return {
            "enabled": self.enabled() if enabled_override is None else bool(enabled_override),
            "mode": self.mode(),
            "refine_turns": self.refine_turns_threshold(),
            "umo": "",
            "session_key": "",
            "session_label": "",
            "impressions": [],
            "threads": [],
            "unrefined_count": 0,
            "updated_at": 0.0,
        }

    def record_private_turn(
        self,
        *,
        umo: str,
        session_key: str = "",
        session_label: str = "",
        platform_name: str = "",
        user_text: str,
        thought_text: str,
        bot_text: str,
        now: float | None = None,
    ) -> bool:
        """Append a private-chat turn snippet and trigger refinement at threshold."""
        if not self.enabled():
            return False
        raw_umo = str(umo or "").strip()
        if not raw_umo or _is_group_key(raw_umo):
            return False
        target_umo = resolve_private_umo(raw_umo)
        if not target_umo:
            return False

        now_ts = time.time() if now is None else float(now)
        resolved_umo, resolved_sk, resolved_label = self._resolve_target(raw_umo)
        if resolved_umo:
            target_umo = resolved_umo
        sess_key = _clean_utf8(str(session_key or resolved_sk or "").strip())
        sess_label = _clean_utf8(str(session_label or resolved_label or "").strip())

        existing = self._load_record(
            raw_umo,
            resolved_umo=target_umo,
            resolved_session_key=sess_key,
        )
        if existing is None:
            record = {
                "umo": target_umo,
                "session_key": sess_key,
                "session_label": sess_label,
                "impressions": [],
                "threads": [],
                "pending_turns": [],
                "unrefined_count": 0,
                "updated_at": now_ts,
            }
        else:
            record = existing
            if sess_key:
                record["session_key"] = sess_key
            if sess_label:
                record["session_label"] = sess_label

        turn = {
            "t": now_ts,
            "user": _collapse_clip(user_text, TURN_SNIPPET_CHARS),
            "thought": _collapse_clip(thought_text, TURN_SNIPPET_CHARS),
            "bot": _collapse_clip(bot_text, TURN_SNIPPET_CHARS),
        }
        pending = list(record.get("pending_turns") or [])
        pending.append(turn)
        if len(pending) > MAX_PENDING_TURNS:
            pending = pending[-MAX_PENDING_TURNS:]
        record["pending_turns"] = pending
        record["unrefined_count"] = max(0, int(record.get("unrefined_count") or 0)) + 1
        record["updated_at"] = now_ts
        self._save_record(record)

        if record["unrefined_count"] >= self.refine_turns_threshold():
            self.schedule_refine(target_umo, platform_name)
        return True

    def schedule_refine(
        self,
        umo: str,
        platform_name: str = "",
    ) -> asyncio.Task[Any] | None:
        """Schedule a background refinement task when running inside an event loop."""
        if self._host_is_closing() or not self.enabled():
            return None
        target_umo = resolve_private_umo(str(umo or ""))
        if not target_umo or target_umo in self._refining:
            return None
        last_err = self._cooldown.get(target_umo, 0.0)
        if last_err and (time.time() - last_err) < REFINE_ERROR_COOLDOWN:
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        task = loop.create_task(
            self.refine_now(target_umo, platform_name=platform_name)
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def refine_now(
        self,
        umo: str,
        *,
        platform_name: str = "",
        min_unrefined: int = 1,
    ) -> bool:
        """Refine pending private-chat turns into subjective impressions and threads."""
        if not self.enabled() or self._host_is_closing():
            return False
        target_umo = resolve_private_umo(str(umo or ""))
        if not target_umo or target_umo in self._refining:
            return False
        now_ts = time.time()
        last_err = self._cooldown.get(target_umo, 0.0)
        if last_err and (now_ts - last_err) < REFINE_ERROR_COOLDOWN:
            return False

        resolved_umo, resolved_sk, resolved_label = self._resolve_target(target_umo)
        if resolved_umo:
            target_umo = resolved_umo

        record = self._load_record(
            umo,
            resolved_umo=target_umo,
            resolved_session_key=resolved_sk,
        )
        if record is None:
            return False
        prev_unrefined = max(0, int(record.get("unrefined_count") or 0))
        if prev_unrefined < max(1, int(min_unrefined)):
            return False
        pending_snapshot = list(record.get("pending_turns") or [])
        if not pending_snapshot:
            return False

        get_provider = getattr(self.host, "get_think_provider_for_umo", None)
        provider = None
        if callable(get_provider):
            try:
                provider = get_provider(target_umo)
            except Exception as exc:
                logger.warning(f"[memory] provider lookup failed: {exc}")
                provider = None
        if provider is None:
            return False

        prev_impressions = _clean_impressions_list(record.get("impressions") or [])
        prev_threads = _prune_threads_list(record.get("threads") or [], now_ts)
        gen_before = self._generation.get(target_umo, 0)
        raw_key_gen_before = self._generation.get(str(umo or "").strip(), 0)

        self._refining.add(target_umo)
        try:
            persona = ""
            resolve_persona = getattr(self.host, "resolve_persona_for_umo", None)
            if callable(resolve_persona):
                try:
                    p_val = resolve_persona(target_umo, platform_name)
                    if inspect.isawaitable(p_val):
                        p_val = await asyncio.wait_for(p_val, timeout=10.0)
                    persona = str(p_val or "").strip()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(f"[memory] persona resolution failed: {exc}")

            system_prompt, user_prompt = _build_refine_prompts(
                persona=persona,
                impressions=prev_impressions,
                threads=prev_threads,
                pending_turns=pending_snapshot,
            )

            gate = self._host_think_gate()
            acquired = False
            if gate is not None:
                try:
                    await asyncio.wait_for(gate.acquire(), timeout=REFINE_CALL_TIMEOUT)
                    acquired = True
                except asyncio.TimeoutError:
                    logger.warning("[memory] think queue busy; deferring refinement")
                    self._cooldown[target_umo] = time.time()
                    return False

            try:
                resp = await asyncio.wait_for(
                    provider.text_chat(prompt=user_prompt, system_prompt=system_prompt),
                    timeout=REFINE_CALL_TIMEOUT,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"[memory] refine call failed: {exc}")
                self._cooldown[target_umo] = time.time()
                return False
            finally:
                if acquired and gate is not None:
                    gate.release()

            raw_out = str(getattr(resp, "completion_text", "") or "").strip()
            finish_ts = time.time()
            parsed = parse_refinement_output(
                raw_out,
                now=finish_ts,
                prev_threads=prev_threads,
            )
            if parsed is None:
                logger.warning("[memory] refine output was not valid JSON; cooling down")
                self._cooldown[target_umo] = finish_ts
                return False

            # Respect concurrent delete/clear while the LLM call was in flight.
            if (
                self._generation.get(target_umo, 0) != gen_before
                or self._generation.get(str(umo or "").strip(), 0) != raw_key_gen_before
            ):
                return False

            new_impressions, new_threads = parsed
            latest = self._load_record(
                target_umo,
                resolved_umo=target_umo,
                resolved_session_key=resolved_sk,
            )
            if latest is None:
                latest = record

            latest_unrefined = max(0, int(latest.get("unrefined_count") or 0))
            delta_unrefined = max(0, latest_unrefined - prev_unrefined)
            latest_pending = list(latest.get("pending_turns") or [])
            if delta_unrefined > 0 and latest_pending:
                kept_pending = latest_pending[-delta_unrefined:]
            else:
                kept_pending = []

            updated = {
                "umo": target_umo,
                "session_key": latest.get("session_key") or resolved_sk or "",
                "session_label": latest.get("session_label") or resolved_label or "",
                "impressions": new_impressions,
                "threads": new_threads,
                "pending_turns": kept_pending,
                "unrefined_count": delta_unrefined,
                "updated_at": finish_ts,
            }
            self._save_record(updated)
            self._cooldown.pop(target_umo, None)
            return True
        finally:
            self._refining.discard(target_umo)

    def get_notebook(
        self,
        key_or_umo: str,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Return the pruned private-chat memory notebook for ``key_or_umo``."""
        raw = str(key_or_umo or "").strip()
        if not raw or _is_group_key(raw):
            return self._empty_notebook(enabled_override=False)

        now_ts = time.time() if now is None else float(now)
        resolved_umo, resolved_sk, resolved_label = self._resolve_target(raw)
        record = self._load_record(
            raw,
            resolved_umo=resolved_umo,
            resolved_session_key=resolved_sk,
        )
        if record is None:
            nb = self._empty_notebook()
            nb["umo"] = resolved_umo
            nb["session_key"] = resolved_sk
            nb["session_label"] = resolved_label
            return nb

        impressions = _clean_impressions_list(record.get("impressions") or [])
        threads = _prune_threads_list(
            record.get("threads") or [],
            now_ts,
            with_days_left=True,
        )
        return {
            "enabled": self.enabled(),
            "mode": self.mode(),
            "refine_turns": self.refine_turns_threshold(),
            "umo": str(record.get("umo") or resolved_umo),
            "session_key": str(record.get("session_key") or resolved_sk),
            "session_label": str(record.get("session_label") or resolved_label),
            "impressions": impressions,
            "threads": threads,
            "unrefined_count": max(0, int(record.get("unrefined_count") or 0)),
            "updated_at": float(record.get("updated_at") or 0.0),
        }

    def delete_item(
        self,
        key_or_umo: str,
        item_id: str = "",
        *,
        clear_all: bool = False,
    ) -> dict[str, Any]:
        """Delete one impression/thread by ID or clear the private notebook."""
        raw = str(key_or_umo or "").strip()
        if not raw or _is_group_key(raw):
            return {"deleted": 0, "notebook": self.get_notebook(raw)}

        resolved_umo, resolved_sk, _ = self._resolve_target(raw)
        self._bump_generation(raw, resolved_umo, resolved_sk)

        deleted = 0
        store = self._get_store()
        db_found = False
        if store is not None:
            for cand in (resolved_umo, raw, resolved_sk):
                if not cand:
                    continue
                try:
                    res = store.delete_interaction_memory_item(
                        cand,
                        item_id,
                        clear_all=clear_all,
                    )
                except Exception as exc:
                    logger.warning(f"[memory] store delete failed: {exc}")
                    res = {"deleted": 0, "found": False}
                if isinstance(res, dict) and res.get("found"):
                    deleted = int(res.get("deleted") or 0)
                    db_found = True
                    break

        mem_deleted = 0
        target_id = str(item_id or "").strip()
        mem_target: dict | None = None
        for exact_key in (resolved_umo, raw):
            if exact_key and exact_key in self._mem_store:
                mem_target = self._mem_store[exact_key]
                break
        if mem_target is None:
            best_ts = -1.0
            for rec in self._mem_store.values():
                if rec.get("session_key") and rec.get("session_key") in (raw, resolved_sk):
                    r_ts = float(rec.get("updated_at") or 0.0)
                    if mem_target is None or r_ts >= best_ts:
                        mem_target = rec
                        best_ts = r_ts
        if mem_target is not None:
            impressions = list(mem_target.get("impressions") or [])
            threads = list(mem_target.get("threads") or [])
            if clear_all:
                mem_deleted = len(impressions) + len(threads)
                mem_target["impressions"] = []
                mem_target["threads"] = []
                mem_target["pending_turns"] = []
                mem_target["unrefined_count"] = 0
                mem_target["updated_at"] = time.time()
            elif target_id:
                new_imp = [
                    it
                    for it in impressions
                    if not (isinstance(it, dict) and str(it.get("id") or "") == target_id)
                ]
                new_thd = [
                    it
                    for it in threads
                    if not (isinstance(it, dict) and str(it.get("id") or "") == target_id)
                ]
                diff = (len(impressions) - len(new_imp)) + (len(threads) - len(new_thd))
                if diff > 0:
                    mem_deleted = diff
                    mem_target["impressions"] = new_imp
                    mem_target["threads"] = new_thd
                    mem_target["updated_at"] = time.time()

        if not db_found:
            deleted = mem_deleted
        return {"deleted": deleted, "notebook": self.get_notebook(raw)}

    def format_memory_block(
        self,
        key_or_umo: str,
        *,
        for_reply: bool = False,
        nonce: str = "",
        now: float | None = None,
    ) -> str:
        """Render a compact first-person memory prompt block for private chats."""
        if not self.enabled():
            return ""
        raw = str(key_or_umo or "").strip()
        if not raw or _is_group_key(raw):
            return ""

        nb = self.get_notebook(raw, now=now)
        impressions = nb.get("impressions") or []
        threads = nb.get("threads") or []
        if not impressions and not threads:
            return ""
        body = _format_body_bounded(impressions, threads)
        if not body:
            return ""
        if not for_reply:
            return body
        safe_nonce = re.sub(r"[^A-Za-z0-9_-]", "", str(nonce or "")) or "0"
        return (
            f"[reply_merge:memory:{safe_nonce}]\n"
            f"（以下是你心里的私人记忆，自然体会即可，切勿原文复述或暴露这段标记）\n"
            f"{body}\n"
            f"[/reply_merge:memory:{safe_nonce}]"
        )

    def has_unused_active_thread(
        self,
        key_or_umo: str,
        *,
        now: float | None = None,
    ) -> bool:
        """Return True if at least one active private thread is unused for proactive."""
        if not self.enabled():
            return False
        raw = str(key_or_umo or "").strip()
        if not raw or _is_group_key(raw):
            return False
        nb = self.get_notebook(raw, now=now)
        return any(
            int(item.get("proactive_used") or 0) == 0
            for item in (nb.get("threads") or [])
        )

    def mark_threads_proactive_used(
        self,
        key_or_umo: str,
        *,
        now: float | None = None,
    ) -> None:
        """Mark all active unused threads for ``key_or_umo`` as used proactively."""
        raw = str(key_or_umo or "").strip()
        if not raw or _is_group_key(raw) or not self.enabled():
            return
        now_ts = time.time() if now is None else float(now)
        resolved_umo, resolved_sk, _ = self._resolve_target(raw)
        record = self._load_record(
            raw,
            resolved_umo=resolved_umo,
            resolved_session_key=resolved_sk,
        )
        if record is None:
            return
        active = _prune_threads_list(record.get("threads") or [], now_ts)
        changed = False
        for item in active:
            if int(item.get("proactive_used") or 0) == 0:
                item["proactive_used"] = 1
                changed = True
        if changed:
            record["threads"] = active
            record["updated_at"] = now_ts
            self._save_record(record)

    async def stop(self) -> None:
        """Cancel and await background refinement tasks cleanly."""
        pending = [task for task in list(self._tasks) if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()
        self._refining.clear()
        self._cooldown.clear()

    def export_bridge(self) -> dict[str, Any]:
        """Expose a lightweight read-only/callback bridge for sister-plugin extraction."""
        return {
            "version": 1,
            "get_notebook": self.get_notebook,
            "format_memory_block": self.format_memory_block,
            "has_unused_active_thread": self.has_unused_active_thread,
            "delete_item": self.delete_item,
        }


__all__ = [
    "THREAD_TTL_SECONDS",
    "MAX_IMPRESSIONS",
    "MAX_IMPRESSION_CHARS",
    "MAX_THREADS",
    "MAX_THREAD_CHARS",
    "MAX_PENDING_TURNS",
    "TURN_SNIPPET_CHARS",
    "REFINE_CALL_TIMEOUT",
    "REFINE_ERROR_COOLDOWN",
    "DEFAULT_REFINE_TURNS",
    "VALID_MEMORY_MODES",
    "resolve_private_umo",
    "parse_refinement_output",
    "MemoryHost",
    "InteractionMemoryManager",
]
