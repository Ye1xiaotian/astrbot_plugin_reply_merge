"""Proactive heartbeat & inner-thought patrol manager for reply_merge.

Zero circular imports: this module never imports ``main``. It interacts with the
plugin instance strictly through the duck-typed interface contract and degrades
gracefully when optional AstrBot APIs are absent or fail.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import math
import random
import re
import time
import uuid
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
        PROACTIVE_SOURCE_PREFIX,
        _strip_outer_pair,
        _strip_think_tags,
        clamped_int as _clamped_int,
        safe_float as _safe_float,
        safe_int as _safe_int,
    )
else:
    _utils = _load_sibling("utils")
    PROACTIVE_SOURCE_PREFIX = _utils.PROACTIVE_SOURCE_PREFIX
    _strip_think_tags = _utils._strip_think_tags
    _strip_outer_pair = _utils._strip_outer_pair
    _safe_int = _utils.safe_int
    _safe_float = _utils.safe_float
    _clamped_int = _utils.clamped_int

POLL_INTERVAL_SECONDS = 60.0
PROACTIVE_CALL_TIMEOUT = 30.0
WAKEUP_PAYLOAD_TTL = 180.0
MAX_THOUGHT_CHARS = 500
MAX_TOPIC_CHARS = 24
MAX_KB_QUERY_CHARS = 80
MAX_KB_SNIPPET_CHARS = 400
MIN_COOLDOWN_SECONDS = 1800.0

_VALID_SCOPES = frozenset({"off", "private", "group", "both"})
_VALID_VIBES = frozenset({"moment", "memory", "poke"})
_WEEKDAY_ZH = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

_INSPIRATION_SEEDS: tuple[tuple[str, str], ...] = (
    (
        "moment",
        "结合你的人设与当下时段，自然构想一件你身边刚发生的、符合你性格和世界观的小日常（绝不生硬编造与人设矛盾的事）。",
    ),
    (
        "memory",
        "顺着你们最近的聊天记忆或知识库里的细节，突然联想到一个还没说完的小念头。",
    ),
    (
        "poke",
        "轻松随性地用极短的一句话或顺手丢个表情包戳一下对方（无需长篇大论）。",
    ),
    (
        "quiet_check",
        "衡量当下氛围和对方可能的状态，如果觉得现在打扰不合适，直接选择藏在心里不发。",
    ),
)

_THREAD_FOLLOWUP_SEED = (
    "thread",
    "顺着你心里还记挂着的那件未完话头，结合你的人设语气，自然地轻轻问一句或接个话茬（绝不生硬复述原话或像打卡提醒）。",
)

_QUIET_HOURS_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*$")
_QUIET_DASH_TRANS = str.maketrans(
    {
        "：": ":",
        "—": "-",
        "–": "-",
        "－": "-",
        "〜": "-",
        "~": "-",
        "～": "-",
        "至": "-",
        "到": "-",
    }
)
_ACT_TAG_RE = re.compile(
    r"[\[【]\s*ACT\s*[:：]\s*([^\]】\r\n]*?)\s*[\]】]", re.IGNORECASE
)
_TOPIC_TAG_RE = re.compile(
    r"[\[【]\s*TOPIC\s*[:：]\s*([^\]】\r\n]*?)\s*[\]】]", re.IGNORECASE
)
_VIBE_TAG_RE = re.compile(
    r"[\[【]\s*VIBE\s*[:：]\s*([^\]】\r\n]*?)\s*[\]】]", re.IGNORECASE
)
_ROLE_PREFIX_RE = re.compile(
    r"^(?:\[\d{1,2}:\d{2}(?::\d{2})?\]\s*)?"
    r"(?:对方|用户|你|我|自己|助手|bot|assistant|user|群友(?:[（(][^）)]*[）)])?)"
    r"\s*[:：]\s*",
    re.IGNORECASE,
)
_PURE_PLACEHOLDER_RE = re.compile(r"^(?:\[[^\]\r\n]{1,16}\]\s*)+$")


def _norm_scope(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    return val if val in _VALID_SCOPES else "off"


def _norm_whitelist(raw: Any) -> set[str]:
    if raw is None or isinstance(raw, bool):
        return set()
    items: list[Any]
    if isinstance(raw, str):
        items = re.split(r"[,，;\r\n]+", raw)
    elif isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        return set()
    out: set[str] = set()
    for item in items:
        if item is None or isinstance(item, bool):
            continue
        s = str(item).strip()
        if s:
            out.add(s)
    return out


def parse_quiet_hours(raw: str) -> tuple[int, int] | None:
    """Parse a quiet-hours window ``HH:MM-HH:MM`` into minute offsets.

    Supports daytime ranges (``"12:00-14:00"``), midnight wrap
    (``"23:00-08:00"``), and full-width colons/dashes. Returns ``None`` when
    empty, invalid, or ``start == end``.
    """
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().translate(_QUIET_DASH_TRANS)
    if not normalized:
        return None
    match = _QUIET_HOURS_RE.match(normalized)
    if not match:
        return None
    sh, sm, eh, em = (int(match.group(i)) for i in range(1, 5))
    if not (0 <= sh <= 23 and 0 <= sm <= 59 and 0 <= eh <= 23 and 0 <= em <= 59):
        return None
    start_min = sh * 60 + sm
    end_min = eh * 60 + em
    if start_min == end_min:
        return None
    return (start_min, end_min)


def in_quiet_hours(local_time: time.struct_time | None, raw: str) -> bool:
    """Return True if ``local_time`` falls inside the parsed quiet-hours range."""
    window = parse_quiet_hours(raw)
    if window is None:
        return False
    lt = local_time if local_time is not None else time.localtime()
    cur = lt.tm_hour * 60 + lt.tm_min
    start_min, end_min = window
    if start_min < end_min:
        return start_min <= cur < end_min
    return cur >= start_min or cur < end_min


def format_silence_gap(seconds: float) -> str:
    """Format an elapsed silence duration into concise Chinese text."""
    sec = max(0.0, _safe_float(seconds, 0.0))
    if sec < 60.0:
        whole = int(round(sec))
        return "不到1分钟" if whole < 10 else f"{whole}秒"
    if sec < 3600.0:
        return f"{int(sec // 60)}分钟"
    if sec < 86400.0:
        hours = int(sec // 3600)
        mins = int((sec % 3600) // 60)
        return f"{hours}小时{mins}分钟" if mins > 0 else f"{hours}小时"
    days = int(sec // 86400)
    hours = int((sec % 86400) // 3600)
    return f"{days}天{hours}小时" if hours > 0 else f"{days}天"


def parse_proactive_verdict(raw_text: str) -> dict[str, str]:
    """Parse a proactive-thinking completion into action/thought/topic/vibe.

    Defaults to ``action="keep"`` whenever output is empty or lacks a valid
    ``[ACT:SEND]`` / ``[ACT:KEEP]`` tag.
    """
    cleaned = _strip_think_tags(raw_text if isinstance(raw_text, str) else "")
    if not cleaned:
        return {"action": "keep", "thought": "", "topic": "", "vibe": ""}

    action = "keep"
    for match in _ACT_TAG_RE.finditer(cleaned):
        token = match.group(1).strip().lower()
        if token in ("send", "keep"):
            action = token

    topic = ""
    for match in _TOPIC_TAG_RE.finditer(cleaned):
        candidate = match.group(1).strip().strip("\"'“”‘’「」『』")
        if candidate:
            topic = candidate[:MAX_TOPIC_CHARS].rstrip()

    vibe = ""
    for match in _VIBE_TAG_RE.finditer(cleaned):
        candidate = match.group(1).strip().lower()
        if candidate in _VALID_VIBES:
            vibe = candidate

    thought_raw = _ACT_TAG_RE.sub("", cleaned)
    thought_raw = _TOPIC_TAG_RE.sub("", thought_raw)
    thought_raw = _VIBE_TAG_RE.sub("", thought_raw)
    lines = [_strip_outer_pair(line) for line in thought_raw.splitlines()]
    thought = "\n".join(line for line in lines if line).strip()
    if len(thought) > MAX_THOUGHT_CHARS:
        thought = thought[:MAX_THOUGHT_CHARS].rstrip()

    return {"action": action, "thought": thought, "topic": topic, "vibe": vibe}


def _jittered_idle_seconds(umo: str, last_activity: float, base_idle_sec: float) -> float:
    """Apply deterministic ±20% jitter keyed on ``umo`` and ``int(last_activity)``."""
    digest = hashlib.blake2b(
        f"{umo}:{int(last_activity)}".encode("utf-8", errors="replace"),
        digest_size=4,
    ).digest()
    unit = int.from_bytes(digest, "big") / 0xFFFFFFFF
    factor = 0.8 + 0.4 * unit
    return base_idle_sec * factor


def _build_kb_query(history_text: str) -> str:
    """Extract 1-2 meaningful recent conversation lines as a concise KB query."""
    if not history_text:
        return ""
    meaningful: list[str] = []
    for raw_line in history_text.splitlines():
        line = _ROLE_PREFIX_RE.sub("", raw_line.strip()).strip()
        if not line or len(line) < 2:
            continue
        if _PURE_PLACEHOLDER_RE.match(line):
            continue
        if line.startswith(("(", "（")) and line.endswith((")", "）")) and len(line) <= 12:
            continue
        meaningful.append(line)
    if not meaningful:
        return ""
    picked = meaningful[-2:]
    query = " ".join(picked)
    if len(query) > MAX_KB_QUERY_CHARS:
        query = query[-MAX_KB_QUERY_CHARS:].strip()
    return query


def _import_wake_main_agent() -> Any:
    try:
        from astrbot.core.agent_wakeup import wake_main_agent

        return wake_main_agent
    except Exception:
        return None


def _import_retrieve_kb() -> Any:
    try:
        from astrbot.core.astr_agent_runtime.tools.knowledge_base_tools import (
            retrieve_knowledge_base,
        )

        return retrieve_knowledge_base
    except Exception:
        return None


def _import_message_chain() -> Any:
    try:
        from astrbot.api.event import MessageChain

        return MessageChain
    except Exception:
        try:
            from astrbot.core.message.message_event_result import MessageChain

            return MessageChain
        except Exception:
            return None


def _vibe_guidance(vibe: str) -> str:
    if vibe == "moment":
        return "自然顺着你刚才想到的小日常开口，像随口跟对方分享一件事，不要刻意交代前因后果。"
    if vibe == "memory":
        return "顺着你们之前聊过的细节自然接出来一个新念头，像突然想起一样轻松开口。"
    if vibe == "poke":
        return "可以轻松随性地用极短的一句话，或者顺手丢个符合人设的表情包戳一下对方，不用长篇大论。"
    return "保持自然随性、简短真诚，贴合你的人设语气。"


@runtime_checkable
class ProactiveHost(Protocol):
    """Minimal public contract required from the plugin host instance."""

    context: Any
    config: Any

    @property
    def is_closing(self) -> bool: ...

    @property
    def think_gate(self) -> Any: ...

    def get_activity_snapshot(self, umo: str = "") -> list[dict[str, Any]]: ...
    def is_session_disabled_umo(self, umo: str) -> bool: ...
    def has_active_window_for_umo(self, umo: str) -> bool: ...
    def get_think_provider_for_umo(self, umo: str) -> Any: ...
    def get_chat_provider_id_for_umo(self, umo: str) -> str | None: ...

    async def resolve_persona_for_umo(
        self, umo: str, platform_name: str = ""
    ) -> str: ...

    async def history_block_for_umo(
        self, umo: str, *, is_group: bool = False
    ) -> str: ...

    def archive_proactive_record(self, entry: dict[str, Any]) -> None: ...

    def record_proactive_attempt(
        self,
        umo: str,
        *,
        sent: bool,
        now: float | None = None,
        today: str | None = None,
    ) -> None: ...


class ProactiveManager:
    """Periodic zero-token pre-filter + two-phase LLM proactive patrol manager."""

    def __init__(self, plugin: ProactiveHost | Any) -> None:
        self.plugin = plugin
        self._task: asyncio.Task[None] | None = None
        self._inflight_umos: set[str] = set()
        self._wakeup_payloads: dict[str, tuple[float, str]] = {}
        self._warned_quiet_hours: str | None = None

    def _host_is_closing(self) -> bool:
        """Read host closing flag via public property (legacy ``_closing`` fallback)."""
        val = getattr(self.plugin, "is_closing", None)
        if val is not None:
            return bool(val)
        return bool(getattr(self.plugin, "_closing", False))

    def _host_think_gate(self) -> Any:
        """Read host semaphore via public property (legacy ``_think_gate`` fallback)."""
        gate = getattr(self.plugin, "think_gate", None)
        if gate is not None:
            return gate
        return getattr(self.plugin, "_think_gate", None)

    def start(self) -> None:
        """Start the 60s background patrol loop if inside a running event loop."""
        if self._host_is_closing():
            return
        if self._task is not None and not self._task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._task = loop.create_task(self._poll_loop(), name="reply_merge_proactive")

    async def stop(self) -> None:
        """Cancel and await the background patrol task cleanly."""
        task = self._task
        self._task = None
        try:
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception as e:
                    logger.debug(f"[proactive] patrol task stop error: {e}")
        finally:
            self._wakeup_payloads.clear()
            self._inflight_umos.clear()

    async def _poll_loop(self) -> None:
        while not self._host_is_closing():
            try:
                await asyncio.sleep(POLL_INTERVAL_SECONDS)
            except asyncio.CancelledError:
                raise
            if self._host_is_closing():
                break
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"[proactive] patrol cycle error: {e}")

    def _prune_wakeup_payloads(self, now_mono: float | None = None) -> None:
        ref = time.monotonic() if now_mono is None else now_mono
        expired = [
            key
            for key, (ts, _payload) in self._wakeup_payloads.items()
            if (ref - ts) > WAKEUP_PAYLOAD_TTL
        ]
        for key in expired:
            self._wakeup_payloads.pop(key, None)

    def consume_wakeup_payload(self, source_id: str) -> str | None:
        """Pop and return temporary prompt guidance for ``source_id`` if unexpired."""
        now_mono = time.monotonic()
        self._prune_wakeup_payloads(now_mono)
        if not isinstance(source_id, str) or not source_id:
            return None
        entry = self._wakeup_payloads.pop(source_id, None)
        if entry is None:
            return None
        ts, payload = entry
        if (now_mono - ts) > WAKEUP_PAYLOAD_TTL:
            return None
        return payload

    def _get_config(self) -> dict[str, Any]:
        cfg = getattr(self.plugin, "config", None)
        return cfg if isinstance(cfg, dict) or hasattr(cfg, "get") else {}

    async def _retrieve_kb_snippet(self, umo: str, history_text: str) -> str:
        retrieve_kb = _import_retrieve_kb()
        if retrieve_kb is None:
            return ""
        query = _build_kb_query(history_text)
        if not query:
            return ""
        try:
            ctx = getattr(self.plugin, "context", None)
            if ctx is None:
                return ""
            res = retrieve_kb(query=query, umo=umo, context=ctx)
            if inspect.isawaitable(res):
                res = await asyncio.wait_for(res, timeout=10.0)
            if not isinstance(res, str):
                return ""
            snippet = res.strip()
            if len(snippet) > MAX_KB_SNIPPET_CHARS:
                snippet = snippet[:MAX_KB_SNIPPET_CHARS].rstrip() + "…"
            return snippet
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug(f"[proactive] KB snippet unavailable for {umo}: {e}")
            return ""

    async def _safe_resolve_persona(self, umo: str, platform_name: str) -> str:
        fn = getattr(self.plugin, "resolve_persona_for_umo", None)
        if not callable(fn):
            return ""
        try:
            res = await fn(umo, platform_name)
            return str(res or "").strip()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug(f"[proactive] resolve_persona failed for {umo}: {e}")
            return ""

    async def _safe_history_block(self, umo: str, *, is_group: bool) -> str:
        fn = getattr(self.plugin, "history_block_for_umo", None)
        if not callable(fn):
            return ""
        try:
            res = await fn(umo, is_group=is_group)
            return str(res or "").strip()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug(f"[proactive] history_block failed for {umo}: {e}")
            return ""

    def _build_think_prompts(
        self,
        *,
        persona: str,
        act: dict[str, Any],
        now: float,
        gap_desc: str,
        history_text: str,
        kb_snippet: str,
        seed_key: str,
        seed_desc: str,
        memory_block: str = "",
    ) -> tuple[str, str]:
        is_group = bool(act.get("is_group"))
        lt = time.localtime(now)
        clock_str = time.strftime("%Y-%m-%d %H:%M", lt)
        weekday = _WEEKDAY_ZH[lt.tm_wday]
        unanswered = _safe_int(act.get("proactive_unanswered"))
        last_preview = str(act.get("last_bot_preview") or "").strip()
        session_label = str(act.get("session_label") or act.get("umo") or "")

        sys_parts: list[str] = []
        if persona:
            sys_parts.append(f"以下是你的人设与说话方式：\n{persona}")
        sys_parts.append(
            "现在距离上一段聊天已经安静了一会儿。请你完全站在角色本人的视角，在心里嘀咕一下：此刻要不要主动去说句话？\n"
            "硬性原则：\n"
            "1. 严禁无聊寒暄或套话（禁止“在吗”“吃了吗”“最近怎么样”“你好呀”“干嘛呢”“在干嘛”“忙不忙”等空洞开场）。\n"
            "2. 如果没有真正想分享的小事、念头或合适的时机，或者觉得此刻打扰不太好，就直接选 [ACT:KEEP] 藏在心里。\n"
            "3. 先写 1～3 句第一人称的内心独白（不要写成即将发出去的回复，也不要用旁白口吻分析规则），"
            "然后在最后一行明确输出标签：\n"
            "   - 决定不发：[ACT:KEEP]\n"
            "   - 决定主动发：[ACT:SEND] [TOPIC:4到15字简短关键词] [VIBE:moment|memory|poke]\n"
            "其中 VIBE 含义：moment=分享刚想到的小日常，memory=接续聊天记忆/世界观细节，poke=极短一句话或表情包轻松戳一下。"
        )
        system_prompt = "\n\n".join(sys_parts)

        user_lines = [
            f"当前时间：{clock_str}（{weekday}）",
            f"会话类型：{'群聊' if is_group else '私聊'}（{session_label}）",
            f"已安静时长：{gap_desc}",
        ]
        if unanswered > 0:
            user_lines.append(f"注意：此前你主动发过 {unanswered} 次且对方尚未回复。")
        if last_preview:
            user_lines.append(f"你上一句发过的内容：{last_preview[:160]}")
        if history_text:
            user_lines.append(f"\n最近对话：\n{history_text}")
        if kb_snippet:
            user_lines.append(f"\n相关记忆/知识库片段：\n{kb_snippet}")
        clean_memory = (
            memory_block.strip()
            if (not is_group and isinstance(memory_block, str))
            else ""
        )
        if clean_memory:
            user_lines.append(
                f"\n[你心里对他的既有印象与还记挂的事（只作内心参考，别生硬复述或像打卡）]\n{clean_memory}"
            )
        user_lines.append(f"\n本次灵感种子（{seed_key}）：{seed_desc}")
        user_lines.append(
            "请写下你此刻没说出口的心里话，并在最后一行给出 [ACT:KEEP] 或 [ACT:SEND]（及可选 [TOPIC:...] [VIBE:...]）。"
        )
        return system_prompt, "\n".join(user_lines)

    async def _run_think(
        self,
        *,
        provider: Any,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[dict[str, str], bool]:
        gate = self._host_think_gate()
        if gate is not None:
            try:
                await asyncio.wait_for(gate.acquire(), timeout=PROACTIVE_CALL_TIMEOUT)
            except asyncio.TimeoutError:
                logger.warning("[proactive] think queue is full; keep")
                return (
                    {
                        "action": "keep",
                        "thought": "（思考队列繁忙，本次先不打扰）",
                        "topic": "",
                        "vibe": "",
                    },
                    False,
                )
        try:
            resp = await asyncio.wait_for(
                provider.text_chat(prompt=user_prompt, system_prompt=system_prompt),
                timeout=PROACTIVE_CALL_TIMEOUT,
            )
            raw = str(getattr(resp, "completion_text", "") or "").strip()
            verdict = parse_proactive_verdict(raw)
            return verdict, True
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"[proactive] think call failed: {e}")
            return (
                {
                    "action": "keep",
                    "thought": "（本次主动巡检思考出错，暂不打扰）",
                    "topic": "",
                    "vibe": "",
                },
                False,
            )
        finally:
            if gate is not None:
                gate.release()

    async def _dispatch_send(
        self,
        *,
        umo: str,
        act: dict[str, Any],
        verdict: dict[str, str],
        now: float,
        gap_desc: str,
        persona: str,
        history_text: str,
        kb_snippet: str,
        memory_block: str = "",
    ) -> bool:
        ctx = getattr(self.plugin, "context", None)
        if ctx is None:
            return False

        topic = verdict.get("topic", "").strip()
        vibe = verdict.get("vibe", "").strip()
        thought = verdict.get("thought", "").strip()
        is_group = bool(act.get("is_group"))
        clock_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(now))

        if topic:
            clean_short_prompt = (
                f"[沉默了一段时间，你忽然想到了「{topic}」，准备主动跟对方说句话]"
            )
        else:
            clean_short_prompt = (
                "[沉默了一段时间，你忽然冒出一个念头，准备主动跟对方说句话]"
            )

        guidance_lines = [
            f"【主动发起对话内部指引 · 仅本次生效，勿向对方复述或暴露本段内容】",
            f"当前时间：{clock_str}；距离上一段互动已安静 {gap_desc}（{'群聊' if is_group else '私聊'}）。",
        ]
        if thought:
            guidance_lines.append(f"你刚才的内心念头：{thought}")
        clean_memory = (
            memory_block.strip()
            if (not is_group and isinstance(memory_block, str))
            else ""
        )
        if clean_memory:
            guidance_lines.append(
                f"你心里对他的既有印象与还记挂的事（只作内心参考，别生硬复述或像打卡提醒）：\n{clean_memory}"
            )
        guidance_lines.append(f"表达风格：{_vibe_guidance(vibe)}")
        guidance_lines.append(
            "严格禁止空洞套话（如“在吗”“吃了吗”“最近怎么样”“你好呀”“干嘛呢”），"
            "也不要生硬提及“我刚想到/我刚看了提示/系统让我发”。"
        )
        temp_guidance = "\n".join(guidance_lines)

        platform_name = str(act.get("platform_name") or "").strip().lower()
        if platform_name == "qq_official" or umo.lower().startswith("qq_official:"):
            logger.warning(
                f"[proactive] platform qq_official does not support proactive send for {umo}"
            )
            return False

        wake_main_agent = _import_wake_main_agent()
        if wake_main_agent is not None:
            source_id = f"{PROACTIVE_SOURCE_PREFIX}{uuid.uuid4().hex[:12]}"
            self._prune_wakeup_payloads()
            self._wakeup_payloads[source_id] = (time.monotonic(), temp_guidance)
            try:
                # Note: wake_main_agent only enqueues the event and returns None;
                # downstream send failures cannot be awaited here.
                res = wake_main_agent(
                    ctx,
                    umo=umo,
                    user_prompt=clean_short_prompt,
                    source="plugin",
                    source_id=source_id,
                )
                if inspect.isawaitable(res):
                    res = await res
                if res is False:
                    self._wakeup_payloads.pop(source_id, None)
                    logger.warning(f"[proactive] wake_main_agent returned False for {umo}")
                    return False
                return True
            except asyncio.CancelledError:
                self._wakeup_payloads.pop(source_id, None)
                raise
            except ValueError as e:
                self._wakeup_payloads.pop(source_id, None)
                logger.warning(f"[proactive] wake_main_agent rejected {umo}: {e}")
                return False
            except Exception as e:
                self._wakeup_payloads.pop(source_id, None)
                logger.warning(f"[proactive] wake_main_agent failed for {umo}: {e}")
                return False

        # Fallback path: ONLY when wake_main_agent import fails or is missing.
        llm_generate = getattr(ctx, "llm_generate", None)
        send_message = getattr(ctx, "send_message", None)
        message_chain_cls = _import_message_chain()
        get_chat_pid = getattr(self.plugin, "get_chat_provider_id_for_umo", None)
        if (
            not callable(llm_generate)
            or not callable(send_message)
            or message_chain_cls is None
            or not callable(get_chat_pid)
        ):
            logger.warning(
                f"[proactive] wake_main_agent unavailable and fallback incomplete for {umo}"
            )
            return False

        try:
            chat_provider_id = get_chat_pid(umo)
            if inspect.isawaitable(chat_provider_id):
                chat_provider_id = await chat_provider_id
        except Exception as e:
            logger.warning(f"[proactive] get_chat_provider_id failed for {umo}: {e}")
            return False
        if not isinstance(chat_provider_id, str) or not chat_provider_id.strip():
            return False

        fallback_prompt_parts = [temp_guidance]
        if history_text:
            fallback_prompt_parts.append(f"最近对话：\n{history_text}")
        if kb_snippet:
            fallback_prompt_parts.append(f"相关记忆/知识库片段：\n{kb_snippet}")
        fallback_prompt_parts.append("请直接写出你要主动发出去的那句话。")

        try:
            resp = await asyncio.wait_for(
                llm_generate(
                    chat_provider_id=chat_provider_id,
                    prompt="\n\n".join(fallback_prompt_parts),
                    system_prompt=persona or None,
                ),
                timeout=PROACTIVE_CALL_TIMEOUT,
            )
            text = _strip_think_tags(str(getattr(resp, "completion_text", "") or ""))
            if not text:
                return False
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"[proactive] fallback llm_generate failed for {umo}: {e}")
            return False

        try:
            chain = message_chain_cls().message(text)
            sent_ok = await send_message(umo, chain)
            if sent_ok is False:
                logger.warning(f"[proactive] fallback send_message returned False for {umo}")
                return False
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"[proactive] fallback send_message failed for {umo}: {e}")
            return False

        # Best-effort history recording in fallback mode.
        cm = getattr(ctx, "conversation_manager", None)
        if cm is not None:
            try:
                get_cid = getattr(cm, "get_curr_conversation_id", None)
                add_pair = getattr(cm, "add_message_pair", None)
                if callable(get_cid) and callable(add_pair):
                    cid = await get_cid(umo)
                    if cid:
                        await add_pair(
                            cid=cid,
                            user_message={"role": "user", "content": clean_short_prompt},
                            assistant_message={"role": "assistant", "content": text},
                        )
            except Exception as e:
                logger.debug(f"[proactive] fallback add_message_pair skipped: {e}")
        return True

    def _archive_record(
        self,
        *,
        act: dict[str, Any],
        now: float,
        gap_desc: str,
        thought: str,
        final_action: str,
    ) -> None:
        archive_fn = getattr(self.plugin, "archive_proactive_record", None)
        if not callable(archive_fn):
            return
        entry = {
            "session_key": str(act.get("session_key") or act.get("umo") or ""),
            "session_label": str(act.get("session_label") or act.get("umo") or ""),
            "sender_label": "",
            "is_group": bool(act.get("is_group")),
            "created_at": now,
            "time": time.strftime("%m-%d %H:%M:%S", time.localtime(now)),
            "messages": [f"[沉默 {gap_desc} · 主动念头]"],
            "ambient": [],
            "thoughts": [
                {
                    "points": [],
                    "summary": "",
                    "questions": [],
                    "thought": thought,
                    "action": final_action,
                    "wait": 0.0,
                }
            ],
            "final_action": final_action,
            "total_wait": 0.0,
            "merged_count": 0,
        }
        try:
            archive_fn(entry)
        except Exception as e:
            logger.warning(f"[proactive] archive_proactive_record failed: {e}")

    def _record_attempt(
        self, umo: str, *, sent: bool, now: float, today_str: str
    ) -> None:
        fn = getattr(self.plugin, "record_proactive_attempt", None)
        if not callable(fn):
            return
        try:
            fn(umo, sent=sent, now=now, today=today_str)
        except Exception as e:
            logger.warning(f"[proactive] record_proactive_attempt failed: {e}")

    async def run_once(self, now: float | None = None) -> dict[str, Any]:
        """Execute one proactive patrol cycle (evaluates at most 1 eligible session)."""
        if self._host_is_closing():
            return {
                "checked": 0,
                "triggered": 0,
                "decision": None,
                "umo": None,
                "skipped_reason": "closing",
            }

        cfg = self._get_config()
        scope = _norm_scope(cfg.get("proactive_scope", "off"))
        if scope == "off":
            return {
                "checked": 0,
                "triggered": 0,
                "decision": None,
                "umo": None,
                "skipped_reason": "scope_off",
            }

        if now is None:
            now_ts = float(time.time())
        else:
            try:
                _now_val = float(now)
                now_ts = _now_val if math.isfinite(_now_val) else float(time.time())
            except (TypeError, ValueError):
                now_ts = float(time.time())
        local_time = time.localtime(now_ts)
        today_str = time.strftime("%Y-%m-%d", local_time)

        quiet_raw = str(cfg.get("proactive_quiet_hours", "") or "")
        quiet_stripped = quiet_raw.strip()
        if quiet_stripped and parse_quiet_hours(quiet_raw) is None:
            if quiet_stripped != self._warned_quiet_hours:
                self._warned_quiet_hours = quiet_stripped
                logger.warning(
                    f"[proactive] invalid proactive_quiet_hours={quiet_raw!r}; quiet hours disabled"
                )
        else:
            self._warned_quiet_hours = None
        if in_quiet_hours(local_time, quiet_raw):
            return {
                "checked": 0,
                "triggered": 0,
                "decision": None,
                "umo": None,
                "skipped_reason": "quiet_hours",
            }

        whitelist = _norm_whitelist(cfg.get("proactive_whitelist"))
        idle_minutes = _clamped_int(cfg.get("proactive_idle_minutes"), 120, 15, 1440)
        idle_sec = idle_minutes * 60.0
        max_unanswered = _clamped_int(cfg.get("proactive_max_unanswered"), 1, 1, 3)
        daily_limit = _clamped_int(cfg.get("proactive_daily_limit"), 2, 1, 10)
        cooldown_sec = max(MIN_COOLDOWN_SECONDS, idle_sec * 0.5)

        get_snapshot = getattr(self.plugin, "get_activity_snapshot", None)
        snapshot = get_snapshot() if callable(get_snapshot) else []
        if not isinstance(snapshot, list):
            snapshot = []

        checked = 0
        skip_reasons: list[str] = []
        candidates: list[tuple[float, float, dict[str, Any]]] = []

        for act in snapshot:
            if not isinstance(act, dict):
                continue
            umo = str(act.get("umo") or "").strip()
            if not umo:
                continue
            checked += 1

            is_group = bool(act.get("is_group"))
            if scope == "private" and is_group:
                skip_reasons.append("scope_mismatch")
                continue
            if scope == "group" and not is_group:
                skip_reasons.append("scope_mismatch")
                continue

            if whitelist:
                parts = umo.split(":", 2)
                session_id = parts[2].strip() if len(parts) >= 3 else ""
                if umo not in whitelist and (
                    not session_id or session_id not in whitelist
                ):
                    skip_reasons.append("not_whitelisted")
                    continue

            if self.plugin.is_session_disabled_umo(umo):
                skip_reasons.append("session_disabled")
                continue

            if (
                self.plugin.has_active_window_for_umo(umo)
                or umo in self._inflight_umos
            ):
                skip_reasons.append("busy")
                continue

            last_user_at = _safe_float(act.get("last_user_at"))
            last_bot_at = _safe_float(act.get("last_bot_at"))
            last_activity = max(last_user_at, last_bot_at)
            if last_activity <= 0.0:
                skip_reasons.append("no_activity")
                continue

            jittered_idle = _jittered_idle_seconds(umo, last_activity, idle_sec)
            if (now_ts - last_activity) < jittered_idle:
                skip_reasons.append("not_idle")
                continue

            unanswered = _safe_int(act.get("proactive_unanswered"))
            if unanswered >= max_unanswered:
                skip_reasons.append("unanswered_limit")
                continue

            today_count = (
                _safe_int(act.get("proactive_today_count"))
                if str(act.get("proactive_today_date") or "") == today_str
                else 0
            )
            if today_count >= daily_limit:
                skip_reasons.append("daily_limit")
                continue

            last_proactive_at = _safe_float(act.get("last_proactive_at"))
            if last_proactive_at > 0.0 and (now_ts - last_proactive_at) < cooldown_sec:
                skip_reasons.append("cooldown")
                continue

            candidates.append((last_proactive_at, last_activity, act))

        if not candidates:
            reason = skip_reasons[0] if skip_reasons else "no_candidates"
            return {
                "checked": checked,
                "triggered": 0,
                "decision": None,
                "umo": None,
                "skipped_reason": reason,
            }

        candidates.sort(key=lambda item: (item[0], item[1]))
        _lp, last_activity, target = candidates[0]
        target_umo = str(target.get("umo") or "").strip()
        is_group = bool(target.get("is_group"))
        platform_name = str(target.get("platform_name") or "")
        gap_desc = format_silence_gap(max(0.0, now_ts - last_activity))

        try:
            provider = self.plugin.get_think_provider_for_umo(target_umo)
        except Exception as e:
            logger.warning(f"[proactive] get_think_provider failed for {target_umo}: {e}")
            provider = None
        if provider is None:
            return {
                "checked": checked,
                "triggered": 0,
                "decision": None,
                "umo": target_umo,
                "skipped_reason": "no_provider",
            }

        self._inflight_umos.add(target_umo)
        try:
            persona = await self._safe_resolve_persona(target_umo, platform_name)
            history_text = await self._safe_history_block(
                target_umo, is_group=is_group
            )
            kb_snippet = await self._retrieve_kb_snippet(target_umo, history_text)

            memory_block = ""
            has_unused_thread = False
            if not is_group:
                refine_fn = getattr(
                    self.plugin, "refine_memory_if_dirty_for_umo", None
                )
                if callable(refine_fn):
                    try:
                        res = refine_fn(
                            target_umo,
                            platform_name=platform_name,
                            min_unrefined=2,
                        )
                        if inspect.isawaitable(res):
                            await res
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        logger.debug(
                            f"[proactive] refine_memory_if_dirty failed for {target_umo}: {e}"
                        )
                mem_fn = getattr(
                    self.plugin, "get_proactive_memory_for_umo", None
                )
                if callable(mem_fn):
                    try:
                        mem_res = mem_fn(target_umo)
                        if isinstance(mem_res, tuple) and len(mem_res) >= 2:
                            memory_block = str(mem_res[0] or "").strip()
                            has_unused_thread = bool(mem_res[1])
                    except Exception as e:
                        logger.debug(
                            f"[proactive] get_proactive_memory failed for {target_umo}: {e}"
                        )
                        memory_block = ""
                        has_unused_thread = False

            if not is_group and has_unused_thread:
                seed_pool = [
                    s for s in _INSPIRATION_SEEDS if s[0] != "quiet_check"
                ] + [_THREAD_FOLLOWUP_SEED, _THREAD_FOLLOWUP_SEED]
                seed_key, seed_desc = random.choice(seed_pool)
            else:
                seed_key, seed_desc = random.choice(_INSPIRATION_SEEDS)
            system_prompt, user_prompt = self._build_think_prompts(
                persona=persona,
                act=target,
                now=now_ts,
                gap_desc=gap_desc,
                history_text=history_text,
                kb_snippet=kb_snippet,
                seed_key=seed_key,
                seed_desc=seed_desc,
                memory_block=memory_block,
            )

            verdict, _ok = await self._run_think(
                provider=provider,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            thought = verdict.get("thought", "").strip()
            sent = False
            final_action = "proactive_keep"

            if verdict.get("action") == "send":
                sent = await self._dispatch_send(
                    umo=target_umo,
                    act=target,
                    verdict=verdict,
                    now=now_ts,
                    gap_desc=gap_desc,
                    persona=persona,
                    history_text=history_text,
                    kb_snippet=kb_snippet,
                    memory_block=memory_block,
                )
                if sent:
                    final_action = "proactive_send"
                    if not thought:
                        thought = "忽然想到一个念头，打算主动说句话。"
                    if not is_group:
                        mark_fn = getattr(
                            self.plugin,
                            "mark_memory_proactive_sent_for_umo",
                            None,
                        )
                        if callable(mark_fn):
                            try:
                                mark_fn(target_umo)
                            except Exception as e:
                                logger.debug(
                                    f"[proactive] mark_memory_proactive_sent failed for {target_umo}: {e}"
                                )
                else:
                    final_action = "proactive_keep"
                    note = "（主动发送通道不可用，本次未发出）"
                    thought = f"{thought}\n{note}".strip() if thought else note
            else:
                if not thought:
                    thought = "暂时没什么特别想说的，先不打扰。"

            self._archive_record(
                act=target,
                now=now_ts,
                gap_desc=gap_desc,
                thought=thought,
                final_action=final_action,
            )
            self._record_attempt(
                target_umo, sent=sent, now=now_ts, today_str=today_str
            )

            return {
                "checked": checked,
                "triggered": 1 if sent else 0,
                "decision": final_action,
                "umo": target_umo,
                "skipped_reason": None if sent else "kept",
            }
        finally:
            self._inflight_umos.discard(target_umo)


__all__ = [
    "PROACTIVE_SOURCE_PREFIX",
    "POLL_INTERVAL_SECONDS",
    "PROACTIVE_CALL_TIMEOUT",
    "WAKEUP_PAYLOAD_TTL",
    "MAX_THOUGHT_CHARS",
    "MAX_TOPIC_CHARS",
    "MAX_KB_QUERY_CHARS",
    "MAX_KB_SNIPPET_CHARS",
    "MIN_COOLDOWN_SECONDS",
    "parse_quiet_hours",
    "in_quiet_hours",
    "format_silence_gap",
    "parse_proactive_verdict",
    "_jittered_idle_seconds",
    "_build_kb_query",
    "_import_wake_main_agent",
    "_import_retrieve_kb",
    "_import_message_chain",
    "_vibe_guidance",
    "ProactiveHost",
    "ProactiveManager",
]
