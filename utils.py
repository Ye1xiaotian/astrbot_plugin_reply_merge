"""Shared leaf primitives and AstrBot protocol predicates for reply_merge."""

from __future__ import annotations

import math
import re

from astrbot.api import logger

try:
    from astrbot.api.platform import MessageType
except ImportError:
    try:
        from astrbot.core.platform.message_type import MessageType
    except ImportError:
        MessageType = None

PROACTIVE_SOURCE_PREFIX: str = "reply_merge_proactive:"
EXEMPT_HANDLER_FILTER_NAMES: frozenset[str] = frozenset(
    {
        "CommandFilter",
        "CommandGroupFilter",
        "RegexFilter",
        "UIActionFilter",
        "ButtonActionFilter",
    }
)
# Reasoning blocks emitted by thinking models (e.g. DeepSeek/Qwen) that must be
# stripped before extracting either human monologues or structured JSON.
_THINK_TAG_TOKEN_RE = re.compile(r"</?think(?:\s[^>]*)?>", re.IGNORECASE)
_WRAPPER_PAIRS = (("(", ")"), ("（", "）"), ("[", "]"), ("【", "】"), ("*", "*"))


def _clean_utf8(val: object) -> str:
    """Sanitize lone UTF-16 surrogates so UTF-8 / SQLite writes never raise."""
    if val is None:
        return ""
    return str(val).encode("utf-8", errors="replace").decode("utf-8")


def _strip_think_tags(raw: str) -> str:
    """Strip paired, nested, unclosed, and stray <think> tags in O(N) time."""
    text = raw or ""
    parts: list[str] = []
    depth = 0
    pos = 0
    for match in _THINK_TAG_TOKEN_RE.finditer(text):
        if depth == 0:
            parts.append(text[pos : match.start()])
        if text[match.start() + 1] == "/":
            if depth > 0:
                depth -= 1
        else:
            depth += 1
        pos = match.end()
    if depth == 0:
        parts.append(text[pos:])
    return "".join(parts).strip()


def _strip_outer_pair(line: str) -> str:
    """Strip one balanced outer wrapper pair (e.g. '(...)' or '（...）') from a line."""
    s = line.strip()
    while len(s) >= 2:
        stripped = False
        for left, right in _WRAPPER_PAIRS:
            if not (s.startswith(left) and s.endswith(right)):
                continue
            inner = s[len(left) : -len(right)]
            if left == right:
                if left not in inner:
                    s = inner.strip()
                    stripped = True
                    break
            else:
                depth = 0
                balanced = True
                for ch in inner:
                    if ch == left:
                        depth += 1
                    elif ch == right:
                        depth -= 1
                        if depth < 0:
                            balanced = False
                            break
                if balanced and depth == 0:
                    s = inner.strip()
                    stripped = True
                    break
        if not stripped:
            break
    return s


def escape_framing(text: str, *, escape_angle: bool = True) -> str:
    """Escape delimiter tokens so untrusted text cannot break prompt framing."""
    out = str(text or "").replace("[", "［").replace("]", "］")
    if escape_angle:
        out = out.replace("<<", "《").replace(">>", "》")
    return out


def sanitize_inline(text: str, limit: int, *, escape_angle: bool = True) -> str:
    """Flatten text to one bounded, framing-safe inline string."""
    lim = max(0, int(limit))
    return escape_framing(
        " ".join(str(text or "").split())[:lim].strip(),
        escape_angle=escape_angle,
    )


def _sanitize_preview(text: str, limit: int = 60) -> str:
    """Flatten text into one safe line for framing prompts."""
    cleaned = " ".join(str(text or "").split())
    cleaned = cleaned.replace("[", "［").replace("]", "］")
    return cleaned[:limit].strip()


def _format_elapsed_zh(seconds: float) -> str:
    """Format an elapsed duration in seconds into natural Chinese."""
    if isinstance(seconds, bool):
        return ""
    try:
        raw = float(seconds)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(raw):
        return ""
    sec = max(0.0, raw)
    if sec < 3570:
        return f"约 {max(1, int(round(sec / 60)))} 分钟"
    if sec < 86400:
        total_min = int(round(sec / 60))
        h, m = divmod(total_min, 60)
        if h >= 24:
            return "隔了 1 天"
        if h >= 8:
            return f"大半天（约 {h} 小时）"
        if m >= 5:
            return f"{h} 小时 {m} 分"
        return f"约 {h} 小时"
    return f"隔了 {int(sec // 86400)} 天"


def safe_int(raw: object, default: int = 0) -> int:
    """Parse an integer while rejecting bool, None, NaN, and Infinity."""
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, int):
        return raw
    try:
        if isinstance(raw, float):
            if not math.isfinite(raw):
                return default
            return int(raw)
        s = str(raw).strip()
        if not s:
            return default
        try:
            return int(s)
        except ValueError:
            fval = float(s)
            if not math.isfinite(fval):
                return default
            return int(fval)
    except (TypeError, ValueError, OverflowError):
        return default


def safe_float(raw: object, default: float = 0.0) -> float:
    """Parse a finite float while rejecting bool, None, NaN, and Infinity."""
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
        if not math.isfinite(val):
            return default
        return val
    except (TypeError, ValueError, OverflowError):
        return default


def clamped_int(raw: object, default: int, lo: int, hi: int) -> int:
    """Parse an integer and clamp it inclusively to ``[lo, hi]``."""
    val = safe_int(raw, default)
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def clamped_float(raw: object, default: float, lo: float, hi: float) -> float:
    """Parse a finite float and clamp it inclusively to ``[lo, hi]``."""
    val = safe_float(raw, default)
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _safe_event_str_attr(event: object, attr: str) -> str:
    """Safely read and strip a string-like attribute from ``event``."""
    try:
        val = getattr(event, attr, "")
        if val is None:
            return ""
        return str(val).strip()
    except Exception:
        return ""


def _is_private_chat(event: object, default: bool = False) -> bool:
    """Safely call ``event.is_private_chat()`` without letting broken adapters crash."""
    if event is None:
        return default
    fn = getattr(event, "is_private_chat", None)
    if not callable(fn):
        return default
    try:
        return bool(fn())
    except Exception as e:
        logger.warning(
            f"[merge] cannot tell the chat type ({e}); assuming {'private' if default else 'group'}"
        )
        return default


def _is_own_proactive_wakeup(event: object) -> bool:
    """Return True when ``event`` is a proactive wakeup emitted by this plugin."""
    if event is None:
        return False
    if _safe_event_str_attr(event, "event_kind") != "agent_wakeup":
        return False
    if _safe_event_str_attr(event, "source") != "plugin":
        return False
    source_id = _safe_event_str_attr(event, "source_id")
    return bool(source_id and source_id.startswith(PROACTIVE_SOURCE_PREFIX))


def _is_agent_wakeup(event: object) -> bool:
    """Return True when ``event`` is any programmatic AstrBot agent wakeup.

    Matches AstrBot 4.30+ ``AgentWakeupEvent`` (``cron``, ``background_task``,
    ``plugin``, and native subagent delivery) and ``_subagent_wakeup`` markers
    on wrapped/legacy events without requiring a hard import of
    ``AgentWakeupEvent``.
    """
    if event is None:
        return False
    if _safe_event_str_attr(event, "event_kind") == "agent_wakeup":
        return True
    get_extra = getattr(event, "get_extra", None)
    if callable(get_extra):
        try:
            if get_extra("_subagent_wakeup") is not None:
                return True
        except Exception:
            pass
    return False


def is_ui_or_button_interaction(event: object) -> bool:
    """Return True when ``event`` carries a UI view or button interaction."""
    if event is None:
        return False
    get_ui = getattr(event, "get_ui_interaction", None)
    if callable(get_ui):
        try:
            if get_ui() is not None:
                return True
        except Exception:
            pass
    is_btn = getattr(event, "is_button_interaction", None)
    if callable(is_btn):
        try:
            if bool(is_btn()):
                return True
        except Exception:
            pass
    return False


def is_non_chat_event(event: object) -> bool:
    """Return True for wakeups, UI/button actions, or OTHER_MESSAGE events."""
    if event is None:
        return True
    if _is_agent_wakeup(event) or is_ui_or_button_interaction(event):
        return True
    if MessageType is not None:
        get_type = getattr(event, "get_message_type", None)
        if callable(get_type):
            try:
                if get_type() == MessageType.OTHER_MESSAGE:
                    return True
            except Exception:
                pass
    return False


def is_plugin_provider_request(event: object, req: object = None) -> bool:
    """Return True when a request was explicitly yielded by a sibling plugin."""
    if req is not None:
        try:
            if getattr(req, "_plugin_id", None) is not None:
                return True
        except Exception:
            pass
        if event is not None:
            get_extra = getattr(event, "get_extra", None)
            if callable(get_extra):
                try:
                    extra = get_extra("provider_request")
                    if (
                        extra is not None
                        and getattr(extra, "_plugin_id", None) is not None
                    ):
                        return True
                except Exception:
                    pass
        return False
    if event is not None:
        get_extra = getattr(event, "get_extra", None)
        if callable(get_extra):
            try:
                if get_extra("provider_request") is not None:
                    return True
            except Exception:
                pass
    return False


def has_exempt_activated_handler(event: object) -> bool:
    """Return True if any activated handler carries an exempt filter type."""
    if event is None:
        return False
    get_extra = getattr(event, "get_extra", None)
    if not callable(get_extra):
        return False
    try:
        handlers = get_extra("activated_handlers") or ()
    except Exception:
        return False
    for handler in handlers:
        try:
            filters = getattr(handler, "event_filters", ()) or ()
            if any(type(f).__name__ in EXEMPT_HANDLER_FILTER_NAMES for f in filters):
                return True
        except Exception:
            continue
    return False


def is_event_handled_by_sibling(event: object) -> bool:
    """Return True when a sibling handler already consumed or replied to ``event``.

    Passive non-sending observers leave all five signals untouched and return False.
    """
    if event is None:
        return False
    is_stopped = getattr(event, "is_stopped", None)
    if callable(is_stopped):
        try:
            if is_stopped():
                return True
        except Exception:
            pass
    get_result = getattr(event, "get_result", None)
    if callable(get_result):
        try:
            if get_result() is not None:
                return True
        except Exception:
            pass
    try:
        if bool(getattr(event, "_has_send_oper", False)):
            return True
    except Exception:
        pass
    try:
        if bool(getattr(event, "call_llm", False)):
            return True
    except Exception:
        pass
    return is_plugin_provider_request(event)


def is_session_waiter_active(event: object) -> bool:
    """Return True if an active AstrBot ``SessionWaiter`` owns ``event``."""
    if event is None or is_ui_or_button_interaction(event):
        return False
    try:
        from astrbot.core.utils.session_waiter import FILTERS, USER_SESSIONS

        if not USER_SESSIONS:
            return False
        for session_filter in tuple(FILTERS):
            try:
                sess = USER_SESSIONS.get(session_filter.filter(event))
                if sess is None:
                    continue
                controller = getattr(sess, "session_controller", None)
                future = getattr(controller, "future", None)
                if future is not None and not future.done():
                    return True
            except Exception:
                continue
    except Exception:
        return False
    return False


__all__ = [
    "PROACTIVE_SOURCE_PREFIX",
    "EXEMPT_HANDLER_FILTER_NAMES",
    "_THINK_TAG_TOKEN_RE",
    "_WRAPPER_PAIRS",
    "_clean_utf8",
    "_strip_think_tags",
    "_strip_outer_pair",
    "escape_framing",
    "sanitize_inline",
    "_sanitize_preview",
    "_format_elapsed_zh",
    "safe_int",
    "safe_float",
    "clamped_int",
    "clamped_float",
    "_safe_event_str_attr",
    "_is_private_chat",
    "_is_own_proactive_wakeup",
    "_is_agent_wakeup",
    "is_ui_or_button_interaction",
    "is_non_chat_event",
    "is_plugin_provider_request",
    "has_exempt_activated_handler",
    "is_event_handled_by_sibling",
    "is_session_waiter_active",
]
