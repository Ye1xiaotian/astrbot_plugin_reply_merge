"""Sliding merge window state, verdict parsing, and thought-command matching."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass

from astrbot.api.event import AstrMessageEvent
from astrbot.api.message_components import File, Forward, Record, Video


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
    from .utils import _strip_outer_pair, _strip_think_tags, sanitize_inline
else:
    _utils = _load_sibling("utils")
    _strip_outer_pair = _utils._strip_outer_pair
    _strip_think_tags = _utils._strip_think_tags
    sanitize_inline = _utils.sanitize_inline

# Trailing machine-readable decision of a human-monologue reply.
_DECISION_MARKER = re.compile(
    r"<<\s*(reply|wait|ignore)(?:\s+([^\s>]{1,12}))?\s*>>", re.IGNORECASE
)
# Bounds for read-only group ambient interjections recorded while a window waits.
AMBIENT_LIMIT = 8
AMBIENT_CHARS = 120
# Recent human-voice thought passes injected into the final reply so emotional
# shifts across a multi-message burst reach the persona without bloating prompt.
THINK_INJECT_TURNS = 3
# Human-feel pause used when the verdict action is "reply" AND the
# per-message min_wait floor has already passed; it only avoids an
# instant bot-like answer.
THINK_REPLY_PAUSE = 2.0

DEFAULT_THOUGHT_CMD_TRIGGER = "思维链,thoughts,思考链"
_SYMBOL_PREFIXES = ("/", "!", "！", "#", "$", "~", ".", "。")

# Follow-up components we cannot forward to the merged request; only a
# placeholder line is folded into the buffer so the persona model (and the
# thought layer) knows they were sent instead of silently dropping them.
ATTACHMENT_LABELS: dict[type, str] = {
    Record: "语音消息",
    Video: "视频",
    File: "文件",
    Forward: "合并转发消息",
}


def merge_key(event: AstrMessageEvent) -> str:
    """Build the debounce key: one merge window per user per session.

    Args:
        event: Incoming message event.

    Returns:
        The key combining the unified message origin and the sender id.
    """
    return f"{event.unified_msg_origin}:{event.get_sender_id()}"


@dataclass
class Verdict:
    """One parsed inner-thought pass.

    Attributes:
        points: Per-message understanding, one short line per message
            (structured voice only).
        summary: Overall first-person judgment of intent and completeness
            (structured voice only).
        questions: Information still missing from the user, may be empty
            (structured voice only).
        action: "reply" or "wait" from the model; "fallback" marks a pass
            whose call/parse failed and whose wait is a random draw.
        wait: Model-requested quiet seconds; for fallback passes this is
            the random quiet that was actually used.
        thought: The monologue itself when the human voice is used; empty
            for structured passes, which are rendered from points/summary.
    """

    points: list[str]
    summary: str
    questions: list[str]
    action: str
    wait: float
    thought: str = ""


def format_thought(verdict: Verdict) -> str:
    """Render one thought for the chain, the injection and show_thoughts.

    Args:
        verdict: The parsed thought to render.

    Returns:
        The monologue itself for human-voice passes, or the compact
        point/summary block for structured passes; "" for fallback passes.
    """
    if verdict.thought:
        return verdict.thought.strip()
    lines = [f"- {p}" for p in verdict.points]
    if verdict.summary:
        lines.append(f"总体判断：{verdict.summary}")
    if verdict.questions:
        lines.append("未解决：" + "；".join(verdict.questions))
    return "\n".join(lines)


def format_thought_trajectory(
    thoughts: list[Verdict], max_entries: int = THINK_INJECT_TURNS
) -> str:
    """Render the thought progression to inject into the final reply.

    For human-voice passes, keeps up to ``max_entries`` recent distinct inner
    monologues in chronological order so emotional shifts across a burst reach
    the reply without anchoring it to a single draft sentence. For structured
    passes (which already summarize the whole burst), returns only the latest.

    Args:
        thoughts: All verdicts recorded in the window, including fallbacks.
        max_entries: Maximum number of recent human-voice turns to include.

    Returns:
        Formatted thought text for injection, or "" when no usable pass exists.
    """
    usable = [
        (verdict, text)
        for verdict in thoughts
        if (text := format_thought(verdict))
    ]
    if not usable:
        return ""
    if not usable[-1][0].thought:
        return usable[-1][1]
    human_texts: list[str] = []
    for verdict, text in usable:
        if not verdict.thought:
            continue
        if human_texts and human_texts[-1] == text:
            continue
        human_texts.append(text)
    recent = human_texts[-max(1, max_entries) :]
    if len(recent) == 1:
        return recent[0]
    return "\n".join(text if i == 0 else f"→ {text}" for i, text in enumerate(recent))


def _normalize_human_thought(text: str) -> str:
    """Remove accidental outer parentheses/brackets/asterisks around thought lines."""
    lines = [_strip_outer_pair(line) for line in (text or "").splitlines()]
    return "\n".join(line for line in lines if line).strip()


def parse_verdict(
    raw: str,
    human: bool,
    random_wait: float,
    *,
    reply_pause: float = THINK_REPLY_PAUSE,
) -> tuple[str, list[str], str, list[str], str, float] | None:
    """Parse one thinking-model reply into its parts.

    Args:
        raw: Completion text returned by the thinking model.
        human: Whether the human-monologue prompt produced this reply. Human
            replies are free text plus a trailing <<reply>> / <<wait N>> /
            <<ignore>> marker; structured replies are the legacy JSON object.
        random_wait: Quiet period used when a human reply carries prose but
            no readable decision marker.
        reply_pause: Default pause used when a reply/ignore verdict omits or
            carries an invalid wait duration.

    Returns:
        (thought, points, summary, questions, action, wait), or None when
        nothing usable can be parsed.
    """
    raw = _strip_think_tags(raw)
    loaded = None
    start, end = raw.find("{"), raw.rfind("}")
    if 0 <= start < end:
        try:
            candidate = json.loads(raw[start : end + 1])
        except (ValueError, TypeError):
            candidate = None
        if isinstance(candidate, dict):
            loaded = candidate

    if human:
        matches = list(_DECISION_MARKER.finditer(raw))
        marker = matches[-1] if matches else None
        if marker is not None:
            # The marker closes the reply, so anything after it is noise
            # (a stray period, a repeated marker); keep the monologue only and
            # strip any stray earlier markers from the prose as well.
            thought = _DECISION_MARKER.sub("", raw[: marker.start()]).strip()
            action = marker.group(1).lower()
            try:
                wait = float(marker.group(2) or 0)
            except ValueError:
                wait = 0.0
        elif loaded is not None and "thought" in loaded:
            # Some models answer the human prompt with JSON out of habit.
            thought = str(loaded.get("thought") or "").strip()
            action = str(loaded.get("action") or "").strip().lower()
            try:
                wait = float(loaded.get("wait"))
            except (TypeError, ValueError):
                wait = 0.0
        else:
            # No marker and no thought field. A model that ignored the voice
            # prompt but still answered with the legacy schema is folded into
            # one short line so the chain and injection keep working; any
            # other reply is treated as plain prose.
            if loaded is not None and ("points" in loaded or "summary" in loaded):
                summary = str(loaded.get("summary") or "").strip()
                raw_points = loaded.get("points") or []
                if isinstance(raw_points, str):
                    raw_points = [raw_points]
                parts = [str(p).strip() for p in raw_points if str(p).strip()]
                thought = "；".join(parts + ([summary] if summary else []))
                action = str(loaded.get("action") or "").strip().lower()
                try:
                    wait = float(loaded.get("wait"))
                except (TypeError, ValueError):
                    wait = 0.0
            else:
                thought = _normalize_human_thought(raw.strip())
                if not thought or len(thought) > 2000:
                    return None
                return thought, [], "", [], "wait", random_wait

        thought = _normalize_human_thought(thought)
        if not thought or len(thought) > 2000:
            return None
        if action in ("reply", "ignore"):
            if not (0 < wait < 3600):
                wait = reply_pause
        elif action == "wait":
            if not (0 < wait < 3600):
                wait = random_wait
        else:
            return thought, [], "", [], "wait", random_wait
        return thought, [], "", [], action, wait

    if loaded is None:
        return None
    raw_points = loaded.get("points")
    if raw_points is None:
        points: list[str] = []
    elif isinstance(raw_points, str):
        p_text = raw_points.strip()
        points = [p_text] if p_text else []
    elif isinstance(raw_points, list):
        if any(not isinstance(p, str) for p in raw_points):
            return None
        points = [p.strip() for p in raw_points if p.strip()]
    else:
        return None

    raw_summary = loaded.get("summary")
    if raw_summary is None:
        summary = ""
    elif isinstance(raw_summary, str):
        summary = raw_summary.strip()
    else:
        return None

    raw_questions = loaded.get("questions")
    if raw_questions is None:
        questions: list[str] = []
    elif isinstance(raw_questions, str):
        q_text = raw_questions.strip()
        questions = [q_text] if q_text else []
    elif isinstance(raw_questions, list):
        if any(not isinstance(q, str) for q in raw_questions):
            return None
        questions = [q.strip() for q in raw_questions if q.strip()]
    else:
        return None

    if not points and not summary and not questions:
        return None
    if len(points) > 30 or len(questions) > 30:
        return None
    if len("\n".join([*points, summary, *questions])) > 2000:
        return None
    action = str(loaded.get("action", "wait")).strip().lower()
    if action not in ("reply", "wait", "ignore"):
        action = "wait"
    raw_wait = loaded.get("wait")
    if isinstance(raw_wait, bool):
        wait = 0.0
    else:
        try:
            wait = float(raw_wait)
        except (TypeError, ValueError):
            wait = 0.0
    # json.loads accepts NaN/Infinity; reject absurd values so the deadline
    # stays a sane finite number. A missing wait is fatal only when the model
    # actually wants us to keep waiting.
    if wait != wait or not (0 < wait < 3600):
        if action not in ("reply", "ignore"):
            return None
        wait = reply_pause
    return "", points, summary, questions, action, wait


@dataclass
class BufferedMessage:
    """One message with its arrival order, rendered text and attached images.

    Attributes:
        order: Platform arrival key, with an observation counter as tie breaker.
        lines: Rendered text and attachment placeholders belonging to this message.
        images: Image references belonging to the same message.
    """

    order: tuple[int, int, int]
    lines: list[str]
    images: list[str]


class MergeWindow:
    """Buffered state of one open sliding window."""

    def __init__(
        self,
        quiet_seconds: float,
        max_window: float,
        first_message: str = "",
        leader_order: tuple[int, int, int] = (0, 0, 0),
        leader_images: list[str] | None = None,
        store_key: str = "",
    ) -> None:
        """Create a window whose first quiet period is already running.

        Args:
            quiet_seconds: Initial fallback quiet period in seconds.
            max_window: Total window lifetime before the final reading grace.
            first_message: The leader's text or attachment outline.
            leader_order: Arrival key used to restore actual sending order.
            leader_images: Images already attached to the leader's host request.
            store_key: Canonical WebUI film-roll session key for live snapshots.
        """
        self.first_message = first_message
        self.leader_order = leader_order
        self.leader_images = list(leader_images or [])
        self.store_key = store_key
        self.buffer: list[BufferedMessage] = []
        self.earlier: list[BufferedMessage] = []
        # Read-only group interjections from other members while this window is
        # open: (arrival_order, speaker, text). Never moved by take_messages().
        self.ambient: list[tuple[tuple[int, int, int], str, str]] = []
        self.rescued = False
        self.unseen = 0
        self.close_reason = ""
        self.thoughts: list[Verdict] = []
        self.waits: list[float] = []
        # Track references rather than offsets: late arrivals can sort before
        # images already sent to a thought pass.
        self.think_images_seen: set[str] = set()
        # Track message arrival keys already read by a successful thought pass,
        # so follow-up passes place prior thoughts before brand-new messages.
        self.think_messages_seen: set[tuple[int, int, int]] = set()
        self.context_block: str | None = None
        self.prior_mood: str | None = None
        self.time_hint: str | None = None
        now = time.monotonic()
        self.started_at = now
        self.last_activity = now
        self.hard_cap = now + max(1.0, max_window)
        self.deadline = min(self.hard_cap, now + quiet_seconds)
        self.nonce = uuid.uuid4().hex[:8]
        self.wakeup = asyncio.Event()
        self.wakeup.set()

    def donate(
        self,
        order: tuple[int, int, int],
        text: str,
        images: list[str],
        extras: list[str],
    ) -> None:
        """Keep a follow-up's text and images together and wake the leader.

        Args:
            order: Arrival key used to restore sending order.
            text: Plain text or attachment outline, empty for image-only input.
            images: Image URLs or file paths belonging to this message.
            extras: Labels for unsupported attachments.
        """
        lines = [f"- {text}"] if text else []
        if images and not text:
            lines.append("- [图片/表情包]")
        lines.extend(f"- [{label}]" for label in extras)
        if lines:
            self.buffer.append(BufferedMessage(order, lines, list(images)))
            self.unseen += 1
        self.last_activity = time.monotonic()
        self.wakeup.set()

    def add_ambient(
        self, order: tuple[int, int, int], speaker: str, text: str
    ) -> None:
        """Record a read-only interjection from another group member.

        Never alters unseen counts, last_activity, or wakeup so side chatter
        cannot extend this user's debounce window or trigger extra passes.
        """
        cleaned = sanitize_inline(text or "", AMBIENT_CHARS)
        if not cleaned:
            return
        safe_speaker = sanitize_inline(speaker or "", 20)
        self.ambient.append((order, safe_speaker, cleaned))
        self.ambient.sort(key=lambda item: item[0])
        if len(self.ambient) > AMBIENT_LIMIT:
            self.ambient = self.ambient[-AMBIENT_LIMIT:]

    def ambient_lines(self) -> list[str]:
        """Render recorded group interjections in arrival order."""
        return [
            f"- 群友（{speaker}）：{text}" if speaker else f"- 群友：{text}"
            for _, speaker, text in self.ambient
        ]

    def all_messages(self) -> list[BufferedMessage]:
        """Return every message, including the leader, in sending order.

        Returns:
            A new ordered list whose entries preserve text/image ownership.
        """
        leader = BufferedMessage(
            self.leader_order,
            [f"- {self.first_message}"] if self.first_message else [],
            self.leader_images,
        )
        return sorted(
            [*self.earlier, leader, *self.buffer], key=lambda message: message.order
        )

    def all_images(self, include_followups: bool = True) -> list[str]:
        """Return unique image references in message sending order.

        Args:
            include_followups: Include donated and rescued images when forwarding
                is enabled; otherwise include only the leader's own images.

        Returns:
            Image references with duplicates removed, preserving order.
        """
        sources = (
            [image for message in self.all_messages() for image in message.images]
            if include_followups
            else self.leader_images
        )
        return list(dict.fromkeys(image for image in sources if image))

    def ordered_messages(
        self,
    ) -> tuple[list[BufferedMessage], list[BufferedMessage]]:
        """Split donated messages before and after the leader.

        Returns:
            Two lists in sending order; each entry keeps a whole message and
            its images together when the reply applies max_followups.
        """
        ordered = sorted(self.buffer, key=lambda message: message.order)
        return (
            [message for message in ordered if message.order < self.leader_order],
            [message for message in ordered if message.order >= self.leader_order],
        )

    def take_messages(self) -> list[BufferedMessage]:
        """Move unanswered content out of a superseded window.

        Returns:
            All buffered messages in sending order. The old window is marked
            rescued and emptied so it cannot answer the content again.
        """
        messages = self.all_messages()
        self.rescued = True
        self.first_message = ""
        self.leader_images = []
        self.earlier = []
        self.buffer = []
        return [message for message in messages if message.lines or message.images]


def parse_thought_triggers(raw: object) -> list[str]:
    """Parse comma-separated custom trigger words for querying thoughts.

    An explicit empty string disables the chat command; ``None`` falls back to
    ``DEFAULT_THOUGHT_CMD_TRIGGER``.
    """
    if raw is None:
        raw = DEFAULT_THOUGHT_CMD_TRIGGER
    text = str(raw).strip()
    if not text:
        return []
    result: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[,，\n]+", text):
        token = part.strip()
        if not token:
            continue
        key = token.lower()
        if key not in seen:
            seen.add(key)
            result.append(token)
    return result


def match_thought_command(
    text: str,
    triggers: list[str],
    wake_prefixes: list[str] | None = None,
    is_wake: bool = False,
) -> bool:
    """Return True when ``text`` exactly invokes one of ``triggers``.

    Supports:
    - triggers that already start with a symbol prefix (e.g. ``/看内心`` or ``#内心``)
    - ``/<trigger>`` and ``<wake_prefix><trigger>`` for non-empty prefixes
    - bare ``<trigger>`` only when the host marked the message as a wake/at command
      (avoiding accidental triggers during ordinary conversation).
    """
    msg = (text or "").strip()
    if not msg or not triggers:
        return False
    msg_lower = msg.lower()

    prefixes: list[str] = ["/"]
    for p in wake_prefixes or []:
        ps = str(p or "").strip()
        if ps and ps not in prefixes:
            prefixes.append(ps)

    for raw_trigger in triggers:
        trig = raw_trigger.strip()
        if not trig:
            continue
        trig_lower = trig.lower()
        # Exact match when trigger itself includes a symbol prefix.
        if trig.startswith(_SYMBOL_PREFIXES):
            if msg_lower == trig_lower:
                return True
            stripped = trig.lstrip("/!！#$~.。").strip().lower()
            if stripped and is_wake and msg_lower == stripped:
                return True
            continue
        # Match <prefix><trigger> for '/' and configured non-empty wake prefixes.
        for prefix in prefixes:
            if msg_lower == f"{prefix.lower()}{trig_lower}":
                return True
        # Match bare <trigger> when the message is already an @/wake command.
        if is_wake and msg_lower == trig_lower:
            return True
    return False


__all__ = [
    "AMBIENT_LIMIT",
    "AMBIENT_CHARS",
    "THINK_INJECT_TURNS",
    "THINK_REPLY_PAUSE",
    "DEFAULT_THOUGHT_CMD_TRIGGER",
    "ATTACHMENT_LABELS",
    "merge_key",
    "Verdict",
    "BufferedMessage",
    "MergeWindow",
    "format_thought",
    "format_thought_trajectory",
    "parse_verdict",
    "parse_thought_triggers",
    "match_thought_command",
]
