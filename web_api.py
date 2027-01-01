"""Leaf Web API request readers and lifecycle helpers for reply_merge."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

from astrbot.api import logger

WEB_API_SESSIONS_ROUTE = "/astrbot_plugin_reply_merge/sessions"
WEB_API_RECORDS_ROUTE = "/astrbot_plugin_reply_merge/records"
WEB_API_CLEAR_ROUTE = "/astrbot_plugin_reply_merge/clear"
WEB_API_MEMORY_ROUTE = "/astrbot_plugin_reply_merge/memory"
WEB_API_MEMORY_DELETE_ROUTE = "/astrbot_plugin_reply_merge/memory_delete"

_REQUEST_SOURCES: tuple[tuple[str, str], ...] = (
    ("astrbot.api.web", "request"),
    ("astrbot.dashboard.plugin_request", "request"),
    ("quart", "request"),
)


def _read_web_request_args() -> dict[str, str]:
    """Read query arguments from the active AstrBot / Quart request context."""
    for mod_path, attr in _REQUEST_SOURCES:
        try:
            mod = __import__(mod_path, fromlist=[attr])
            req = getattr(mod, attr, None)
            if req is None:
                continue
            query = getattr(req, "query", None)
            args = query if query is not None else getattr(req, "args", None)
            if args is None:
                args = getattr(req, "query_params", None)
            if args is not None:
                return {str(k): str(v) for k, v in dict(args).items()}
        except Exception:
            continue
    return {}


async def _read_web_request_json() -> dict | None:
    """Read a JSON body dict from the active AstrBot / Quart request context."""
    for mod_path, attr in _REQUEST_SOURCES:
        try:
            mod = __import__(mod_path, fromlist=[attr])
            req = getattr(mod, attr, None)
            if req is None:
                continue
            get_json = getattr(req, "get_json", None) or getattr(req, "json", None)
            if not callable(get_json):
                continue
            data = None
            try:
                data = get_json(silent=True)
            except TypeError:
                try:
                    data = get_json(default=None)
                except TypeError:
                    data = get_json()
            if inspect.isawaitable(data):
                data = await data
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    return None


def register_plugin_web_apis(
    context: Any,
    routes: Sequence[tuple[str, Any, list[str], str]],
) -> list[tuple[str, Any, list[str], str]]:
    """Register plugin Web API routes and return the entries that succeeded."""
    registered: list[tuple[str, Any, list[str], str]] = []
    register = getattr(context, "register_web_api", None)
    if not callable(register):
        return registered
    for route, handler, methods, desc in routes:
        methods_list = list(methods)
        try:
            register(route, handler, methods_list, desc)
            registered.append((route, handler, methods_list, desc))
        except Exception as exc:
            logger.warning(f"[merge] failed to register WebUI API {route}: {exc}")
    return registered


def unregister_plugin_web_apis(
    context: Any,
    registered: Sequence[tuple[str, Any, list[str], str]],
) -> int:
    """Remove only this instance's ``(route, handler)`` entries in place."""
    if not registered:
        return 0
    apis = getattr(context, "registered_web_apis", None)
    if not isinstance(apis, list):
        return 0
    owned = {(route, handler) for route, handler, _, _ in registered}

    def _is_owned(entry: Any) -> bool:
        if not isinstance(entry, (tuple, list)) or len(entry) < 2:
            return False
        try:
            return (entry[0], entry[1]) in owned
        except TypeError:
            return any(
                entry[0] == route and entry[1] == handler
                for route, handler in owned
            )

    before = len(apis)
    apis[:] = [entry for entry in apis if not _is_owned(entry)]
    return before - len(apis)


__all__ = [
    "WEB_API_SESSIONS_ROUTE",
    "WEB_API_RECORDS_ROUTE",
    "WEB_API_CLEAR_ROUTE",
    "WEB_API_MEMORY_ROUTE",
    "WEB_API_MEMORY_DELETE_ROUTE",
    "_read_web_request_args",
    "_read_web_request_json",
    "register_plugin_web_apis",
    "unregister_plugin_web_apis",
]
