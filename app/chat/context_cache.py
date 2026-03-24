"""
app/chat/context_cache.py
Stub matching the real Finpall context cache interface.
Replace with your actual Redis / in-memory implementation.
"""
from __future__ import annotations

_cache: dict = {}


def get_chat_context_cache(user_id: str) -> tuple:
    val = _cache.get(user_id)
    if val is not None:
        return val, True, "memory"
    return None, False, "miss"


def set_chat_context_cache(user_id: str, context) -> None:
    _cache[user_id] = context


def invalidate_chat_context_cache(user_id: str) -> None:
    _cache.pop(user_id, None)
