"""
app/chat/chat_metrics.py
Stub matching the real Finpall metrics interface.
Replace with your actual Prometheus / CloudWatch implementation.
"""
from __future__ import annotations
import logging

log = logging.getLogger(__name__)


def record_chat_metrics(
    *,
    cache_hit: bool,
    cache_source: str,
    context_build_ms: float,
    llm_ms: float,
    end_to_end_ms: float,
    error: bool,
) -> None:
    log.info(
        "metrics cache=%s/%s ctx_ms=%.0f llm_ms=%.0f e2e_ms=%.0f error=%s",
        cache_hit, cache_source, context_build_ms, llm_ms, end_to_end_ms, error,
    )
