"""Audit logging for tool calls.

Every tool invocation is logged as one structured line: tool name,
argument keys (never values that could carry secrets or file
contents), outcome, and latency. An MCP server is an agent's hands
on your platform; the audit trail is how you review what it did.
"""

from __future__ import annotations

import functools
import logging
import time

logger = logging.getLogger("ml_platform_mcp.audit")


def audited(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        arg_keys = sorted(kwargs) if kwargs else []
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            logger.warning(
                "tool=%s args=%s outcome=error error=%s latency_ms=%.1f",
                fn.__name__, arg_keys, type(exc).__name__,
                (time.perf_counter() - started) * 1000,
            )
            raise
        logger.info(
            "tool=%s args=%s outcome=ok latency_ms=%.1f",
            fn.__name__, arg_keys, (time.perf_counter() - started) * 1000,
        )
        return result

    return wrapper


def configure_audit_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="ts=%(asctime)s level=%(levelname)s logger=%(name)s msg=%(message)s",
    )
