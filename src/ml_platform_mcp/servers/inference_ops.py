"""Inference-ops MCP server (Prometheus-backed, read-only).

Answers operational questions about serving: request rate, error
rate, p95 latency, TTFT. Queries are built from fixed templates
over allowlisted metric prefixes -- the agent picks a service and a
window, never raw PromQL, so it cannot scan the whole TSDB.
"""

from __future__ import annotations

import os

import httpx
from mcp.server.fastmcp import FastMCP

from ml_platform_mcp.common.audit import audited, configure_audit_logging
from ml_platform_mcp.common.guard import allowed_metric

mcp = FastMCP("inference-ops")

ALLOWED_PREFIXES = ("llm_", "stt_", "ml_", "http_")


def _prometheus_url() -> str:
    return os.environ.get("PROMETHEUS_URL", "http://localhost:9090")


def query(promql: str, client: httpx.Client | None = None) -> list[dict]:
    client = client or httpx.Client(base_url=_prometheus_url(), timeout=10)
    response = client.get("/api/v1/query", params={"query": promql})
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success":
        raise RuntimeError(f"prometheus query failed: {payload.get('error')}")
    return [
        {"labels": item["metric"], "value": float(item["value"][1])}
        for item in payload["data"]["result"]
    ]


def _window(minutes: int) -> str:
    if not 1 <= minutes <= 1440:
        raise ValueError("window must be 1..1440 minutes")
    return f"{minutes}m"


def request_rate(metric: str = "llm_requests_total", minutes: int = 5,
                 client: httpx.Client | None = None) -> list[dict]:
    metric = allowed_metric(metric, ALLOWED_PREFIXES)
    return query(
        f"sum(rate({metric}[{_window(minutes)}])) by (status)", client
    )


def error_ratio(metric: str = "llm_requests_total", minutes: int = 5,
                client: httpx.Client | None = None) -> float:
    metric = allowed_metric(metric, ALLOWED_PREFIXES)
    window = _window(minutes)
    result = query(
        f'sum(rate({metric}{{status="error"}}[{window}])) '
        f"/ clamp_min(sum(rate({metric}[{window}])), 0.001)",
        client,
    )
    return result[0]["value"] if result else 0.0


def latency_p95(metric: str = "llm_request_latency_seconds", minutes: int = 5,
                client: httpx.Client | None = None) -> float:
    metric = allowed_metric(metric, ALLOWED_PREFIXES)
    result = query(
        f"histogram_quantile(0.95, sum(rate({metric}_bucket"
        f"[{_window(minutes)}])) by (le))",
        client,
    )
    return result[0]["value"] if result else 0.0


@mcp.tool()
@audited
def service_request_rate(metric: str = "llm_requests_total",
                         minutes: int = 5) -> list[dict]:
    """Request rate by status over the last N minutes."""
    return request_rate(metric, minutes)


@mcp.tool()
@audited
def service_error_ratio(metric: str = "llm_requests_total",
                        minutes: int = 5) -> float:
    """Fraction of requests that errored over the last N minutes."""
    return error_ratio(metric, minutes)


@mcp.tool()
@audited
def service_latency_p95(metric: str = "llm_request_latency_seconds",
                        minutes: int = 5) -> float:
    """p95 latency in seconds over the last N minutes."""
    return latency_p95(metric, minutes)


def main() -> None:
    configure_audit_logging()
    mcp.run()


if __name__ == "__main__":
    main()
