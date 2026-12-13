"""Read-only guard and allowlists.

These servers are read-only by default: tools that would mutate
platform state refuse unless MCP_ALLOW_WRITES=1 is set explicitly.
Allowlists bound what an agent can even ask about -- metric
prefixes for Prometheus, a directory for transcription inputs.
"""

from __future__ import annotations

import os
from pathlib import Path


def writes_allowed() -> bool:
    return os.environ.get("MCP_ALLOW_WRITES") == "1"


def require_writes(tool: str) -> None:
    if not writes_allowed():
        raise PermissionError(
            f"{tool} mutates platform state and this server is "
            "read-only; set MCP_ALLOW_WRITES=1 to enable it"
        )


def allowed_path(path: str, env_var: str = "MCP_ALLOWED_DIR") -> Path:
    """Resolve ``path`` and require it under the allowlisted dir."""
    root = Path(os.environ.get(env_var, ".")).resolve()
    resolved = Path(path).resolve()
    if root not in resolved.parents and resolved != root:
        raise PermissionError(
            f"path is outside the allowlisted directory ({env_var}={root})"
        )
    return resolved


def allowed_metric(metric: str, prefixes: tuple[str, ...]) -> str:
    if not any(metric.startswith(prefix) for prefix in prefixes):
        raise PermissionError(
            f"metric {metric!r} is not under an allowlisted prefix {prefixes}"
        )
    return metric
