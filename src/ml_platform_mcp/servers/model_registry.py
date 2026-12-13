"""Model-registry MCP server (MLflow-backed, read-only by default).

Tools let an agent answer "what models exist, which version is
champion, how did the last runs score" without shell access to the
tracking server. Alias promotion is the one mutating tool and is
refused unless MCP_ALLOW_WRITES=1.
"""

from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP

from ml_platform_mcp.common.audit import audited, configure_audit_logging
from ml_platform_mcp.common.guard import require_writes

mcp = FastMCP("model-registry")


def _client():
    from mlflow.tracking import MlflowClient

    return MlflowClient(os.environ.get("MLFLOW_TRACKING_URI"))


def list_registered_models(client=None) -> list[dict]:
    client = client or _client()
    return [
        {
            "name": model.name,
            "aliases": dict(model.aliases or {}),
            "latest_versions": [
                {"version": v.version, "status": v.status}
                for v in (model.latest_versions or [])
            ],
        }
        for model in client.search_registered_models()
    ]


def get_model_version(name: str, version: str, client=None) -> dict:
    client = client or _client()
    mv = client.get_model_version(name, version)
    return {
        "name": mv.name,
        "version": mv.version,
        "status": mv.status,
        "run_id": mv.run_id,
        "aliases": list(mv.aliases or []),
        "tags": dict(mv.tags or {}),
    }


def search_runs(experiment: str, max_results: int = 10, client=None) -> list[dict]:
    client = client or _client()
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        raise ValueError(f"experiment not found: {experiment}")
    runs = client.search_runs(
        [exp.experiment_id], max_results=max_results,
        order_by=["start_time DESC"],
    )
    return [
        {
            "run_id": run.info.run_id,
            "status": run.info.status,
            "metrics": dict(run.data.metrics),
            "params": dict(run.data.params),
        }
        for run in runs
    ]


def promote_alias(name: str, version: str, alias: str = "champion", client=None) -> dict:
    require_writes("promote_alias")
    client = client or _client()
    client.set_registered_model_alias(name, alias, version)
    return {"name": name, "version": version, "alias": alias, "promoted": True}


@mcp.tool()
@audited
def list_models() -> list[dict]:
    """List registered models with aliases and latest versions."""
    return list_registered_models()


@mcp.tool()
@audited
def model_version(name: str, version: str) -> dict:
    """Get one registered model version's status, run, and tags."""
    return get_model_version(name, version)


@mcp.tool()
@audited
def recent_runs(experiment: str, max_results: int = 10) -> list[dict]:
    """Most recent runs in an experiment, with metrics and params."""
    return search_runs(experiment, max_results)


@mcp.tool()
@audited
def promote(name: str, version: str, alias: str = "champion") -> dict:
    """Move a registry alias (e.g. champion) to a version.

    Mutating: refused unless the server runs with MCP_ALLOW_WRITES=1.
    """
    return promote_alias(name, version, alias)


def main() -> None:
    configure_audit_logging()
    mcp.run()


if __name__ == "__main__":
    main()
