import asyncio
from types import SimpleNamespace

import httpx
import pytest

from ml_platform_mcp.servers import inference_ops, model_registry, speech_transcription


class FakeRegistryClient:
    def search_registered_models(self):
        return [SimpleNamespace(
            name="iris-random-forest",
            aliases={"champion": "3"},
            latest_versions=[SimpleNamespace(version="3", status="READY")],
        )]

    def get_model_version(self, name, version):
        return SimpleNamespace(
            name=name, version=version, status="READY", run_id="run-1",
            aliases=["champion"], tags={"gate": "approved"},
        )

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id="42")

    def search_runs(self, ids, max_results, order_by):
        return [SimpleNamespace(
            info=SimpleNamespace(run_id="run-1", status="FINISHED"),
            data=SimpleNamespace(metrics={"accuracy": 0.97}, params={"n": "100"}),
        )]

    def set_registered_model_alias(self, name, alias, version):
        self.promoted = (name, alias, version)


def test_registry_reads():
    client = FakeRegistryClient()
    models = model_registry.list_registered_models(client)
    assert models[0]["aliases"] == {"champion": "3"}
    assert model_registry.get_model_version("m", "3", client)["run_id"] == "run-1"
    runs = model_registry.search_runs("exp", client=client)
    assert runs[0]["metrics"]["accuracy"] == 0.97


def test_promotion_refused_read_only(monkeypatch):
    monkeypatch.delenv("MCP_ALLOW_WRITES", raising=False)
    with pytest.raises(PermissionError, match="read-only"):
        model_registry.promote_alias("m", "3", client=FakeRegistryClient())


def test_promotion_allowed_with_writes(monkeypatch):
    monkeypatch.setenv("MCP_ALLOW_WRITES", "1")
    client = FakeRegistryClient()
    result = model_registry.promote_alias("m", "3", client=client)
    assert result["promoted"] and client.promoted == ("m", "champion", "3")


def prom_client(value="0.42"):
    def handler(request):
        return httpx.Response(200, json={
            "status": "success",
            "data": {"result": [{"metric": {"status": "success"},
                                 "value": [0, value]}]},
        })

    return httpx.Client(transport=httpx.MockTransport(handler),
                        base_url="http://prom")


def test_inference_ops_queries():
    client = prom_client()
    assert inference_ops.error_ratio(client=client) == pytest.approx(0.42)
    assert inference_ops.latency_p95(client=client) == pytest.approx(0.42)
    assert inference_ops.request_rate(client=client)[0]["value"] == pytest.approx(0.42)


def test_metric_allowlist():
    with pytest.raises(PermissionError, match="allowlisted"):
        inference_ops.request_rate(metric="node_cpu_seconds_total",
                                   client=prom_client())


def test_transcription_allowlist(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_ALLOWED_DIR", str(tmp_path))
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    seg = SimpleNamespace(start=0.0, end=1.0, text=" hello ")
    fake_model = SimpleNamespace(
        transcribe=lambda *a, **k: ([seg], SimpleNamespace(
            language="en", duration=1.0))
    )
    result = speech_transcription.transcribe(str(audio), model=fake_model)
    assert result["text"] == "hello"
    with pytest.raises(PermissionError, match="allowlisted"):
        speech_transcription.transcribe("/etc/passwd", model=fake_model)


def test_mcp_protocol_roundtrip():
    """Drive the registry server through a real MCP client session."""
    from mcp.shared.memory import create_connected_server_and_client_session

    async def run():
        async with create_connected_server_and_client_session(
            model_registry.mcp._mcp_server
        ) as session:
            tools = await session.list_tools()
            return [tool.name for tool in tools.tools]

    names = asyncio.run(run())
    assert {"list_models", "model_version", "recent_runs", "promote"} <= set(names)
