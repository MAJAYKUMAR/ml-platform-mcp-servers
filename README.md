# ML Platform MCP Servers

[![CI](https://github.com/MAJAYKUMAR/ml-platform-mcp-servers/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJAYKUMAR/ml-platform-mcp-servers/actions/workflows/ci.yml)

Clean-room [Model Context Protocol](https://modelcontextprotocol.io/)
servers that give an AI agent safe, audited access to ML platform
operations — the same jobs a platform engineer does by hand:

| Server | Backend | Tools |
|---|---|---|
| `model-registry` | MLflow | list models, model version detail, recent runs, promote alias |
| `inference-ops` | Prometheus | request rate, error ratio, p95 latency |
| `speech-transcription` | faster-whisper | transcribe audio with timestamps |

## Safety model

An MCP server is an agent's hands on your platform, so the defaults
are conservative:

- **Read-only by default.** The one mutating tool (registry alias
  promotion) refuses unless the server runs with
  `MCP_ALLOW_WRITES=1`.
- **Allowlists, not raw access.** Prometheus queries are fixed
  templates over allowlisted metric prefixes — the agent picks a
  service and window, never raw PromQL. Transcription only reads
  files under `MCP_ALLOWED_DIR`.
- **Audit log.** Every tool call logs tool name, argument keys,
  outcome, and latency — never argument values.

## Install and run

```bash
pip install .                # core servers
pip install ".[registry]"    # + MLflow for model-registry
pip install ".[speech]"      # + faster-whisper for transcription

MLFLOW_TRACKING_URI=http://localhost:5000 mcp-model-registry
PROMETHEUS_URL=http://localhost:9090 mcp-inference-ops
MCP_ALLOWED_DIR=/data/audio mcp-speech-transcription
```

Client configuration examples for Claude Desktop and Cursor are in
[`examples/`](examples/). Or run in Docker (stdio transport, one
server per process):

```bash
docker build -t ml-platform-mcp-servers .
docker run -i --rm -e PROMETHEUS_URL=http://host.docker.internal:9090 \
  ml-platform-mcp-servers python -m ml_platform_mcp.servers.inference_ops
```

## Configuration

| Variable | Server | Purpose |
|---|---|---|
| `MLFLOW_TRACKING_URI` | model-registry | MLflow tracking server |
| `PROMETHEUS_URL` | inference-ops | Prometheus base URL |
| `MCP_ALLOWED_DIR` | speech-transcription | only directory audio may be read from |
| `WHISPER_MODEL` / `WHISPER_DEVICE` | speech-transcription | model size / cpu or cuda |
| `MCP_ALLOW_WRITES=1` | model-registry | enable alias promotion |

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest -q     # unit tests + a real MCP client roundtrip
ruff check src tests
```

CI runs lint + tests and builds/scans the Docker image with Trivy
(fails on fixable HIGH/CRITICAL). `v*` tags publish to GHCR.

## License

MIT — see [LICENSE](LICENSE).
