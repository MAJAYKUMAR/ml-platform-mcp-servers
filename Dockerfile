# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt ./
RUN pip install --upgrade pip "setuptools>=78.1.1" && pip install -r requirements.txt

FROM python:3.12-slim AS runtime
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/* \
    && /usr/local/bin/python -m pip install --no-cache-dir --upgrade "setuptools>=78.1.1" \
    && rm -rf /usr/local/lib/python3.12/ensurepip \
    && groupadd --system app && useradd --system --gid app --home /srv app
WORKDIR /srv
COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app src/ ./src/
RUN rm -rf /opt/venv/lib/python3.12/site-packages/pip \
        /opt/venv/lib/python3.12/site-packages/pip-*.dist-info \
        /usr/local/lib/python3.12/site-packages/pip \
        /usr/local/lib/python3.12/site-packages/pip-*.dist-info
USER app
# stdio transport: the MCP client launches one server per process.
# Override the command to pick a server, e.g.
#   docker run -i --rm ml-platform-mcp-servers python -m ml_platform_mcp.servers.inference_ops
ENV PYTHONPATH=/srv/src
CMD ["python", "-m", "ml_platform_mcp.servers.model_registry"]
