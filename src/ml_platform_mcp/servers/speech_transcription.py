"""Speech-transcription MCP server (faster-whisper).

Transcribes audio files under an allowlisted directory
(MCP_ALLOWED_DIR). The agent can only reach files the operator
placed there -- no arbitrary filesystem reads through the tool.
"""

from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP

from ml_platform_mcp.common.audit import audited, configure_audit_logging
from ml_platform_mcp.common.guard import allowed_path

mcp = FastMCP("speech-transcription")

_model = None


def _load_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        _model = WhisperModel(
            os.environ.get("WHISPER_MODEL", "tiny"),
            device=os.environ.get("WHISPER_DEVICE", "cpu"),
            compute_type=os.environ.get("WHISPER_COMPUTE_TYPE", "int8"),
        )
    return _model


def transcribe(path: str, language: str | None = None, model=None) -> dict:
    resolved = allowed_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    model = model or _load_model()
    segments, info = model.transcribe(
        str(resolved), language=language, vad_filter=True, word_timestamps=True
    )
    rows = [
        {
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg.text.strip(),
        }
        for seg in segments
    ]
    return {
        "language": info.language,
        "duration_seconds": round(info.duration, 3),
        "text": " ".join(row["text"] for row in rows).strip(),
        "segments": rows,
    }


@mcp.tool()
@audited
def transcribe_audio(path: str, language: str | None = None) -> dict:
    """Transcribe an audio file under MCP_ALLOWED_DIR with timestamps."""
    return transcribe(path, language)


def main() -> None:
    configure_audit_logging()
    mcp.run()


if __name__ == "__main__":
    main()
