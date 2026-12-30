"""WAV synthesis and parsing with the Python standard library."""

from __future__ import annotations

import io
import math
import struct
import wave

from job_engine.voice.errors import InvalidAudioError

SAMPLE_RATE_HZ = 16000
SAMPLE_WIDTH_BYTES = 2
CHANNELS = 1
MIN_DURATION_MS = 200.0
MS_PER_CHAR = 40.0
COMMENT_CHUNK = b"ICMT"
LIST_CHUNK = b"LIST"
INFO_TAG = b"INFO"


def synthesize_wav(text: str, *, interrupted: bool = False) -> bytes:
    """Generate a valid PCM WAV whose INFO comment stores the spoken text."""
    spoken = text.strip() or " "
    duration_ms = max(MIN_DURATION_MS, min(4000.0, len(spoken) * MS_PER_CHAR))
    if interrupted:
        duration_ms = max(MIN_DURATION_MS, duration_ms * 0.35)
    frame_count = int(SAMPLE_RATE_HZ * (duration_ms / 1000.0))
    pcm = bytearray()
    for index in range(frame_count):
        sample = int(8000 * math.sin(2 * math.pi * 440.0 * index / SAMPLE_RATE_HZ))
        pcm.extend(struct.pack("<h", sample))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(SAMPLE_WIDTH_BYTES)
        handle.setframerate(SAMPLE_RATE_HZ)
        handle.writeframes(bytes(pcm))
    return _append_info_comment(buffer.getvalue(), spoken)


def parse_wav(payload: bytes) -> tuple[str, float]:
    """Return `(transcript, duration_ms)` from a PCM WAV payload."""
    if len(payload) < 12 or payload[0:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise InvalidAudioError("audio payload is not a RIFF/WAVE file")
    try:
        with wave.open(io.BytesIO(payload), "rb") as handle:
            frames = handle.getnframes()
            rate = handle.getframerate() or SAMPLE_RATE_HZ
            duration_ms = (frames / float(rate)) * 1000.0
    except wave.Error as exc:
        raise InvalidAudioError(f"invalid WAV audio: {exc}") from exc
    transcript = read_wav_comment(payload) or ""
    return transcript, duration_ms


def read_wav_comment(payload: bytes) -> str | None:
    """Read a LIST/INFO/ICMT comment if the mock TTS provider stored one."""
    offset = 12
    while offset + 8 <= len(payload):
        chunk_id = payload[offset : offset + 4]
        size = struct.unpack("<I", payload[offset + 4 : offset + 8])[0]
        data_start = offset + 8
        data_end = data_start + size
        if data_end > len(payload):
            return None
        data = payload[data_start:data_end]
        if chunk_id == LIST_CHUNK and data.startswith(INFO_TAG):
            comment = _info_comment(data[4:])
            if comment:
                return comment
        offset = data_end + (size % 2)
    return None


def wav_duration_ms(payload: bytes) -> float:
    """Return WAV duration in milliseconds."""
    _transcript, duration_ms = parse_wav(payload)
    return duration_ms


def _append_info_comment(wav_bytes: bytes, comment: str) -> bytes:
    encoded = comment.encode("utf-8")
    icmt = COMMENT_CHUNK + struct.pack("<I", len(encoded)) + encoded
    if len(encoded) % 2 == 1:
        icmt += b"\x00"
    info_payload = INFO_TAG + icmt
    list_chunk = LIST_CHUNK + struct.pack("<I", len(info_payload)) + info_payload
    body = wav_bytes[8:] + list_chunk
    riff_size = len(body)
    return b"RIFF" + struct.pack("<I", riff_size) + body


def _info_comment(payload: bytes) -> str | None:
    offset = 0
    while offset + 8 <= len(payload):
        chunk_id = payload[offset : offset + 4]
        size = struct.unpack("<I", payload[offset + 4 : offset + 8])[0]
        data_start = offset + 8
        data_end = data_start + size
        if data_end > len(payload):
            return None
        if chunk_id == COMMENT_CHUNK:
            raw = payload[data_start:data_end].rstrip(b"\x00")
            return raw.decode("utf-8", errors="replace")
        offset = data_end + (size % 2)
    return None
