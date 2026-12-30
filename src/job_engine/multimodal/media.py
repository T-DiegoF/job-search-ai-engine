"""Magic-byte detection, size limits, and image dimension parsing."""

from __future__ import annotations

import struct

from job_engine.multimodal.errors import UnsupportedMediaError
from job_engine.multimodal.models import MediaKind

MAX_PDF_BYTES = 8 * 1024 * 1024
MAX_IMAGE_BYTES = 4 * 1024 * 1024
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
PDF_MAGIC = b"%PDF"
WEBP_RIFF = b"RIFF"
WEBP_MAGIC = b"WEBP"

MIME_BY_KIND: dict[MediaKind, str] = {
    "pdf": "application/pdf",
    "png": "image/png",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
}


def detect_media_kind(payload: bytes) -> MediaKind:
    """Identify PDF or image bytes from magic headers."""
    if payload.startswith(PDF_MAGIC):
        return "pdf"
    if payload.startswith(PNG_MAGIC):
        return "png"
    if payload.startswith(JPEG_MAGIC):
        return "jpeg"
    if len(payload) >= 12 and payload.startswith(WEBP_RIFF) and payload[8:12] == WEBP_MAGIC:
        return "webp"
    raise UnsupportedMediaError("file magic bytes are not a supported PDF or image type")


def enforce_size_limit(payload: bytes, kind: MediaKind) -> None:
    """Reject empty or oversized uploads before any parser or vision call."""
    if not payload:
        raise UnsupportedMediaError("uploaded file is empty")
    limit = MAX_PDF_BYTES if kind == "pdf" else MAX_IMAGE_BYTES
    if len(payload) > limit:
        raise UnsupportedMediaError(f"{kind} exceeds the {limit} byte size limit")


def image_dimensions(payload: bytes, kind: MediaKind) -> tuple[int, int] | None:
    """Return pixel width and height when the header is parseable."""
    if kind == "png" and len(payload) >= 24:
        width, height = struct.unpack(">II", payload[16:24])
        return int(width), int(height)
    if kind == "jpeg":
        return _jpeg_dimensions(payload)
    if kind == "webp":
        return _webp_dimensions(payload)
    return None


def read_png_text_chunk(payload: bytes, keyword: str = "JobPosting") -> str | None:
    """Return a PNG tEXt value used by the offline mock vision provider."""
    if not payload.startswith(PNG_MAGIC):
        return None
    offset = 8
    while offset + 8 <= len(payload):
        length = struct.unpack(">I", payload[offset : offset + 4])[0]
        tag = payload[offset + 4 : offset + 8]
        data_start = offset + 8
        data_end = data_start + length
        if data_end + 4 > len(payload):
            return None
        if tag == b"tEXt":
            data = payload[data_start:data_end]
            key, separator, value = data.partition(b"\x00")
            if separator and key.decode("latin-1", errors="replace") == keyword:
                return value.decode("latin-1", errors="replace")
        offset = data_end + 4
        if tag == b"IEND":
            break
    return None


def _jpeg_dimensions(payload: bytes) -> tuple[int, int] | None:
    offset = 2
    while offset + 9 < len(payload):
        if payload[offset] != 0xFF:
            offset += 1
            continue
        marker = payload[offset + 1]
        if marker in {0xC0, 0xC1, 0xC2}:
            height, width = struct.unpack(">HH", payload[offset + 5 : offset + 9])
            return int(width), int(height)
        if marker in {0xD8, 0xD9}:
            offset += 2
            continue
        if offset + 4 > len(payload):
            return None
        block = struct.unpack(">H", payload[offset + 2 : offset + 4])[0]
        offset += 2 + block
    return None


def _webp_dimensions(payload: bytes) -> tuple[int, int] | None:
    if len(payload) < 30:
        return None
    kind = payload[12:16]
    if kind == b"VP8X" and len(payload) >= 30:
        width = 1 + int.from_bytes(payload[24:27], "little")
        height = 1 + int.from_bytes(payload[27:30], "little")
        return width, height
    if kind == b"VP8 " and len(payload) >= 30:
        width = struct.unpack("<H", payload[26:28])[0] & 0x3FFF
        height = struct.unpack("<H", payload[28:30])[0] & 0x3FFF
        return int(width), int(height)
    return None
