"""Minimal PDF text extraction using only the Python standard library."""

from __future__ import annotations

import re
import zlib

_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_TJ_RE = re.compile(rb"\((?:\\.|[^\\)])*\)\s*Tj")
_TJ_ARRAY_RE = re.compile(rb"\[(.*?)\]\s*TJ", re.DOTALL)
_STRING_RE = re.compile(rb"\((?:\\.|[^\\)])*\)")
_MIN_TEXT_CHARS = 40


def extract_pdf_text(payload: bytes) -> str:
    """Extract literal text operators from uncompressed or FlateDecode streams."""
    chunks: list[str] = []
    for raw_stream in _STREAM_RE.findall(payload):
        decoded = _maybe_inflate(raw_stream)
        chunks.extend(_strings_from_content(decoded))
    text = "\n".join(part for part in chunks if part.strip())
    return text.strip()


def pdf_has_native_text(text: str) -> bool:
    """Return True when extracted PDF text is long enough to skip vision."""
    compact = " ".join(text.split())
    return len(compact) >= _MIN_TEXT_CHARS


def _maybe_inflate(stream: bytes) -> bytes:
    try:
        return zlib.decompress(stream)
    except zlib.error:
        return stream


def _strings_from_content(content: bytes) -> list[str]:
    found: list[str] = []
    for match in _TJ_RE.finditer(content):
        found.append(_decode_pdf_string(match.group(0)))
    for match in _TJ_ARRAY_RE.finditer(content):
        pieces = [_decode_pdf_string(item) for item in _STRING_RE.findall(match.group(1))]
        joined = "".join(pieces).strip()
        if joined:
            found.append(joined)
    return found


def _decode_pdf_string(token: bytes) -> str:
    start = token.find(b"(")
    end = token.rfind(b")")
    if start < 0 or end <= start:
        return ""
    raw = token[start + 1 : end]
    decoded = bytearray()
    index = 0
    while index < len(raw):
        current = raw[index]
        if current == 0x5C and index + 1 < len(raw):
            nxt = raw[index + 1]
            mapping = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("("): 40, ord(")"): 41}
            decoded.append(mapping.get(nxt, nxt))
            index += 2
            continue
        decoded.append(current)
        index += 1
    return decoded.decode("latin-1", errors="replace")
