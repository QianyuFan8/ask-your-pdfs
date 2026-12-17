"""Upload validation: everything here runs before a PDF parser ever sees the bytes."""

import hashlib
import re

from app.config import Settings


class UploadRejected(ValueError):
    pass


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]+")


def safe_filename(name: str | None) -> str:
    """Keep only a display-safe base name. Files are never stored under this name."""
    base = (name or "upload.pdf").replace("\\", "/").rsplit("/", 1)[-1]
    base = _SAFE_NAME.sub("_", base).strip(" .") or "upload.pdf"
    return base[:150]


def validate_pdf_bytes(filename: str, data: bytes, settings: Settings) -> str:
    """Check extension, size and magic bytes. Returns the sha256 used as document id."""
    if not filename.lower().endswith(".pdf"):
        raise UploadRejected("only .pdf files are accepted")
    if len(data) == 0:
        raise UploadRejected("empty file")
    if len(data) > settings.max_file_mb * 1024 * 1024:
        raise UploadRejected(f"file exceeds {settings.max_file_mb} MB")
    # The PDF header must appear in the first 1024 bytes (PDF 1.7 spec, 7.5.2 tolerance).
    if b"%PDF-" not in data[:1024]:
        raise UploadRejected("file is not a PDF (missing %PDF- header)")
    return hashlib.sha256(data).hexdigest()
