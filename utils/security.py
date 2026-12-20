"""Input sanitization and safe temporary-file helpers for uploads and HTML rendering."""

from __future__ import annotations

import hashlib
import html
import logging
import os
import shutil
import tempfile
import unicodedata
import uuid
from pathlib import Path, PurePosixPath
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
DEFAULT_DISPLAY_NAME = "uploaded_video"
TEMP_DIR_PREFIX = "visiontrack_"


def _basename(name: object) -> str:
    """Return the final filename component across both POSIX and Windows separators."""
    if name is None:
        return ""
    if isinstance(name, os.PathLike):
        text = os.fspath(name)
        if not isinstance(text, str):
            return ""
    elif isinstance(name, str):
        text = name
    else:
        return ""
    return PurePosixPath(text.replace("\\", "/")).name


def get_safe_extension(
    original_name: object,
    allowed_extensions: Optional[Iterable[str]] = None,
) -> str:
    """Extract and validate a lowercased file extension against an explicit allowlist.

    Passing ``allowed_extensions=None`` uses ``ALLOWED_VIDEO_EXTENSIONS``.
    Passing an explicitly empty iterable rejects every upload instead of falling back
    to defaults.
    """
    if not isinstance(original_name, (str, os.PathLike)):
        raise ValueError("Invalid filename; expected a text path or filename.")
    raw_text = os.fspath(original_name)
    if not isinstance(raw_text, str):
        raise ValueError("Invalid filename; binary paths are not permitted.")
    if "\x00" in raw_text:
        raise ValueError("Invalid filename containing a null byte.")

    if allowed_extensions is None:
        source: Iterable[str] = ALLOWED_VIDEO_EXTENSIONS
    else:
        if isinstance(allowed_extensions, (str, bytes, bytearray)):
            raise ValueError(
                "allowed_extensions must be an iterable of extension strings, not a single string/bytes."
            )
        source = allowed_extensions

    allowed = frozenset(
        item.strip().lower()
        for item in source
        if isinstance(item, str) and item.strip().startswith(".") and len(item.strip()) > 1
    )
    if not allowed:
        raise ValueError("No allowed file extensions configured; uploads are disabled.")

    ext = os.path.splitext(_basename(raw_text))[1].lower()
    if not ext or ext not in allowed:
        raise ValueError(
            "Unsupported or missing video file extension. Allowed: " + ", ".join(sorted(allowed))
        )
    return ext


def build_safe_upload_path(
    upload_dir: Path | str,
    original_name: object,
    allowed_extensions: Optional[Iterable[str]] = None,
) -> Path:
    """Return <upload_dir>/<uuid4 hex><validated ext>; the client filename never becomes a path component."""
    ext = get_safe_extension(original_name, allowed_extensions)
    root = Path(upload_dir).resolve()
    candidate = (root / f"{uuid.uuid4().hex}{ext}").resolve()
    if candidate.parent != root:
        raise ValueError("Refusing to write uploaded file outside the upload directory.")
    return candidate


def sanitize_display_name(original_name: object, max_length: int = 120) -> str:
    """Return a safe, control-character-free basename suitable for UI display."""
    base = _basename(original_name)
    cleaned = "".join(ch for ch in base if unicodedata.category(ch)[0] != "C").strip()
    if cleaned in {"", ".", ".."}:
        return DEFAULT_DISPLAY_NAME
    return cleaned[:max_length]


def compute_upload_identity(
    data: bytes | bytearray | memoryview,
    file_id: Optional[str] = None,
) -> str:
    """Return a collision-resistant identity token for an uploaded file without raw filenames."""
    raw = bytes(data)
    digest = hashlib.sha256(raw).hexdigest()
    safe_fid = "".join(ch for ch in str(file_id or "") if ch.isalnum() or ch in ("-", "_"))[:64]
    return f"{safe_fid}:{len(raw)}:{digest}"


def escape_html(value: object) -> str:
    """Escape a value for safe interpolation into HTML text and quoted attributes."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def cleanup_temp_dir(
    path: Optional[Path | str],
    active_paths: Iterable[Path | str] = (),
    prefix: str = TEMP_DIR_PREFIX,
) -> bool:
    """Safely delete an app-created temporary upload directory if it is not in active use.

    Only directories residing strictly inside the OS temp directory and starting with
    ``prefix`` are eligible for deletion.
    """
    if not path:
        return False
    try:
        target = Path(path).resolve()
        temp_root = Path(tempfile.gettempdir()).resolve()
    except OSError:
        return False

    if not target.exists() or not target.is_dir():
        return False
    if target.parent != temp_root or not target.name.startswith(prefix):
        logger.warning("Refusing to delete non-managed directory: %s", target)
        return False

    for active in active_paths:
        if not active:
            continue
        try:
            active_resolved = Path(active).resolve()
        except OSError:
            continue
        if active_resolved == target or target in active_resolved.parents:
            logger.debug("Skipping cleanup of active temp directory: %s", target)
            return False

    try:
        shutil.rmtree(target)
        return True
    except OSError as exc:
        logger.warning("Could not remove temporary directory %s: %s", target, exc)
        return False
