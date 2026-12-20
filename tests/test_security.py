"""Security regression tests for upload path sanitization and HTML escaping helpers."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from utils.security import (
    build_safe_upload_path,
    cleanup_temp_dir,
    compute_upload_identity,
    escape_html,
    get_safe_extension,
    sanitize_display_name,
)
from utils.ui_html import activity_item_html, hero_header_html, kpi_card_html

UUID_NAME = re.compile(r"^[0-9a-f]{32}\.(mp4|avi|mov|mkv|webm)$")


@pytest.mark.parametrize(
    "raw_name, expected_ext",
    [
        ("video.mp4", ".mp4"),
        ("CLIP.MP4", ".mp4"),
        ("traffic.final.webm", ".webm"),
        ("../../evil.mov", ".mov"),
        ("..\\..\\evil.avi", ".avi"),
        ("C:\\Windows\\System32\\evil.mkv", ".mkv"),
        ("/etc/cron.d/evil.mp4", ".mp4"),
    ],
)
def test_get_safe_extension_accepts_allowed_extensions(raw_name: str, expected_ext: str) -> None:
    """Valid video extensions are lowercased and accepted regardless of path prefixes."""
    assert get_safe_extension(raw_name) == expected_ext


@pytest.mark.parametrize(
    "raw_name",
    [
        "evil.exe",
        "evil.mp4.exe",
        "noextension",
        "",
        ".mp4",
        "evil.mp4.",
        "evil.mp4\x00.exe",
        "../../evil.py",
    ],
)
def test_get_safe_extension_rejects_disallowed_or_missing(raw_name: str) -> None:
    """Disallowed, missing, or spoofed extensions raise ValueError."""
    with pytest.raises(ValueError):
        get_safe_extension(raw_name)


def test_naive_join_escapes_upload_dir(tmp_path: Path) -> None:
    """Documents the original vulnerability: joining raw client filenames escapes upload_dir."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    assert not (upload_dir / "../../evil.mp4").resolve().is_relative_to(upload_dir.resolve())


@pytest.mark.parametrize(
    "raw_name",
    [
        "../../evil.mp4",
        "..\\..\\..\\evil.mp4",
        "/absolute/evil.mov",
        "C:\\Windows\\evil.mkv",
        "normal clip.webm",
        "<script>alert(1)</script>.avi",
    ],
)
def test_build_safe_upload_path_stays_inside_upload_dir(tmp_path: Path, raw_name: str) -> None:
    """Generated upload path uses a UUID4 hex filename strictly inside upload_dir."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    safe_path = build_safe_upload_path(upload_dir, raw_name)
    assert safe_path.resolve().parent == upload_dir.resolve()
    assert UUID_NAME.match(safe_path.name)

    safe_path.write_bytes(b"data")
    assert [x.name for x in upload_dir.iterdir()] == [safe_path.name]
    assert sorted(x.name for x in tmp_path.iterdir()) == ["uploads"]


def test_build_safe_upload_path_generates_unique_names(tmp_path: Path) -> None:
    """Two uploads with identical client filenames receive distinct UUID filenames."""
    p1 = build_safe_upload_path(tmp_path, "clip.mp4")
    p2 = build_safe_upload_path(tmp_path, "clip.mp4")
    assert p1 != p2


def test_build_safe_upload_path_rejects_disallowed_extension(tmp_path: Path) -> None:
    """Disallowed extensions raise ValueError without creating any files."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    with pytest.raises(ValueError):
        build_safe_upload_path(upload_dir, "payload.exe")
    assert list(upload_dir.iterdir()) == []


def test_build_safe_upload_path_respects_custom_allowlist(tmp_path: Path) -> None:
    """Custom extension allowlists restrict accepted extensions accordingly."""
    with pytest.raises(ValueError):
        build_safe_upload_path(tmp_path, "a.mov", allowed_extensions={".mp4"})


@pytest.mark.parametrize(
    "raw_name, expected",
    [
        ("../../evil.mp4", "evil.mp4"),
        ("C:\\Users\\me\\clip.mp4", "clip.mp4"),
        ("a\x00b\x1f\u202ec.mp4", "abc.mp4"),
        ("", "uploaded_video"),
        ("   ", "uploaded_video"),
        ("..", "uploaded_video"),
    ],
)
def test_sanitize_display_name(raw_name: str, expected: str) -> None:
    """Display names strip paths, control characters, and empty/dot segments."""
    assert sanitize_display_name(raw_name) == expected


def test_sanitize_display_name_truncates_long_names() -> None:
    """Excessively long filenames are truncated to max_length."""
    assert len(sanitize_display_name("a" * 300 + ".mp4")) == 120


def test_escape_html_basic_and_unicode() -> None:
    """HTML special characters are escaped while Unicode arrows and None/int behave cleanly."""
    assert escape_html('<script>alert("x")</script>') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"
    assert escape_html("Tom & Jerry's") == "Tom &amp; Jerry&#x27;s"
    assert escape_html(42) == "42"
    assert escape_html(None) == ""
    assert escape_html("A→B: 3 | B→A: 1") == "A→B: 3 | B→A: 1"


def test_kpi_card_html_preserves_markup_and_escapes_payloads() -> None:
    """KPI card preserves exact CSS structure for benign inputs and escapes HTML payloads."""
    benign = kpi_card_html("People", "1 / 2", "Active / Unique")
    assert (
        benign
        == '<div class="kpi-card"><div class="kpi-label">People</div><div class="kpi-value">1 / 2</div><div class="kpi-sub">Active / Unique</div></div>'
    )

    malicious = kpi_card_html("<img src=x onerror=alert(1)>", "0", "A→B: 2 | B→A: 1")
    assert "<img" not in malicious
    assert "&lt;img src=x onerror=alert(1)&gt;" in malicious
    assert "A→B: 2 | B→A: 1" in malicious


def test_hero_header_html_escapes_dynamic_fields_and_gpu_pill() -> None:
    """Hero header escapes title/subtitle/device/status and toggles pill-gpu vs pill-cpu."""
    out_gpu = hero_header_html(
        "Video Analysis & Export Studio",
        "Upload videos",
        "GPU: <RTX>",
        "Loaded <script>alert(1)</script>.mp4",
        True,
    )
    assert "<script>" not in out_gpu
    assert "Video Analysis &amp; Export Studio" in out_gpu
    assert '<div class="hero-header">' in out_gpu
    assert 'class="status-pill pill-gpu"' in out_gpu
    assert "● GPU: &lt;RTX&gt;" in out_gpu
    assert "◉ Loaded &lt;script&gt;alert(1)&lt;/script&gt;.mp4" in out_gpu

    out_cpu = hero_header_html("Title", "Sub", "CPU", "Ready", False)
    assert 'class="status-pill pill-cpu"' in out_cpu


def test_activity_item_html_escapes_message_and_preserves_classes() -> None:
    """Activity item escapes injected markup and keeps crossing/non-crossing CSS classes."""
    crossing = activity_item_html(
        12,
        3.456,
        "LINE_CROSSING",
        "#3 (person) crossed '<b>Gate</b>' [A->B, Moving Up]",
    )
    assert '<div class="activity-item activity-crossing">' in crossing
    assert "Frame 12 · 3.46s · LINE_CROSSING" in crossing
    assert "<b>" not in crossing
    assert "&lt;b&gt;Gate&lt;/b&gt;" in crossing
    assert "&#x27;" in crossing
    assert "A-&gt;B" in crossing

    new_track = activity_item_html(1, 0.1, "TRACK_NEW", "Track entered")
    assert '<div class="activity-item ">' in new_track


def test_get_safe_extension_none_uses_defaults() -> None:
    """Passing allowed_extensions=None explicitly uses the default video allowlist."""
    assert get_safe_extension("sample.mp4", allowed_extensions=None) == ".mp4"
    with pytest.raises(ValueError):
        get_safe_extension("malware.exe", allowed_extensions=None)


@pytest.mark.parametrize(
    "empty_policy",
    [
        [],
        set(),
        (),
        [""],
        ["   "],
        ["mp4"],
    ],
)
def test_get_safe_extension_empty_allowlist_rejects_all(empty_policy) -> None:
    """An explicitly empty or invalid allowlist must reject every upload (never fall back to defaults)."""
    with pytest.raises(ValueError):
        get_safe_extension("clip.mp4", allowed_extensions=empty_policy)


def test_get_safe_extension_empty_generator_rejects_all(tmp_path: Path) -> None:
    """An empty generator behaves identically to an empty list and blocks uploads."""
    with pytest.raises(ValueError):
        build_safe_upload_path(tmp_path, "clip.mp4", allowed_extensions=(x for x in ()))


def test_get_safe_extension_rejects_unexpected_inputs() -> None:
    """Unexpected filename or allowlist types and embedded null bytes raise ValueError."""
    for bad_name in (None, 123, b"clip.mp4", "evil\x00.mp4"):
        with pytest.raises(ValueError):
            get_safe_extension(bad_name)
    with pytest.raises(ValueError):
        get_safe_extension("clip.mp4", allowed_extensions=".mp4")  # single str, not collection
    assert get_safe_extension(Path("nested/folder/clip.mov")) == ".mov"


def test_compute_upload_identity_distinguishes_distinct_uploads() -> None:
    """Upload identity differentiates content/file_id without leaking raw client filenames."""
    id_a = compute_upload_identity(b"video-bytes-1", file_id="f1")
    id_b = compute_upload_identity(b"video-bytes-2", file_id="f1")
    id_c = compute_upload_identity(b"video-bytes-1", file_id="f2")
    assert id_a != id_b
    assert id_a != id_c
    assert compute_upload_identity(b"video-bytes-1", file_id="f1") == id_a


def test_cleanup_temp_dir_safety_guards(tmp_path: Path) -> None:
    """Temp cleanup deletes only inactive visiontrack_* dirs strictly inside the OS temp root."""
    import tempfile

    # Refuse nested directory below OS temp root (cleanup allows direct children only)
    non_temp = tmp_path / "visiontrack_not_in_temp"
    non_temp.mkdir()
    assert cleanup_temp_dir(non_temp) is False
    assert non_temp.exists()

    # Create real managed temp dir and confirm active protection + inactive deletion
    tdir = Path(tempfile.mkdtemp(prefix="visiontrack_"))
    try:
        active_file = tdir / "clip.mp4"
        active_file.write_bytes(b"mp4")
        assert cleanup_temp_dir(tdir, active_paths=[active_file]) is False
        assert tdir.exists()

        # Refuse non-prefixed dir in temp root
        other = Path(tempfile.mkdtemp(prefix="otherapp_"))
        try:
            assert cleanup_temp_dir(other) is False
            assert other.exists()
        finally:
            other.rmdir()

        assert cleanup_temp_dir(tdir, active_paths=[]) is True
        assert not tdir.exists()
    finally:
        if tdir.exists():
            import shutil

            shutil.rmtree(tdir, ignore_errors=True)
