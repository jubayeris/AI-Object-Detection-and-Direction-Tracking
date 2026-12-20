"""Session lifecycle helpers for live detection stability and safe shutdown cleanup."""

from __future__ import annotations

import atexit
import threading
import weakref
from pathlib import Path
from typing import Any, Callable, List, MutableMapping, Optional, Set, Tuple

from utils.security import cleanup_temp_dir

_REGISTRY_LOCK = threading.Lock()
_OPEN_CLOSEABLES: "weakref.WeakSet[Any]" = weakref.WeakSet()
_TEMP_DIRS: Set[str] = set()
_ATEXIT_REGISTERED = False


def _close_quietly(obj: Any) -> None:
    for method_name in ("close", "release"):
        method = getattr(obj, method_name, None)
        if callable(method):
            try:
                method()
            except Exception:
                pass
            return


def register_resource(obj: Any) -> Any:
    """Track an open capture/writer/stream resource for best-effort cleanup at process exit."""
    global _ATEXIT_REGISTERED
    with _REGISTRY_LOCK:
        _OPEN_CLOSEABLES.add(obj)
        if not _ATEXIT_REGISTERED:
            atexit.register(cleanup_registered_resources)
            _ATEXIT_REGISTERED = True
    return obj


def register_temp_dir(path: Path | str) -> str:
    """Track an app-created temporary upload directory for safe cleanup at process exit."""
    global _ATEXIT_REGISTERED
    norm = str(Path(path).resolve())
    with _REGISTRY_LOCK:
        _TEMP_DIRS.add(norm)
        if not _ATEXIT_REGISTERED:
            atexit.register(cleanup_registered_resources)
            _ATEXIT_REGISTERED = True
    return norm


def unregister_temp_dir(path: Optional[Path | str]) -> None:
    if not path:
        return
    try:
        norm = str(Path(path).resolve())
    except OSError:
        return
    with _REGISTRY_LOCK:
        _TEMP_DIRS.discard(norm)


def cleanup_registered_resources() -> None:
    """Close tracked handles and remove tracked temporary upload directories on shutdown."""
    with _REGISTRY_LOCK:
        handles: List[Any] = list(_OPEN_CLOSEABLES)
        _OPEN_CLOSEABLES.clear()
        temp_dirs = list(_TEMP_DIRS)
        _TEMP_DIRS.clear()
    for handle in handles:
        _close_quietly(handle)
    for tdir in temp_dirs:
        cleanup_temp_dir(tdir)


def request_live_start(state: MutableMapping[str, Any], camera_index: int) -> None:
    """Transition live detection into running state and flag session reset only on start/switch."""
    was_running = bool(state.get("live_running", False))
    active_cam = state.get("live_active_camera_index")
    if not was_running or active_cam != camera_index:
        state["live_needs_reset"] = True
    state["live_running"] = True
    state["status_text"] = "Live Webcam Active"


def request_live_stop(state: MutableMapping[str, Any]) -> None:
    """Stop live detection and clear reset flags cleanly."""
    state["live_running"] = False
    state["live_needs_reset"] = False
    state["live_active_camera_index"] = None
    state["live_active_camera_spec"] = None
    state["status_text"] = "Camera Stopped"


def consume_live_reset_flag(
    state: MutableMapping[str, Any],
    camera_spec: Tuple[int, int, int, int],
) -> bool:
    """Return True if the live pipeline should reset for this run, then clear the flag.

    ``camera_spec`` is ``(camera_index, width, height, fps)``. Changing visualization overlay
    toggles does NOT trigger a reset or camera reopen.
    """
    needs_reset = bool(state.get("live_needs_reset", False))
    prev_spec = state.get("live_active_camera_spec")
    state["live_needs_reset"] = False
    state["live_active_camera_index"] = camera_spec[0]
    state["live_active_camera_spec"] = camera_spec
    if needs_reset or prev_spec != camera_spec:
        return True
    return False


def should_throttle_metrics_update(
    last_update_time: float,
    now: float,
    min_interval_sec: float = 0.25,
) -> bool:
    """Return True when the UI telemetry panel should refresh (at most ~4 Hz by default)."""
    return (now - last_update_time) >= max(0.0, float(min_interval_sec))


def reset_analytics_video_state(
    state: MutableMapping[str, Any],
    close_resources: Optional[Callable[[], None]] = None,
) -> bool:
    """Close active video handles and clear resumable/stale export state on analytics reset.

    Preserves ``video_input_path`` so users can cleanly restart processing from frame 0
    without mismatched tracking IDs/counts or leaked FFmpeg writer handles.
    """
    prev_state = state.get("video_state")
    had_writer = state.get("video_writer") is not None
    if prev_state in ("running", "paused", "completed") or had_writer:
        try:
            if callable(close_resources):
                close_resources()
        finally:
            state["video_state"] = "idle"
            state["video_cursor"] = 0
            state["video_output_path"] = None
            state["video_replay_autoplay"] = False
        return True
    return False
