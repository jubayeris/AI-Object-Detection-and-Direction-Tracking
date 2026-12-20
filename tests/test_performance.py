"""Unit tests for hardware capability diagnostics, device resolution, and FPSCounter."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from utils import performance as perf


def test_resolve_device_cpu_and_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    """resolve_device honors explicit cpu and falls back safely when CUDA is absent."""
    fake_torch_no_cuda = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(perf, "torch", fake_torch_no_cuda)
    assert perf.resolve_device("cpu") == "cpu"
    assert perf.resolve_device("cuda") == "cpu"
    assert perf.resolve_device("auto") == "cpu"

    fake_torch_cuda = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setattr(perf, "torch", fake_torch_cuda)
    assert perf.resolve_device("cpu") == "cpu"
    assert perf.resolve_device("cuda") == "cuda:0"
    assert perf.resolve_device("AUTO") == "cuda:0"


def test_get_system_capabilities_consistent_with_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    """recommended_device matches resolve_device('auto') on both CPU and CUDA paths."""
    fake_torch_no_cuda = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(perf, "torch", fake_torch_no_cuda)
    caps = perf.get_system_capabilities()
    assert caps.cuda_available is False
    assert caps.fp16_supported is False
    assert caps.recommended_device == perf.resolve_device("auto") == "cpu"
    assert caps.ram_total_gb > 0
    assert caps.cpu_count >= 1


def test_get_runtime_memory_stats_and_clear_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Memory telemetry returns expected keys and clear_gpu_memory runs safely without CUDA."""
    fake_torch_no_cuda = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(perf, "torch", fake_torch_no_cuda)
    stats = perf.get_runtime_memory_stats()
    for key in (
        "cpu_percent",
        "ram_used_gb",
        "ram_total_gb",
        "ram_percent",
        "vram_allocated_mb",
        "vram_reserved_mb",
        "vram_total_mb",
    ):
        assert key in stats
    assert stats["vram_allocated_mb"] == 0.0
    perf.clear_gpu_memory()


def test_fps_counter_lifecycle_and_reset() -> None:
    """FPSCounter tracks frames, latency, rolling FPS, and resets cleanly."""
    meter = perf.FPSCounter(window_size=5)
    assert meter.fps == 0.0
    assert meter.avg_latency_ms == 0.0
    assert meter.total_frames == 0

    for _ in range(4):
        t0 = meter.start_frame()
        time.sleep(0.01)
        meter.end_frame(t0)

    assert meter.total_frames == 4
    assert meter.fps > 0.0
    assert meter.avg_latency_ms >= 5.0

    meter.reset()
    assert meter.total_frames == 0
    assert meter.fps == 0.0
    assert meter.avg_latency_ms == 0.0
