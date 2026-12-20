"""Hardware monitoring, CUDA diagnostics, and real-time FPS tracking."""

from __future__ import annotations

import gc
import platform
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

import psutil

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@dataclass
class SystemCapabilities:
    """Snapshot of host hardware and PyTorch CUDA acceleration support."""

    os_name: str
    cpu_count: int
    ram_total_gb: float
    cuda_available: bool
    cuda_device_name: str
    cuda_vram_total_mb: float
    cuda_version: str
    fp16_supported: bool
    recommended_device: str


def get_system_capabilities() -> SystemCapabilities:
    """Inspect CPU, RAM, and NVIDIA CUDA GPU availability safely."""
    mem = psutil.virtual_memory()
    ram_gb = round(mem.total / (1024**3), 2)
    cpu_count = psutil.cpu_count(logical=True) or 1

    cuda_available = False
    device_name = "CPU Only"
    vram_total_mb = 0.0
    cuda_version = "N/A"
    fp16_supported = False

    if torch is not None and torch.cuda.is_available():
        try:
            cuda_available = True
            props = torch.cuda.get_device_properties(0)
            device_name = props.name
            vram_total_mb = round(props.total_memory / (1024**2), 1)
            cuda_version = str(torch.version.cuda or "Unknown")
            # Tensor Cores / native FP16 are supported on Volta (CC >= 7.0), including RTX 4050 (CC 8.9)
            fp16_supported = props.major >= 7
        except Exception:
            cuda_available = False

    return SystemCapabilities(
        os_name=f"{platform.system()} {platform.release()}",
        cpu_count=cpu_count,
        ram_total_gb=ram_gb,
        cuda_available=cuda_available,
        cuda_device_name=device_name,
        cuda_vram_total_mb=vram_total_mb,
        cuda_version=cuda_version,
        fp16_supported=fp16_supported,
        recommended_device="cuda:0" if cuda_available else "cpu",
    )


def resolve_device(preference: str = "auto") -> str:
    """Resolve user device preference ('auto', 'cuda', 'cpu') into a valid PyTorch device string."""
    pref = (preference or "auto").strip().lower()
    cuda_ok = bool(torch is not None and torch.cuda.is_available())
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        return "cuda:0" if cuda_ok else "cpu"
    return "cuda:0" if cuda_ok else "cpu"


def get_runtime_memory_stats() -> Dict[str, float]:
    """Return current process RAM and CUDA VRAM usage statistics."""
    vm = psutil.virtual_memory()
    stats: Dict[str, float] = {
        "cpu_percent": float(psutil.cpu_percent(interval=None)),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_percent": float(vm.percent),
        "vram_allocated_mb": 0.0,
        "vram_reserved_mb": 0.0,
        "vram_total_mb": 0.0,
    }
    if torch is not None and torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            stats["vram_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024**2), 1)
            stats["vram_reserved_mb"] = round(torch.cuda.memory_reserved(0) / (1024**2), 1)
            stats["vram_total_mb"] = round(props.total_memory / (1024**2), 1)
        except Exception:
            pass
    return stats


def clear_gpu_memory() -> None:
    """Release unused cached CUDA memory and run Python garbage collection."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


class FPSCounter:
    """Sliding-window FPS and per-frame latency meter."""

    def __init__(self, window_size: int = 30) -> None:
        self._window_size = max(2, window_size)
        self._timestamps: Deque[float] = deque(maxlen=self._window_size)
        self._frame_times_ms: Deque[float] = deque(maxlen=self._window_size)
        self._last_start: Optional[float] = None
        self._total_frames: int = 0

    def reset(self) -> None:
        self._timestamps.clear()
        self._frame_times_ms.clear()
        self._last_start = None
        self._total_frames = 0

    def start_frame(self) -> float:
        now = time.perf_counter()
        self._last_start = now
        return now

    def end_frame(self, start_time: Optional[float] = None) -> float:
        now = time.perf_counter()
        t0 = start_time if start_time is not None else self._last_start
        if t0 is not None:
            self._frame_times_ms.append((now - t0) * 1000.0)
        self._timestamps.append(now)
        self._total_frames += 1
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._timestamps) >= 2:
            elapsed = self._timestamps[-1] - self._timestamps[0]
            if elapsed > 1e-6:
                return (len(self._timestamps) - 1) / elapsed
        if self._frame_times_ms:
            avg_ms = sum(self._frame_times_ms) / len(self._frame_times_ms)
            if avg_ms > 1e-3:
                return 1000.0 / avg_ms
        return 0.0

    @property
    def avg_latency_ms(self) -> float:
        if not self._frame_times_ms:
            return 0.0
        return sum(self._frame_times_ms) / len(self._frame_times_ms)

    @property
    def total_frames(self) -> int:
        return self._total_frames
