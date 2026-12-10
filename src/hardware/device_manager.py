"""Unified device manager for BioChain-Net V2.0 (Ascend NPU -> ROCm -> CUDA -> CPU)."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass(frozen=True)
class DeviceInfo:
    backend: str
    device: torch.device
    name: str
    amp_dtype: torch.dtype
    vram_total_mb: Optional[float] = None


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
        return hasattr(torch, "npu") and bool(torch.npu.is_available())
    except Exception:
        return False


def _has_rocm() -> bool:
    return bool(torch.cuda.is_available()) and getattr(torch.version, "hip", None) is not None


def _has_cuda() -> bool:
    return bool(torch.cuda.is_available()) and getattr(torch.version, "hip", None) is None


class DeviceManager:
    """Selects optimal accelerator and AMP context without custom C++/CUDA kernels."""

    def __init__(
        self,
        priority: Optional[list[str]] = None,
        device_index: int = 0,
        amp_dtype_name: str = "bfloat16",
        cpu_threads: int = 12,
    ) -> None:
        self.priority = priority or ["npu", "rocm", "cuda", "cpu"]
        self.device_index = device_index
        self.amp_dtype_name = amp_dtype_name
        self.cpu_threads = cpu_threads
        self.info = self._detect()

    def _resolve_amp_dtype(self, backend: str) -> torch.dtype:
        if backend == "cpu":
            return torch.bfloat16 if self.amp_dtype_name == "bfloat16" else torch.float32
        if self.amp_dtype_name == "bfloat16":
            if backend in ("rocm", "cuda"):
                if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                    return torch.bfloat16
                return torch.float16
            return torch.bfloat16
        if self.amp_dtype_name == "float16":
            return torch.float16
        return torch.float32

    def _detect(self) -> DeviceInfo:
        for candidate in self.priority:
            if candidate == "npu" and _has_npu():
                dev = torch.device(f"npu:{self.device_index}")
                name = torch.npu.get_device_name(self.device_index)
                return DeviceInfo("npu", dev, str(name), self._resolve_amp_dtype("npu"))
            if candidate == "rocm" and _has_rocm():
                dev = torch.device(f"cuda:{self.device_index}")
                props = torch.cuda.get_device_properties(self.device_index)
                return DeviceInfo(
                    "rocm",
                    dev,
                    props.name,
                    self._resolve_amp_dtype("rocm"),
                    vram_total_mb=round(props.total_memory / (1024.0 * 1024.0), 1),
                )
            if candidate == "cuda" and _has_cuda():
                dev = torch.device(f"cuda:{self.device_index}")
                props = torch.cuda.get_device_properties(self.device_index)
                return DeviceInfo(
                    "cuda",
                    dev,
                    props.name,
                    self._resolve_amp_dtype("cuda"),
                    vram_total_mb=round(props.total_memory / (1024.0 * 1024.0), 1),
                )
            if candidate == "cpu":
                torch.set_num_threads(max(1, self.cpu_threads))
                return DeviceInfo("cpu", torch.device("cpu"), "CPU", torch.float32)

        torch.set_num_threads(max(1, self.cpu_threads))
        return DeviceInfo("cpu", torch.device("cpu"), "CPU", torch.float32)

    def autocast(self, enabled: bool = True) -> Any:
        if not enabled or self.info.amp_dtype == torch.float32:
            return nullcontext()
        if self.info.backend == "npu":
            return torch.autocast(device_type="npu", dtype=self.info.amp_dtype)
        if self.info.backend in ("rocm", "cuda"):
            return torch.autocast(device_type="cuda", dtype=self.info.amp_dtype)
        return torch.autocast(device_type="cpu", dtype=self.info.amp_dtype)

    def synchronize(self) -> None:
        if self.info.backend == "npu":
            torch.npu.synchronize()
        elif self.info.backend in ("rocm", "cuda"):
            torch.cuda.synchronize()

    def peak_memory_mb(self) -> float:
        if self.info.backend == "npu" and hasattr(torch.npu, "max_memory_allocated"):
            return float(torch.npu.max_memory_allocated(self.info.device)) / (1024.0 * 1024.0)
        if self.info.backend in ("rocm", "cuda"):
            return float(torch.cuda.max_memory_allocated(self.info.device)) / (1024.0 * 1024.0)
        return 0.0

    def reset_peak_memory(self) -> None:
        if self.info.backend == "npu" and hasattr(torch.npu, "reset_peak_memory_stats"):
            torch.npu.reset_peak_memory_stats(self.info.device)
        elif self.info.backend in ("rocm", "cuda"):
            torch.cuda.reset_peak_memory_stats(self.info.device)
