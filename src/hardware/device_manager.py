"""统一硬件探测、张量迁移与跨后端稀疏基础算子封装.

按以下优先级自动绑定算力设备：
1. 华为昇腾 NPU (`torch_npu`)
2. AMD ROCm GPU (`torch.cuda.is_available()` 且 `torch.version.hip` 非空，适配 Radeon 8060S 等)
3. 标准 CUDA GPU（兼容研发迁移）
4. Windows 消费级 AMD GPU (`torch_directml`)
5. 多核 CPU 兜底（自动配置物理核心并行线程，适配 Ryzen AI MAX+ 392 Zen 5 等）
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import os
import platform

import torch


def load_simple_yaml(path: str | Path) -> Dict[str, Any]:
    """加载 YAML 配置文件；优先使用 PyYAML，缺失时回退至内置轻量解析器."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except ImportError:
        return _parse_minimal_yaml(text)


def _parse_scalar(val: str) -> Any:
    val = val.strip()
    if val.lower() in ("true", "yes"):
        return True
    if val.lower() in ("false", "no"):
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def _parse_minimal_yaml(text: str) -> Dict[str, Any]:
    """内置缩进式 YAML 子集解析器，保障零第三方依赖场景亦可读取配置."""
    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Any]] = [(-1, root)]
    lines = text.splitlines()

    for idx, raw_line in enumerate(lines):
        # 去除行内注释
        line_no_comment = raw_line.split("#", 1)[0].rstrip()
        if not line_no_comment.strip():
            continue
        indent = len(line_no_comment) - len(line_no_comment.lstrip(" "))
        stripped = line_no_comment.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if stripped.startswith("- "):
            item_val = _parse_scalar(stripped[2:])
            if isinstance(parent, list):
                parent.append(item_val)
            continue

        if ":" in stripped:
            key, rest = stripped.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            if rest:
                if isinstance(parent, dict):
                    parent[key] = _parse_scalar(rest)
            else:
                # 预判下一非空行是否为列表
                next_is_list = False
                for next_raw in lines[idx + 1 :]:
                    nxt = next_raw.split("#", 1)[0].strip()
                    if not nxt:
                        continue
                    next_is_list = nxt.startswith("- ")
                    break
                container: Any = [] if next_is_list else {}
                if isinstance(parent, dict):
                    parent[key] = container
                stack.append((indent, container))
    return root


@dataclass(frozen=True)
class DeviceInfo:
    """绑定的算力设备元信息."""

    backend: str  # "npu" | "rocm" | "cuda" | "directml" | "cpu"
    device_name: str
    torch_device: Any
    dtype: torch.dtype
    total_memory_mb: Optional[float] = None
    driver_or_runtime: str = ""


class DeviceManager:
    """跨昇腾 NPU / AMD ROCm / DirectML / 多核 CPU 的统一硬件管理器."""

    DTYPE_MAP = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        force_backend: Optional[str] = None,
        cpu_threads: Optional[int] = None,
    ) -> None:
        cfg: Dict[str, Any] = {}
        if config_path is not None and Path(config_path).exists():
            cfg = load_simple_yaml(config_path)

        dev_cfg = cfg.get("device", {})
        mem_cfg = cfg.get("memory", {})

        self.priority: List[str] = (
            [force_backend.lower()]
            if force_backend
            else [str(x).lower() for x in dev_cfg.get("priority", ["npu", "rocm", "cuda", "directml", "cpu"])]
        )
        self.device_index: int = int(dev_cfg.get("preferred_device_index", 0))
        self.cpu_threads: int = int(cpu_threads or dev_cfg.get("cpu_threads", max(1, (os.cpu_count() or 4) // 2)))
        dtype_name = str(dev_cfg.get("dtype", "float32")).lower()
        self.dtype: torch.dtype = self.DTYPE_MAP.get(dtype_name, torch.float32)

        self.block_size: int = int(mem_cfg.get("block_size", 4096))
        self.max_blocks: int = int(mem_cfg.get("max_blocks", 25))
        self.top_k_synapses: int = int(mem_cfg.get("top_k_synapses", 64))
        self.vram_soft_limit_mb: float = float(mem_cfg.get("vram_soft_limit_mb", 12288))

        self.info: DeviceInfo = self._probe_and_bind()

    @property
    def device(self) -> Any:
        return self.info.torch_device

    @property
    def backend(self) -> str:
        return self.info.backend

    def _probe_and_bind(self) -> DeviceInfo:
        for candidate in self.priority:
            if candidate == "npu":
                info = self._try_ascend_npu()
                if info is not None:
                    return info
            elif candidate == "rocm":
                info = self._try_amd_rocm()
                if info is not None:
                    return info
            elif candidate == "cuda":
                info = self._try_cuda()
                if info is not None:
                    return info
            elif candidate == "directml":
                info = self._try_directml()
                if info is not None:
                    return info
            elif candidate == "cpu":
                return self._bind_cpu()

        return self._bind_cpu()

    def _try_ascend_npu(self) -> Optional[DeviceInfo]:
        try:
            import torch_npu  # type: ignore  # noqa: F401

            npu_mod = getattr(torch, "npu", None)
            if npu_mod is not None and npu_mod.is_available():
                idx = min(self.device_index, max(0, npu_mod.device_count() - 1))
                dev = torch.device(f"npu:{idx}")
                npu_mod.set_device(dev)
                name = npu_mod.get_device_name(idx) if hasattr(npu_mod, "get_device_name") else f"Ascend NPU:{idx}"
                return DeviceInfo(
                    backend="npu",
                    device_name=str(name),
                    torch_device=dev,
                    dtype=self.dtype,
                    driver_or_runtime="Ascend CANN / torch_npu",
                )
        except Exception:
            return None
        return None

    def _try_amd_rocm(self) -> Optional[DeviceInfo]:
        try:
            hip_ver = getattr(torch.version, "hip", None)
            if hip_ver and torch.cuda.is_available():
                idx = min(self.device_index, max(0, torch.cuda.device_count() - 1))
                dev = torch.device(f"cuda:{idx}")
                props = torch.cuda.get_device_properties(idx)
                total_mb = getattr(props, "total_memory", 0) / (1024 * 1024)
                return DeviceInfo(
                    backend="rocm",
                    device_name=str(props.name),
                    torch_device=dev,
                    dtype=self.dtype,
                    total_memory_mb=round(total_mb, 2) if total_mb else None,
                    driver_or_runtime=f"ROCm HIP {hip_ver}",
                )
        except Exception:
            return None
        return None

    def _try_cuda(self) -> Optional[DeviceInfo]:
        try:
            hip_ver = getattr(torch.version, "hip", None)
            if not hip_ver and torch.cuda.is_available():
                idx = min(self.device_index, max(0, torch.cuda.device_count() - 1))
                dev = torch.device(f"cuda:{idx}")
                props = torch.cuda.get_device_properties(idx)
                total_mb = getattr(props, "total_memory", 0) / (1024 * 1024)
                return DeviceInfo(
                    backend="cuda",
                    device_name=str(props.name),
                    torch_device=dev,
                    dtype=self.dtype,
                    total_memory_mb=round(total_mb, 2) if total_mb else None,
                    driver_or_runtime=f"CUDA {torch.version.cuda}",
                )
        except Exception:
            return None
        return None

    def _try_directml(self) -> Optional[DeviceInfo]:
        try:
            import torch_directml  # type: ignore

            if torch_directml.is_available():
                count = torch_directml.device_count()
                idx = min(self.device_index, max(0, count - 1))
                dev = torch_directml.device(idx)
                name = torch_directml.device_name(idx) if hasattr(torch_directml, "device_name") else f"DirectML:{idx}"
                return DeviceInfo(
                    backend="directml",
                    device_name=str(name),
                    torch_device=dev,
                    dtype=self.dtype,
                    driver_or_runtime="Windows DirectML",
                )
        except Exception:
            return None
        return None

    def _bind_cpu(self) -> DeviceInfo:
        try:
            if self.cpu_threads > 0:
                torch.set_num_threads(self.cpu_threads)
        except Exception:
            pass
        cpu_name = platform.processor() or "Multi-Core CPU"
        return DeviceInfo(
            backend="cpu",
            device_name=cpu_name,
            torch_device=torch.device("cpu"),
            dtype=self.dtype,
            driver_or_runtime=f"PyTorch {torch.__version__} (threads={torch.get_num_threads()})",
        )

    def to_device(self, tensor: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """将张量安全迁移至目标算力后端."""
        if dtype is not None:
            return tensor.to(device=self.device, dtype=dtype)
        return tensor.to(device=self.device)

    def zeros(self, shape: Tuple[int, ...], dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype or self.dtype, device=self.device)

    def full(self, shape: Tuple[int, ...], fill_value: float | int, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        return torch.full(shape, fill_value, dtype=dtype or self.dtype, device=self.device)

    def safe_topk(self, values: torch.Tensor, k: int, dim: int = -1) -> Tuple[torch.Tensor, torch.Tensor]:
        """兼容 DirectML / NPU / ROCm 的安全 Top-K 算子."""
        actual_k = max(1, min(k, values.size(dim)))
        try:
            return torch.topk(values, k=actual_k, dim=dim, largest=True, sorted=True)
        except RuntimeError:
            # 个别异构后端特定维度回退至 CPU 执行索引再拷回
            vals_cpu, idx_cpu = torch.topk(values.cpu(), k=actual_k, dim=dim, largest=True, sorted=True)
            return vals_cpu.to(self.device), idx_cpu.to(self.device)

    def safe_scatter_add_1d(
        self, target: torch.Tensor, indices: torch.Tensor, src: torch.Tensor
    ) -> torch.Tensor:
        """跨后端兼容的一维脉冲电流汇聚算子（自动过滤负索引槽位）."""
        valid_mask = (indices >= 0) & (indices < target.numel())
        if not bool(valid_mask.any()):
            return target
        valid_idx = indices[valid_mask].long()
        valid_src = src[valid_mask].to(dtype=target.dtype)
        try:
            target.scatter_add_(0, valid_idx, valid_src)
            return target
        except RuntimeError:
            out_cpu = target.cpu()
            out_cpu.scatter_add_(0, valid_idx.cpu(), valid_src.cpu())
            return out_cpu.to(self.device)

    def synchronize(self) -> None:
        """同步异步计算队列，用于精确计时与显存统计."""
        if self.backend == "npu" and hasattr(torch, "npu"):
            torch.npu.synchronize()
        elif self.backend in ("rocm", "cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def memory_allocated_mb(self) -> float:
        """返回当前后端已分配显存（MB）；CPU / DirectML 返回受管张量估算或 0."""
        if self.backend == "npu" and hasattr(torch, "npu"):
            return round(torch.npu.memory_allocated() / (1024 * 1024), 3)
        if self.backend in ("rocm", "cuda") and torch.cuda.is_available():
            return round(torch.cuda.memory_allocated() / (1024 * 1024), 3)
        return 0.0

    def summary(self) -> Dict[str, Any]:
        return {
            "backend": self.info.backend,
            "device_name": self.info.device_name,
            "torch_device": str(self.info.torch_device),
            "dtype": str(self.info.dtype),
            "total_memory_mb": self.info.total_memory_mb,
            "runtime": self.info.driver_or_runtime,
            "block_size": self.block_size,
            "top_k_synapses": self.top_k_synapses,
        }
