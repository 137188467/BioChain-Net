"""可学习字符嵌入 (Learnable Character Embedding)。

端到端纯神经表示的基础：raw 字符神经元 ID → 稠密可学习向量，由监督梯度训练，
取代规则特征 one-hot。繁体/全角/emoji/生僻字共用同一张嵌入表，等价性由数据学习，
不做任何规则归一化或硬编码特征。随词表分块扩容，参数随检查点持久化。
"""

from __future__ import annotations

from typing import List, Optional
import torch


class CharEmbedding:
    """按神经元 ID 索引的可学习嵌入表 [capacity, dim]，梯度端到端训练."""

    def __init__(self, capacity: int, dim: int = 64,
                 device: Optional[torch.device] = None, lr: float = 1e-3) -> None:
        self.dim = dim
        self.lr = lr
        self.device = device or torch.device("cpu")
        self.capacity = capacity
        self.weight = torch.zeros(capacity, dim, device=self.device, requires_grad=True)
        with torch.no_grad():
            self.weight.normal_(0.0, 0.1)
        self._opt_steps = 0

    def parameters(self) -> List[torch.Tensor]:
        return [self.weight]

    def expand_capacity(self, old_capacity: int, new_capacity: int) -> None:
        if new_capacity <= self.capacity:
            return
        extra = new_capacity - self.capacity
        add = torch.zeros(extra, self.dim, device=self.device)
        with torch.no_grad():
            add.normal_(0.0, 0.1)
        merged = torch.cat([self.weight.detach(), add], dim=0)
        self.weight = merged.requires_grad_(True)
        self.capacity = new_capacity

    def lookup(self, neuron_ids: torch.Tensor) -> torch.Tensor:
        """[n] 神经元 ID → [n, dim] 可微嵌入（梯度回传到嵌入表）."""
        if neuron_ids.numel() == 0:
            return torch.zeros(0, self.dim, device=self.device)
        return self.weight[neuron_ids]

    def state_dict(self) -> dict:
        return {"dim": self.dim, "weight": self.weight.detach().cpu(),
                "steps": self._opt_steps}

    def compatible(self, state: dict) -> bool:
        return int(state.get("dim", -1)) == self.dim

    def load_state_dict(self, state: dict) -> None:
        self.dim = int(state["dim"])
        self.weight = state["weight"].to(self.device).clone().requires_grad_(True)
        self.capacity = int(self.weight.shape[0])
        self._opt_steps = int(state.get("steps", 0))