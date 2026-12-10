"""单句短时快权重（Short-Term Plasticity / Fast Weights）与局部位置偏置管理.

仅在单次推理周期内生效（推理结束后自动清零）：
1. 沿当前输入语序临时建立 `pos -> pos+1` 与 `pos -> pos+2` 强有向连接，焊通生僻人名（如“蹇->彧”）及随机手机号。
2. 维护每个位置到其激活神经元 ID 及收/寄件人角色位置偏置的双向绑定，供脉冲下行原序还原。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import torch

from src.features.feature_extractor import SentenceAnalysis
from src.hardware.device_manager import DeviceManager


@dataclass
class FastSequenceBinding:
    """单句输入在短时工作记忆中的序列张量与位置索引."""

    text: str
    pos_to_neuron: List[int]
    neuron_to_positions: Dict[int, List[int]]
    # 有向短时突触边: src_pos -> [(dst_pos, fast_weight)]
    pos_adj: List[List[Tuple[int, float]]] = field(default_factory=list)
    role_bias_tensor: Optional[torch.Tensor] = None
    negated_mask_tensor: Optional[torch.Tensor] = None


class FastMemorySTP:
    """短时突触可塑性（STP）模块."""

    def __init__(
        self,
        device_manager: DeviceManager,
        adjacent_weight: float = 1.35,
        skip_weight: float = 0.50,
    ) -> None:
        self.dm = device_manager
        self.adjacent_weight = adjacent_weight
        self.skip_weight = skip_weight
        self.current: Optional[FastSequenceBinding] = None

    def build_for_sentence(
        self,
        analysis: SentenceAnalysis,
        pos_to_neuron: List[int],
        vocab_capacity: int,
    ) -> FastSequenceBinding:
        """为当前输入句子构建临时有向快权重图与位置角色偏置."""
        n = len(pos_to_neuron)
        neuron_to_positions: Dict[int, List[int]] = {}
        for pos, nid in enumerate(pos_to_neuron):
            neuron_to_positions.setdefault(nid, []).append(pos)

        pos_adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
        clause_set = set(analysis.clause_boundaries)

        for pos in range(n):
            prof = analysis.profiles[pos]
            if prof.is_filler:
                continue
            # 相邻有向强连接 (pos -> pos + 1)，不跨越强标点分句边界
            if pos + 1 < n and (pos + 1) not in clause_set:
                if not analysis.profiles[pos + 1].is_filler:
                    pos_adj[pos].append((pos + 1, self.adjacent_weight))
            # 跨单字弱快连接 (pos -> pos + 2)，容忍手机号空格/连字符等轻微间隔
            if pos + 2 < n and (pos + 1) not in clause_set and (pos + 2) not in clause_set:
                if not analysis.profiles[pos + 2].is_filler:
                    pos_adj[pos].append((pos + 2, self.skip_weight))

        role_biases = [p.recipient_role_bias for p in analysis.profiles]
        neg_flags = [1.0 if p.is_negated else 0.0 for p in analysis.profiles]

        role_tensor = torch.tensor(role_biases, dtype=torch.float32, device=self.dm.device) if n > 0 else self.dm.zeros((0,))
        neg_tensor = torch.tensor(neg_flags, dtype=torch.float32, device=self.dm.device) if n > 0 else self.dm.zeros((0,))

        binding = FastSequenceBinding(
            text=analysis.text,
            pos_to_neuron=pos_to_neuron,
            neuron_to_positions=neuron_to_positions,
            pos_adj=pos_adj,
            role_bias_tensor=role_tensor,
            negated_mask_tensor=neg_tensor,
        )
        self.current = binding
        return binding

    def propagate_fast_neuron_currents(
        self,
        active_spikes: torch.Tensor,
        vocab_capacity: int,
    ) -> torch.Tensor:
        """将当前活跃神经元脉冲沿本句短时快权重传播至下游相邻字符神经元."""
        fast_currents = self.dm.zeros((vocab_capacity,), dtype=torch.float32)
        if self.current is None or not self.current.pos_to_neuron:
            return fast_currents

        binding = self.current
        src_indices: List[int] = []
        dst_indices: List[int] = []
        weights: List[float] = []

        for pos, edges in enumerate(binding.pos_adj):
            src_nid = binding.pos_to_neuron[pos]
            for dst_pos, fw in edges:
                dst_nid = binding.pos_to_neuron[dst_pos]
                src_indices.append(src_nid)
                dst_indices.append(dst_nid)
                weights.append(fw)

        if not src_indices:
            return fast_currents

        src_t = torch.tensor(src_indices, dtype=torch.long, device=self.dm.device)
        dst_t = torch.tensor(dst_indices, dtype=torch.long, device=self.dm.device)
        w_t = torch.tensor(weights, dtype=torch.float32, device=self.dm.device)

        edge_currents = active_spikes[src_t] * w_t
        self.dm.safe_scatter_add_1d(fast_currents, dst_t, edge_currents)
        return fast_currents

    def clear(self) -> None:
        """单次推理周期结束后彻底衰减清零短时快权重."""
        self.current = None
