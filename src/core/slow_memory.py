"""长期慢权重分块稀疏邻接表、时间资格迹与带软上限的赫布可塑性更新.

采用固定 Top-K 稀疏邻接表 `[capacity, K]` 存储每个神经元的出边：
- 完全规避 O(N^2) 稠密矩阵显存爆炸（10 万神经元 K=64 仅占 ~50 MB）
- 仅使用标准基础张量算子 (`topk`, `gather`, `scatter_add_`, `where`, `cat`)，兼容昇腾 NPU / AMD ROCm / DirectML / CPU
- 原生支持睡眠期三级生命周期状态：`EMPTY(0)`、`ACTIVE(1)`、`LOW_PRIORITY(2)`、`LOCKED_GUARD(3)`
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import torch

from src.hardware.device_manager import DeviceManager


EDGE_EMPTY = 0
EDGE_ACTIVE = 1
EDGE_LOW_PRIORITY = 2
EDGE_LOCKED_GUARD = 3


class BlockSparseSlowMemory:
    """分块 Top-K 稀疏长期慢权重突触矩阵."""

    def __init__(
        self,
        device_manager: DeviceManager,
        initial_capacity: int,
        top_k: Optional[int] = None,
        trace_gamma: float = 0.72,
        hebb_lr: float = 0.22,
        w_max: float = 2.0,
        low_priority_scale: float = 0.35,
    ) -> None:
        self.dm = device_manager
        self.capacity = initial_capacity
        self.k = int(top_k or self.dm.top_k_synapses)
        self.trace_gamma = trace_gamma
        self.hebb_lr = hebb_lr
        self.w_max = w_max
        self.low_priority_scale = low_priority_scale

        # 核心稀疏邻接表张量 [capacity, K]
        self.nbr_indices = self.dm.full((self.capacity, self.k), -1, dtype=torch.long)
        self.nbr_weights = self.dm.zeros((self.capacity, self.k), dtype=torch.float32)
        self.edge_status = self.dm.zeros((self.capacity, self.k), dtype=torch.int8)
        self.edge_usage = self.dm.zeros((self.capacity, self.k), dtype=torch.float32)

        # 时间资格迹向量 e(t) [capacity]
        self.eligibility_trace = self.dm.zeros((self.capacity,), dtype=torch.float32)

    def expand_capacity(self, old_capacity: int, new_capacity: int) -> None:
        """响应词表分块动态扩容，追加新分块张量而不触发全量平方级重分配."""
        if new_capacity <= self.capacity:
            return
        extra = new_capacity - self.capacity
        self.nbr_indices = torch.cat(
            [self.nbr_indices, self.dm.full((extra, self.k), -1, dtype=torch.long)], dim=0
        )
        self.nbr_weights = torch.cat(
            [self.nbr_weights, self.dm.zeros((extra, self.k), dtype=torch.float32)], dim=0
        )
        self.edge_status = torch.cat(
            [self.edge_status, self.dm.zeros((extra, self.k), dtype=torch.int8)], dim=0
        )
        self.edge_usage = torch.cat(
            [self.edge_usage, self.dm.zeros((extra, self.k), dtype=torch.float32)], dim=0
        )
        self.eligibility_trace = torch.cat(
            [self.eligibility_trace, self.dm.zeros((extra,), dtype=torch.float32)], dim=0
        )
        self.capacity = new_capacity

    def reset_trace(self) -> None:
        """新句子开始前重置时间资格迹 e(0) = 0."""
        self.eligibility_trace.zero_()

    def step_hebbian_sequence(
        self,
        active_post_ids: List[int],
        active_feature_ids: Optional[List[int]] = None,
        lr_override: Optional[float] = None,
    ) -> None:
        """单时间步清醒期在线更新：用当前资格迹 e(t-1) 强化到当前放电节点 s(t) 的突触，随后推进 e(t).

        公式：
            Delta W_{ij} = eta * e_i(t-1) * s_j(t) * (1 - W_{ij} / W_max)
            e(t) = gamma * e(t-1) + s(t)
        """
        lr = lr_override if lr_override is not None else self.hebb_lr

        # 找出当前资格迹显著活跃的前驱神经元 i
        active_pre_mask = self.eligibility_trace > 0.08
        if bool(active_pre_mask.any()) and active_post_ids:
            pre_indices = torch.nonzero(active_pre_mask, as_tuple=False).squeeze(-1)
            pre_traces = self.eligibility_trace[pre_indices]
            # 仅保留迹最强的前 16 个前驱以维持稀疏高信噪比
            if pre_indices.numel() > 16:
                pre_traces, top_pos = self.dm.safe_topk(pre_traces, k=16)
                pre_indices = pre_indices[top_pos]

            pre_list = pre_indices.tolist()
            trace_list = pre_traces.tolist()
            for pre_id, e_val in zip(pre_list, trace_list):
                for post_id in active_post_ids:
                    if pre_id != post_id:
                        self.reinforce_synapse(pre_id, post_id, signal_product=e_val, lr=lr)

        # 更新时间资格迹 e(t) = gamma * e(t-1) + s(t)
        self.eligibility_trace.mul_(self.trace_gamma)
        all_now = list(active_post_ids) + (list(active_feature_ids) if active_feature_ids else [])
        if all_now:
            idx_t = torch.tensor(all_now, dtype=torch.long, device=self.dm.device)
            self.eligibility_trace[idx_t] = torch.clamp(self.eligibility_trace[idx_t] + 1.0, max=2.0)

    def reinforce_synapse(
        self,
        src_id: int,
        dst_id: int,
        signal_product: float = 1.0,
        lr: Optional[float] = None,
        status: int = EDGE_ACTIVE,
    ) -> float:
        """带软上限的单条有向突触强化（若邻接表已满，则淘汰未加锁的最低权重边）."""
        if src_id < 0 or dst_id < 0 or src_id >= self.capacity or dst_id >= self.capacity or src_id == dst_id:
            return 0.0
        eta = lr if lr is not None else self.hebb_lr

        row_nbrs = self.nbr_indices[src_id]
        row_w = self.nbr_weights[src_id]
        row_st = self.edge_status[src_id]

        # 1. 查找是否已存在 src -> dst
        match_mask = row_nbrs == dst_id
        if bool(match_mask.any()):
            slot = int(torch.nonzero(match_mask, as_tuple=False)[0].item())
            old_w = float(row_w[slot].item())
            delta = eta * signal_product * max(0.0, 1.0 - old_w / self.w_max)
            new_w = min(self.w_max, old_w + delta)
            row_w[slot] = new_w
            if int(row_st[slot].item()) == EDGE_EMPTY:
                row_st[slot] = status
            self.edge_usage[src_id, slot] += 1.0
            return new_w

        # 2. 查找空闲槽位 (-1)
        empty_mask = row_nbrs < 0
        init_w = min(self.w_max, eta * signal_product)
        if bool(empty_mask.any()):
            slot = int(torch.nonzero(empty_mask, as_tuple=False)[0].item())
            row_nbrs[slot] = dst_id
            row_w[slot] = init_w
            row_st[slot] = status
            self.edge_usage[src_id, slot] = 1.0
            return init_w

        # 3. 淘汰未加锁保护 (status != EDGE_LOCKED_GUARD) 的最弱突触
        unlocked_mask = row_st != EDGE_LOCKED_GUARD
        if not bool(unlocked_mask.any()):
            return 0.0
        candidate_weights = torch.where(
            unlocked_mask, row_w, torch.full_like(row_w, float("inf"))
        )
        min_slot = int(torch.argmin(candidate_weights).item())
        if init_w > float(row_w[min_slot].item()):
            row_nbrs[min_slot] = dst_id
            row_w[min_slot] = init_w
            row_st[min_slot] = status
            self.edge_usage[src_id, min_slot] = 1.0
            return init_w
        return 0.0

    def get_synapse_weight(self, src_id: int, dst_id: int) -> float:
        if src_id < 0 or src_id >= self.capacity:
            return 0.0
        row_nbrs = self.nbr_indices[src_id]
        match_mask = row_nbrs == dst_id
        if not bool(match_mask.any()):
            return 0.0
        slot = int(torch.nonzero(match_mask, as_tuple=False)[0].item())
        if int(self.edge_status[src_id, slot].item()) == EDGE_EMPTY:
            return 0.0
        return float(self.nbr_weights[src_id, slot].item())

    def get_synapse_weights_to(self, src_ids: torch.Tensor, dst_id: int) -> torch.Tensor:
        """批量查询多个源神经元到同一目标节点的突触权重（向量化，返回 [M] 张量）.

        用于替代逐对 Python 查询，消除 CPU-GPU 同步开销，提升 GPU 利用率。
        """
        if src_ids.numel() == 0:
            return self.dm.zeros((0,), dtype=torch.float32)
        src_ids = src_ids.clamp(0, self.capacity - 1)
        nbrs = self.nbr_indices[src_ids]          # [M, K]
        weights = self.nbr_weights[src_ids]        # [M, K]
        statuses = self.edge_status[src_ids]       # [M, K]
        match = (nbrs == dst_id) & (statuses != EDGE_EMPTY)
        masked = torch.where(match, weights, torch.zeros_like(weights))
        return masked.sum(dim=1)                   # 每行至多一条匹配边

    def set_edge_status(self, src_id: int, dst_id: int, new_status: int) -> bool:
        """设置突触生命周期状态（删除回收、降级为中间积木或加锁保护）."""
        if src_id < 0 or src_id >= self.capacity:
            return False
        row_nbrs = self.nbr_indices[src_id]
        match_mask = row_nbrs == dst_id
        if not bool(match_mask.any()):
            return False
        slot = int(torch.nonzero(match_mask, as_tuple=False)[0].item())
        if new_status == EDGE_EMPTY:
            # 加锁保护边严禁物理删除
            if int(self.edge_status[src_id, slot].item()) == EDGE_LOCKED_GUARD:
                return False
            self.nbr_indices[src_id, slot] = -1
            self.nbr_weights[src_id, slot] = 0.0
            self.edge_status[src_id, slot] = EDGE_EMPTY
            self.edge_usage[src_id, slot] = 0.0
        else:
            self.edge_status[src_id, slot] = new_status
        return True

    def apply_ltd(self, src_id: int, dst_id: int, decay_factor: float = 0.4) -> float:
        """反例压力校验失败时触发长时程抑制 (LTD) 削弱错误捷径."""
        if src_id < 0 or src_id >= self.capacity:
            return 0.0
        row_nbrs = self.nbr_indices[src_id]
        match_mask = row_nbrs == dst_id
        if not bool(match_mask.any()):
            return 0.0
        slot = int(torch.nonzero(match_mask, as_tuple=False)[0].item())
        new_w = float(self.nbr_weights[src_id, slot].item()) * decay_factor
        if new_w < 0.05 and int(self.edge_status[src_id, slot].item()) != EDGE_LOCKED_GUARD:
            self.set_edge_status(src_id, dst_id, EDGE_EMPTY)
            return 0.0
        self.nbr_weights[src_id, slot] = new_w
        return new_w

    def propagate_sparse(
        self,
        active_spikes: torch.Tensor,
        slow_fallback_mode: bool = False,
        priority_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """基于分块稀疏张量执行一步并行脉冲电流传播.

        Args:
            active_spikes: 当前放电脉冲强度向量 `[capacity]`
            slow_fallback_mode: 若为 False（快思考模式），`EDGE_LOW_PRIORITY` 边按衰减比例参与竞争；
                                若为 True（慢思考回退模式），唤醒全部休眠中间积木与校验通路。
            priority_mask: 阶段一构建的优先激活子图掩码 `[capacity]`，抑制无关分支串轨。
        """
        out_currents = self.dm.zeros((self.capacity,), dtype=torch.float32)
        firing_mask = active_spikes > 1e-5
        if not bool(firing_mask.any()):
            return out_currents

        src_nodes = torch.nonzero(firing_mask, as_tuple=False).squeeze(-1)
        src_amps = active_spikes[src_nodes].unsqueeze(-1)  # [M, 1]

        nbrs = self.nbr_indices[src_nodes]     # [M, K]
        weights = self.nbr_weights[src_nodes]  # [M, K]
        statuses = self.edge_status[src_nodes] # [M, K]

        valid = (nbrs >= 0) & (statuses != EDGE_EMPTY)
        if not slow_fallback_mode:
            scale = torch.where(
                statuses == EDGE_LOW_PRIORITY,
                torch.full_like(weights, self.low_priority_scale),
                torch.ones_like(weights),
            )
            eff_weights = weights * scale
        else:
            eff_weights = weights

        contrib = torch.where(valid, src_amps * eff_weights, torch.zeros_like(weights))
        flat_nbrs = nbrs.reshape(-1)
        flat_contrib = contrib.reshape(-1)
        self.dm.safe_scatter_add_1d(out_currents, flat_nbrs, flat_contrib)

        if priority_mask is not None:
            out_currents = out_currents * priority_mask
        return out_currents

    def export_all_edges(self) -> List[Tuple[int, int, float, int, float]]:
        """导出全部非空有向突触 `(src, dst, weight, status, usage)`，供睡眠期多路径分析与安全修剪."""
        valid_mask = (self.nbr_indices >= 0) & (self.edge_status != EDGE_EMPTY)
        coords = torch.nonzero(valid_mask, as_tuple=False)
        edges: List[Tuple[int, int, float, int, float]] = []
        for pair in coords.tolist():
            r, c = pair[0], pair[1]
            dst = int(self.nbr_indices[r, c].item())
            w = float(self.nbr_weights[r, c].item())
            st = int(self.edge_status[r, c].item())
            usg = float(self.edge_usage[r, c].item())
            edges.append((r, dst, w, st, usg))
        return edges

    def active_synapse_count(self) -> int:
        valid_mask = (self.nbr_indices >= 0) & (self.edge_status != EDGE_EMPTY)
        return int(valid_mask.sum().item())

    def tensor_memory_mb(self) -> float:
        total_bytes = (
            self.nbr_indices.numel() * self.nbr_indices.element_size()
            + self.nbr_weights.numel() * self.nbr_weights.element_size()
            + self.edge_status.numel() * self.edge_status.element_size()
            + self.edge_usage.numel() * self.edge_usage.element_size()
            + self.eligibility_trace.numel() * self.eligibility_trace.element_size()
        )
        return round(total_bytes / (1024 * 1024), 3)
