"""睡眠期三级安全修剪与反例压力回归校验器.

严格按照研发设计文档第四章第 3 节实现被跳过连接与候选边的分级治理：
1. 纯噪音 / 废话边：跨路径全局复用率低，且跳过后在全量验证集上无准确率退化 -> 直接物理删除，回收稀疏槽位 (`EDGE_EMPTY`)
2. 高复用中间积木：常规直达路径可跳过，但跨多条路径全局引用计数高（如生僻字特征桥、多级行政区划桥） -> 保留物理连接，调低快思考默认竞争优先级 (`EDGE_LOW_PRIORITY`)
3. 条件校验 / 否定边：常规样本可跳过，但在反例/冲突样本测试中禁用会导致准确率下滑 -> 加锁保护 (`EDGE_LOCKED_GUARD`)
4. 反例压力校验：新捷径若导致错题/边界测试集准确率回退，立即触发长时程抑制 (LTD) 削弱或回滚错误捷径。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Set, Tuple

from src.consolidation.shortcut_finder import ShortcutCandidate
from src.core.slow_memory import (
    BlockSparseSlowMemory,
    EDGE_ACTIVE,
    EDGE_EMPTY,
    EDGE_LOCKED_GUARD,
    EDGE_LOW_PRIORITY,
)
from src.features.char_vocab import CONCEPT_NODES, FEATURE_NODES


@dataclass
class PruningReport:
    """睡眠期离线知识提炼与修剪统计报告."""

    synapses_before: int
    synapses_after: int
    shortcuts_installed: int
    shortcuts_rolled_back_ltd: int
    pruned_noise_edges: int
    demoted_building_blocks: int
    locked_guard_edges: int
    baseline_edge_case_acc: float
    final_edge_case_acc: float
    details: List[str] = field(default_factory=list)


class SafePruner:
    """带全局引用计数保护与反例压力回归校验的三级安全修剪器."""

    def __init__(
        self,
        noise_reuse_threshold: float = 0.15,
        eval_drop_tolerance: float = 0.01,
        ltd_decay_factor: float = 0.40,
        high_reuse_min_refs: int = 3,
    ) -> None:
        self.noise_reuse_threshold = noise_reuse_threshold
        self.eval_drop_tolerance = eval_drop_tolerance
        self.ltd_decay_factor = ltd_decay_factor
        self.high_reuse_min_refs = high_reuse_min_refs

    def compute_global_edge_references(
        self,
        recorded_paths: List[List[int]],
    ) -> Tuple[Counter[Tuple[int, int]], Dict[Tuple[int, int], int]]:
        """统计每条有向边在全局活跃路径中的总引用频次与跨不同起终点的路径多样性."""
        ref_counts: Counter[Tuple[int, int]] = Counter()
        distinct_endpoints: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}

        for path in recorded_paths:
            if len(path) < 2:
                continue
            endpoint_pair = (path[0], path[-1])
            for i in range(len(path) - 1):
                edge = (path[i], path[i + 1])
                ref_counts[edge] += 1
                distinct_endpoints.setdefault(edge, set()).add(endpoint_pair)

        diversity = {e: len(eps) for e, eps in distinct_endpoints.items()}
        return ref_counts, diversity

    def validate_shortcuts_with_counterexamples(
        self,
        slow_memory: BlockSparseSlowMemory,
        installed_shortcuts: List[ShortcutCandidate],
        eval_fn: Callable[[], float],
        baseline_acc: float,
    ) -> Tuple[int, float]:
        """对新建捷径执行反例压力校验；若导致边界测试集回退则触发 LTD 削弱."""
        current_acc = eval_fn()
        if current_acc + self.eval_drop_tolerance >= baseline_acc:
            return 0, current_acc

        rolled_back = 0
        # 逐条排查引发串轨或错误的捷径并施加长时程抑制 (LTD)
        for cand in reversed(installed_shortcuts):
            old_w = slow_memory.get_synapse_weight(cand.src_id, cand.dst_id)
            slow_memory.apply_ltd(cand.src_id, cand.dst_id, decay_factor=self.ltd_decay_factor)
            probed_acc = eval_fn()
            if probed_acc > current_acc:
                rolled_back += 1
                current_acc = probed_acc
                if current_acc + self.eval_drop_tolerance >= baseline_acc:
                    break
            else:
                # 非该捷径所致，恢复其权重
                slow_memory.reinforce_synapse(cand.src_id, cand.dst_id, signal_product=1.0, lr=old_w)

        return rolled_back, current_acc

    def run_three_tier_pruning(
        self,
        slow_memory: BlockSparseSlowMemory,
        recorded_paths: List[List[int]],
        skipped_edges: Set[Tuple[int, int]],
        normal_eval_fn: Callable[[], float],
        edge_case_eval_fn: Callable[[], float],
        extra_probe_edges: List[Tuple[int, int]] | None = None,
    ) -> Tuple[int, int, int, List[str]]:
        """执行三级安全修剪：直接删除纯噪音边、降级高复用中间积木、加锁保护条件校验/否定边."""
        ref_counts, diversity = self.compute_global_edge_references(recorded_paths)
        total_paths = max(1, len(recorded_paths))

        # 收集待评估候选边：被捷径跳过的边 + 指向噪音垫词槽位的低权重边 + 任务插件声明的关键门控边
        candidate_edges: Set[Tuple[int, int]] = set(skipped_edges)
        for src, dst, w, st, usg in slow_memory.export_all_edges():
            if st == EDGE_LOCKED_GUARD:
                continue
            if dst == CONCEPT_NODES["CONCEPT_NOISE_PAD"] or (w < 0.28 and usg <= 1.0):
                candidate_edges.add((src, dst))

        critical_probe_edges = list(extra_probe_edges) if extra_probe_edges is not None else [
            (FEATURE_NODES["FEAT_NEGATION"], CONCEPT_NODES["GATE_NEGATION"]),
            (FEATURE_NODES["FEAT_TRIG_OVERRIDE"], CONCEPT_NODES["CONCEPT_OVERRIDE_TO"]),
            (FEATURE_NODES["FEAT_RARE_CHAR"], CONCEPT_NODES["BRIDGE_RARE_PERSON"]),
            (CONCEPT_NODES["BRIDGE_ADMIN_HIERARCHY"], CONCEPT_NODES["SLOT_CITY"]),
        ]
        for ce in critical_probe_edges:
            if slow_memory.get_synapse_weight(ce[0], ce[1]) > 0.0:
                candidate_edges.add(ce)

        base_normal_acc = normal_eval_fn()
        base_edge_acc = edge_case_eval_fn()

        pruned_cnt = 0
        demoted_cnt = 0
        locked_cnt = 0
        logs: List[str] = []

        bridge_nodes = {
            CONCEPT_NODES["BRIDGE_RARE_PERSON"],
            CONCEPT_NODES["BRIDGE_CONTINUOUS_DIGITS"],
            CONCEPT_NODES["BRIDGE_ADMIN_HIERARCHY"],
        }

        for src, dst in sorted(candidate_edges):
            orig_w = slow_memory.get_synapse_weight(src, dst)
            if orig_w <= 0.0:
                continue

            # 暂态屏蔽该边，实测常规集与反例错题集的准确率变化
            slow_memory.set_edge_status(src, dst, EDGE_EMPTY)
            edge_acc_without = edge_case_eval_fn()
            normal_acc_without = normal_eval_fn()

            # 先恢复物理连接以便根据判定等级施加精确状态
            slow_memory.reinforce_synapse(src, dst, signal_product=1.0, lr=orig_w, status=EDGE_ACTIVE)

            # 类别 3：条件校验 / 否定边 -> 反例测试准确率明显下滑，必须加锁保护！
            if edge_acc_without + self.eval_drop_tolerance < base_edge_acc:
                slow_memory.set_edge_status(src, dst, EDGE_LOCKED_GUARD)
                locked_cnt += 1
                logs.append(
                    f"[LOCKED_GUARD] ({src}->{dst}) 反例集准确率由 {base_edge_acc:.2%} 降至 {edge_acc_without:.2%}，已加锁保护"
                )
                continue

            # 若常规集准确率显著下降，保持主干激活状态不可删除
            if normal_acc_without + self.eval_drop_tolerance < base_normal_acc:
                slow_memory.set_edge_status(src, dst, EDGE_ACTIVE)
                continue

            # 类别 2：高复用中间积木 -> 被多条不同路径桥接引用或属于跨层抽象特征桥
            edge_refs = ref_counts.get((src, dst), 0)
            edge_div = diversity.get((src, dst), 0)
            reuse_ratio = edge_refs / total_paths
            is_abstract_bridge = (src in bridge_nodes) or (dst in bridge_nodes)

            if is_abstract_bridge or edge_div >= 2 or edge_refs >= self.high_reuse_min_refs or reuse_ratio >= self.noise_reuse_threshold:
                slow_memory.set_edge_status(src, dst, EDGE_LOW_PRIORITY)
                demoted_cnt += 1
                logs.append(
                    f"[LOW_PRIORITY] ({src}->{dst}) 多路径高复用积木 (refs={edge_refs}, div={edge_div})，保留物理连接并调低快思考竞争权重"
                )
                continue

            # 类别 1：纯噪音 / 废话边 -> 全局复用率极低且跳过无损，物理修剪回收槽位
            if slow_memory.set_edge_status(src, dst, EDGE_EMPTY):
                pruned_cnt += 1
                logs.append(f"[PRUNED_NOISE] ({src}->{dst}) 低复用无损噪音边，已物理清除并回收稀疏槽位")

        return pruned_cnt, demoted_cnt, locked_cnt, logs
