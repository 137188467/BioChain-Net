"""睡眠期多路径捷径发现（组块化 / 传递约简）.

统计清醒期记录的多跳活跃脉冲路径 `(src -> mid_1 -> ... -> dst_slot)`：
当跳过中间口语垫词或过渡节点仍稳定抵达同一目标槽位且支持度达标时，建立跨步捷径慢权重，缩短快思考脉冲步数。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from src.core.slow_memory import BlockSparseSlowMemory, EDGE_ACTIVE


@dataclass
class ShortcutCandidate:
    """发现的跨步捷径及其覆盖的中间被跳过边集合."""

    src_id: int
    dst_id: int
    support_count: int
    skipped_edges: Set[Tuple[int, int]] = field(default_factory=set)
    applied_weight: float = 0.0


class ShortcutFinder:
    """多路径统计与跨步捷径生成器."""

    def __init__(
        self,
        min_support: int = 2,
        shortcut_init_weight: float = 0.88,
    ) -> None:
        self.min_support = min_support
        self.shortcut_init_weight = shortcut_init_weight

    def discover_shortcuts(
        self,
        recorded_paths: List[List[int]],
    ) -> List[ShortcutCandidate]:
        """从多跳路径轨迹中挖掘满足最小共现支持度的跨步直连捷径."""
        pair_counter: Counter[Tuple[int, int]] = Counter()
        pair_skipped: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}

        for path in recorded_paths:
            if len(path) < 3:
                continue
            target = path[-1]
            # 考察路径中任意起点 i (0 <= i <= len-3) 跳过中间节点直达终点 target
            for i in range(len(path) - 2):
                src = path[i]
                if src == target:
                    continue
                key = (src, target)
                pair_counter[key] += 1
                skipped_set = pair_skipped.setdefault(key, set())
                for k in range(i, len(path) - 1):
                    skipped_set.add((path[k], path[k + 1]))

        candidates: List[ShortcutCandidate] = []
        for (src, dst), count in pair_counter.most_common():
            if count >= self.min_support:
                candidates.append(
                    ShortcutCandidate(
                        src_id=src,
                        dst_id=dst,
                        support_count=count,
                        skipped_edges=pair_skipped[(src, dst)],
                    )
                )
        return candidates

    def install_shortcuts(
        self,
        slow_memory: BlockSparseSlowMemory,
        candidates: List[ShortcutCandidate],
    ) -> List[ShortcutCandidate]:
        """将候选跨步捷径写入长期慢权重矩阵."""
        installed: List[ShortcutCandidate] = []
        for cand in candidates:
            new_w = slow_memory.reinforce_synapse(
                src_id=cand.src_id,
                dst_id=cand.dst_id,
                signal_product=1.0,
                lr=self.shortcut_init_weight,
                status=EDGE_ACTIVE,
            )
            if new_w > 0.0:
                cand.applied_weight = new_w
                installed.append(cand)
        return installed
