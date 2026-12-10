"""动态词表、可扩展特征/概念节点注册表、多细胞微柱、新知缓冲槽与固有兴奋度管理器.

为支持扩展到任意下游应用（快递解析、医疗结构化、金融单据、对话槽位填充等），神经元全局 ID 采用可配置功能分区：
- [0, feature_capacity):               底层特征神经元 (Layer 1，支持通用特征 + 任务插件动态注册)
- [feature_capacity, +concept_cap):    高层抽象概念与槽位门控节点 (Layer 3，支持任意业务槽位动态注册)
- [char_base, char_base + buffer_cap): 未知字符/Token 临时新知缓冲槽 (Layer 2 Buffer)
- [main_base, capacity):               主干字符与高频共享字多细胞微柱 (Layer 2 Main)
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple
import torch

from src.hardware.device_manager import DeviceManager


# 跨领域通用的基础底层特征与高层门控节点（所有下游任务均可直接复用）
UNIVERSAL_FEATURES: Tuple[str, ...] = (
    "FEAT_DIGIT",
    "FEAT_RARE_CHAR",
    "FEAT_HIGH_STROKE",
    "FEAT_COMMON_CHAR",
    "FEAT_LATIN_ALNUM",
    "FEAT_PUNCT_SEP",
    "FEAT_FILLER_WORD",
    "FEAT_NEGATION",
    "FEAT_TRIG_OVERRIDE",
)

# 兼容默认收件人任务及常见实体抽取的预置特征名（仍支持运行时 register_feature 动态新增新领域特征）
DEFAULT_FEATURE_NAMES: Tuple[str, ...] = UNIVERSAL_FEATURES + (
    "FEAT_PHONE_SPAN",
    "FEAT_SURNAME",
    "FEAT_PROV_SUFFIX",
    "FEAT_CITY_SUFFIX",
    "FEAT_DIST_SUFFIX",
    "FEAT_DETAIL_MARKER",
    "FEAT_RADICAL_PERSON",
    "FEAT_RADICAL_PLACE",
    "FEAT_TRIG_RECIPIENT",
    "FEAT_TRIG_SENDER",
    "FEAT_PHONE_KW",
    "FEAT_ADDR_KW",
    "FEAT_NAME_KW",
)

FEATURE_NODES: Dict[str, int] = {name: idx for idx, name in enumerate(DEFAULT_FEATURE_NAMES)}

DEFAULT_CONCEPT_NAMES: Tuple[str, ...] = (
    "GATE_NEGATION",
    "CONCEPT_OVERRIDE_TO",
    "CONCEPT_NOISE_PAD",
    "SLOT_RECIPIENT_NAME",
    "SLOT_PHONE",
    "SLOT_PROVINCE",
    "SLOT_CITY",
    "SLOT_DISTRICT",
    "SLOT_DETAIL_ADDR",
    "SLOT_SENDER_NAME",
    "CONCEPT_SEND_TO",
    "CONCEPT_SENDER_ROLE",
    "BRIDGE_RARE_PERSON",
    "BRIDGE_CONTINUOUS_DIGITS",
    "BRIDGE_ADMIN_HIERARCHY",
)

CONCEPT_NODES: Dict[str, int] = {name: 64 + idx for idx, name in enumerate(DEFAULT_CONCEPT_NAMES)}

# 默认高频共享功能字（下游任务可通过 register_functional_chars 动态追加领域共享字）
DEFAULT_FUNCTIONAL_CHARS: Set[str] = {
    "的", "在", "是", "了", "和", "与", "给", "寄", "发", "送", "收",
    "省", "市", "区", "县", "路", "街", "道", "号", "楼", "室", "到",
    "人", "电", "话", "手", "机", "地", "址",
}

CTX_GENERAL = 0
CTX_CHANNEL_1 = 1
CTX_CHANNEL_2 = 2
CTX_CHANNEL_3 = 3

# 语义别名（供收件人等任务保持直观可读）
CTX_NAME = CTX_CHANNEL_1
CTX_PHONE = CTX_CHANNEL_2
CTX_ADDRESS = CTX_CHANNEL_3


class CharVocab:
    """领域无关的三层神经元 ID 注册表、多细胞微柱路由、新知缓冲转正与固有兴奋度管理器."""

    def __init__(
        self,
        device_manager: DeviceManager,
        feature_capacity: int = 64,
        concept_capacity: int = 64,
        microcolumn_cells: int = 4,
        new_char_buffer_size: int = 512,
        promotion_min_count: int = 3,
        intrinsic_alpha: float = 0.35,
        functional_chars: Optional[Iterable[str]] = None,
    ) -> None:
        self.dm = device_manager
        self.feature_capacity = feature_capacity
        self.concept_capacity = concept_capacity
        self.microcolumn_cells = max(2, microcolumn_cells)
        self.buffer_size = new_char_buffer_size
        self.promotion_min_count = promotion_min_count
        self.intrinsic_alpha = intrinsic_alpha

        self.buffer_start = self.feature_capacity + self.concept_capacity
        self.main_start = self.buffer_start + self.buffer_size

        self.block_size = self.dm.block_size
        init_cap = max(self.block_size, self.main_start + 1024)
        if init_cap % self.block_size != 0:
            init_cap = ((init_cap // self.block_size) + 1) * self.block_size
        self.capacity: int = init_cap

        self._feature_registry: Dict[str, int] = {}
        self._concept_registry: Dict[str, int] = {}
        self.functional_chars: Set[str] = set(DEFAULT_FUNCTIONAL_CHARS)
        if functional_chars:
            self.functional_chars.update(functional_chars)

        self._next_buffer_cursor: int = 0
        self._next_main_id: int = self.main_start

        self.char_to_cells: Dict[str, List[int]] = {}
        self.id_to_label: Dict[int, str] = {}
        self.buffered_chars: Dict[str, int] = {}
        self.promoted_from_buffer: Set[str] = set()

        self._expand_callbacks: List[Callable[[int, int], None]] = []

        self.activation_counts = self.dm.zeros((self.capacity,), dtype=torch.float32)
        self.intrinsic_weights = self.dm.full((self.capacity,), 1.0, dtype=torch.float32)

        self._register_default_nodes()

    def _register_default_nodes(self) -> None:
        for name in DEFAULT_FEATURE_NAMES:
            self.register_feature(name)
        for name in DEFAULT_CONCEPT_NAMES:
            self.register_concept(name)

    def register_feature(self, name: str) -> int:
        """动态注册底层特征神经元（新应用可随时注册自定义特征节点）."""
        if name in self._feature_registry:
            return self._feature_registry[name]
        if len(self._feature_registry) >= self.feature_capacity:
            raise ValueError(f"底层特征槽位已满 ({self.feature_capacity})，请在 network.yaml 调大 feature_capacity")
        nid = len(self._feature_registry)
        self._feature_registry[name] = nid
        self.id_to_label[nid] = f"[{name}]"
        if self.feature_capacity == 64:
            FEATURE_NODES.setdefault(name, nid)
        return nid

    def register_concept(self, name: str) -> int:
        """动态注册高层概念/槽位/桥接节点（新应用可注册任意自定义输出槽位）."""
        if name in self._concept_registry:
            return self._concept_registry[name]
        if len(self._concept_registry) >= self.concept_capacity:
            raise ValueError(f"高层概念槽位已满 ({self.concept_capacity})，请在 network.yaml 调大 concept_capacity")
        nid = self.feature_capacity + len(self._concept_registry)
        self._concept_registry[name] = nid
        self.id_to_label[nid] = f"[{name}]"
        if self.feature_capacity == 64:
            CONCEPT_NODES.setdefault(name, nid)
        return nid

    def register_functional_chars(self, chars: Iterable[str]) -> None:
        """为新领域注册高频多义功能字，使其自动启用多细胞微柱隔离语境."""
        self.functional_chars.update(chars)

    def feature_id(self, name: str) -> int:
        if name not in self._feature_registry:
            return self.register_feature(name)
        return self._feature_registry[name]

    def concept_id(self, name: str) -> int:
        if name not in self._concept_registry:
            return self.register_concept(name)
        return self._concept_registry[name]

    @property
    def registered_features(self) -> Dict[str, int]:
        return dict(self._feature_registry)

    @property
    def registered_concepts(self) -> Dict[str, int]:
        return dict(self._concept_registry)

    def register_expand_callback(self, callback: Callable[[int, int], None]) -> None:
        self._expand_callbacks.append(callback)

    def _ensure_capacity(self, required_id: int) -> None:
        if required_id < self.capacity:
            return
        max_total = self.dm.max_blocks * self.block_size
        old_cap = self.capacity
        new_cap = old_cap
        while new_cap <= required_id:
            new_cap += self.block_size
        if new_cap > max_total:
            raise MemoryError(
                f"神经元请求容量 {new_cap} 超出硬件安全分块上限 {max_total} (max_blocks={self.dm.max_blocks})"
            )

        extra = new_cap - old_cap
        self.activation_counts = torch.cat(
            [self.activation_counts, self.dm.zeros((extra,), dtype=torch.float32)], dim=0
        )
        self.intrinsic_weights = torch.cat(
            [self.intrinsic_weights, self.dm.full((extra,), 1.0, dtype=torch.float32)], dim=0
        )
        self.capacity = new_cap
        for cb in self._expand_callbacks:
            cb(old_cap, new_cap)

    def get_or_create_char(
        self,
        ch: str,
        context_channel: int = CTX_GENERAL,
        use_buffer_for_new: bool = True,
    ) -> int:
        if ch in self.char_to_cells:
            cells = self.char_to_cells[ch]
            idx = min(max(0, context_channel), len(cells) - 1)
            return cells[idx]

        if ch in self.functional_chars:
            return self._allocate_main_cells(ch, num_cells=self.microcolumn_cells, channel=context_channel)

        if use_buffer_for_new and ch not in self.buffered_chars and self._next_buffer_cursor < self.buffer_size:
            buf_id = self.buffer_start + self._next_buffer_cursor
            self._next_buffer_cursor += 1
            self.buffered_chars[ch] = buf_id
            self.char_to_cells[ch] = [buf_id]
            self.id_to_label[buf_id] = ch
            return buf_id

        return self._allocate_main_cells(ch, num_cells=1, channel=0)

    def _allocate_main_cells(self, ch: str, num_cells: int, channel: int) -> int:
        self._ensure_capacity(self._next_main_id + num_cells)
        cells: List[int] = []
        for c in range(num_cells):
            nid = self._next_main_id
            self._next_main_id += 1
            cells.append(nid)
            self.id_to_label[nid] = ch if num_cells == 1 else f"{ch}#ctx{c}"
        self.char_to_cells[ch] = cells
        return cells[min(max(0, channel), len(cells) - 1)]

    def lookup_char_cells(self, ch: str) -> List[int]:
        if ch in self.char_to_cells:
            return self.char_to_cells[ch]
        nid = self.get_or_create_char(ch, context_channel=CTX_GENERAL, use_buffer_for_new=True)
        return [nid]

    def record_activations(self, neuron_ids: List[int]) -> None:
        if not neuron_ids:
            return
        idx_tensor = torch.tensor(neuron_ids, dtype=torch.long, device=self.dm.device)
        ones = torch.ones_like(idx_tensor, dtype=torch.float32)
        self.dm.safe_scatter_add_1d(self.activation_counts, idx_tensor, ones)

        unique_idx = torch.unique(idx_tensor)
        counts = self.activation_counts[unique_idx]
        self.intrinsic_weights[unique_idx] = 1.0 + self.intrinsic_alpha * torch.log1p(counts)

        for ch, buf_id in list(self.buffered_chars.items()):
            if ch not in self.promoted_from_buffer:
                c_val = float(self.activation_counts[buf_id].item())
                if c_val >= self.promotion_min_count:
                    self.promoted_from_buffer.add(ch)

    def decode_char(self, neuron_id: int) -> str:
        label = self.id_to_label.get(neuron_id, "")
        if "#ctx" in label:
            return label.split("#ctx", 1)[0]
        return label

    def is_char_neuron(self, neuron_id: int) -> bool:
        return neuron_id >= self.buffer_start and neuron_id in self.id_to_label

    def stats(self) -> Dict[str, int]:
        return {
            "capacity": self.capacity,
            "registered_features": len(self._feature_registry),
            "registered_concepts": len(self._concept_registry),
            "registered_chars": len(self.char_to_cells),
            "buffered_chars": len(self.buffered_chars),
            "promoted_buffered_chars": len(self.promoted_from_buffer),
            "allocated_main_neurons": self._next_main_id - self.main_start,
        }
