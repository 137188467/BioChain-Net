"""通用下游应用扩展契约 (`BaseTaskAdapter`)、任务注册中心 (`TaskRegistry`) 与声明式轻量任务模板.

新业务接入 BioChain-Net 仅需三步：
1. 继承 `BaseTaskAdapter`（或直接实例化 `GenericRegexSlotTask`），在 `register_schema(vocab)` 中注册领域特征与输出槽位；
2. 通过 `innate_priors(vocab)` 声明特征到桥接/槽位的初始先验突触（其余关联由清醒期赫布学习自动习得）；
3. 实现 `analyze_input(text)` 与 `decode_from_pulses(ctx)`，消费 `PulseEngine` 输出的各槽位脉冲汇聚电位完成解码。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Pattern, Set, Tuple, Type
import re
import torch

from src.core.slow_memory import EDGE_ACTIVE
from src.features.char_vocab import CTX_GENERAL, CharVocab
from src.features.feature_extractor import (
    CharFeatureProfile,
    FeatureExtractor,
    PUNCTUATION_CHARS,
    SentenceAnalysis,
)


@dataclass(frozen=True)
class PriorSynapseRule:
    """声明一条先验跨层突触规则 (`src_node_name -> dst_node_name`)."""

    src_name: str
    dst_name: str
    src_is_feature: bool = True
    dst_is_concept: bool = True
    signal_product: float = 1.4
    lr: float = 0.85
    status: int = EDGE_ACTIVE


@dataclass
class PulseReadoutContext:
    """`PulseEngine` 完成受限脉冲扩散后传递给业务解码器的通用神经动力学上下文."""

    text: str
    analysis: SentenceAnalysis
    pos_to_neuron: List[int]
    # slot_name -> 全网神经元在该槽位门控下的累积脉冲放电向量 [capacity]
    slot_potentials: Dict[str, torch.Tensor]
    slow_mode: bool
    total_pulse_steps: int
    vocab: CharVocab
    get_synapse_weight: Callable[[int, int], float]
    get_weights_batch: Optional[Callable] = None


@dataclass
class TaskOutput:
    """跨领域统一结构化推理结果容器."""

    task_name: str
    fields: Dict[str, Any]
    overall_confidence: float
    used_fallback_slow_path: bool
    total_pulse_steps: int = 0
    slot_confidences: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = dict(self.fields)
        payload["confidence"] = {
            "overall": round(float(self.overall_confidence), 4),
            "used_fallback_slow_path": bool(self.used_fallback_slow_path),
        }
        return payload


class BaseTaskAdapter(ABC):
    """所有下游业务应用的抽象基类."""

    task_name: str = "base_task"

    @abstractmethod
    def register_schema(self, vocab: CharVocab) -> None:
        """向词表注册本任务所需的底层特征节点、高层概念槽位及高频多义功能字."""

    @abstractmethod
    def target_slots(self, vocab: CharVocab) -> List[Tuple[str, int]]:
        """返回脉冲推理阶段需依次施加指令门控的目标槽位列表 `[(slot_key, concept_node_id), ...]`."""

    def innate_priors(self, vocab: CharVocab) -> List[PriorSynapseRule]:
        """返回本领域的先天跨层桥接突触列表（默认提供否定门控与改写覆盖两条通用先验）."""
        return [
            PriorSynapseRule("FEAT_NEGATION", "GATE_NEGATION", True, True, 1.8, 0.95),
            PriorSynapseRule("FEAT_TRIG_OVERRIDE", "CONCEPT_OVERRIDE_TO", True, True, 1.8, 0.95),
        ]

    def critical_guard_probe_edges(self, vocab: CharVocab) -> List[Tuple[int, int]]:
        """返回睡眠期安全修剪器需重点纳入三级定级检验的关键门控/桥接边."""
        return [
            (vocab.feature_id("FEAT_NEGATION"), vocab.concept_id("GATE_NEGATION")),
            (vocab.feature_id("FEAT_TRIG_OVERRIDE"), vocab.concept_id("CONCEPT_OVERRIDE_TO")),
        ]

    @abstractmethod
    def analyze_input(self, text: str, base_extractor: FeatureExtractor) -> SentenceAnalysis:
        """对待处理文本执行底层并行特征提取，返回统一的 `SentenceAnalysis`."""

    def on_awake_supervision(
        self,
        net: Any,
        text: str,
        pos_neurons: List[int],
        annotations: Dict[str, Any],
    ) -> None:
        """可选的三因子监督信号锚定钩子：将标注槽位文本绑定至对应高层概念节点."""
        slot_map = dict(self.target_slots(net.vocab))
        for field_name, span_val in annotations.items():
            if not isinstance(span_val, str) or not span_val.strip() or field_name not in slot_map:
                continue
            slot_id = slot_map[field_name]
            span_str = span_val.strip()
            idx = text.rfind(span_str)
            if idx != -1:
                span_nids = pos_neurons[idx : idx + len(span_str)]
            else:
                span_nids = [
                    net.vocab.get_or_create_char(ch, context_channel=CTX_GENERAL, use_buffer_for_new=False)
                    for ch in span_str
                ]
                net.vocab.record_activations(span_nids)
            for i, nid in enumerate(span_nids):
                net.slow_memory.reinforce_synapse(nid, slot_id, signal_product=1.1, lr=net.supervised_lr)
                if i + 1 < len(span_nids):
                    net.slow_memory.reinforce_synapse(
                        nid, span_nids[i + 1], signal_product=1.2, lr=net.supervised_lr
                    )

    @abstractmethod
    def decode_from_pulses(self, ctx: PulseReadoutContext) -> TaskOutput:
        """结合脉冲汇聚电位、底层特征桥与否定/角色门控解码出最终业务结构化字段."""


class TaskRegistry:
    """下游任务插件全局注册中心，支持按名称动态发现与实例化任务."""

    _registry: Dict[str, Type[BaseTaskAdapter]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseTaskAdapter]], Type[BaseTaskAdapter]]:
        def decorator(adapter_cls: Type[BaseTaskAdapter]) -> Type[BaseTaskAdapter]:
            adapter_cls.task_name = name
            cls._registry[name] = adapter_cls
            return adapter_cls

        return decorator

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> BaseTaskAdapter:
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry.keys()))
            raise KeyError(f"未注册的任务插件 '{name}'，当前可用任务: [{available}]")
        return cls._registry[name](**kwargs)

    @classmethod
    def available_tasks(cls) -> List[str]:
        return sorted(cls._registry.keys())


@dataclass
class SlotRuleSpec:
    """声明式通用槽位规格，用于快速构建新领域原型任务（如工单提取、医疗实体抽取、日程解析）."""

    field_name: str
    concept_name: str
    feature_name: str
    trigger_keywords: Tuple[str, ...] = ()
    value_pattern: Optional[str] = None


class GenericRegexSlotTask(BaseTaskAdapter):
    """零样板代码的声明式槽位提取任务适配器，方便快速将 BioChain-Net 迁移至新业务场景.

    支持自动继承否定门控（“不要…改成…”）与脉冲电位竞争选优。
    """

    def __init__(self, task_name: str, slot_specs: List[SlotRuleSpec]) -> None:
        self.task_name = task_name
        self.slot_specs = slot_specs
        self._compiled_patterns: Dict[str, Optional[Pattern[str]]] = {
            spec.field_name: (re.compile(spec.value_pattern) if spec.value_pattern else None)
            for spec in slot_specs
        }
        self._feature_ids: Dict[str, int] = {}

    def register_schema(self, vocab: CharVocab) -> None:
        vocab.register_feature("FEAT_NEGATION")
        vocab.register_feature("FEAT_TRIG_OVERRIDE")
        vocab.register_concept("GATE_NEGATION")
        vocab.register_concept("CONCEPT_OVERRIDE_TO")
        for spec in self.slot_specs:
            self._feature_ids[spec.feature_name] = vocab.register_feature(spec.feature_name)
            vocab.register_concept(spec.concept_name)

    def target_slots(self, vocab: CharVocab) -> List[Tuple[str, int]]:
        return [(spec.field_name, vocab.concept_id(spec.concept_name)) for spec in self.slot_specs]

    def innate_priors(self, vocab: CharVocab) -> List[PriorSynapseRule]:
        priors = super().innate_priors(vocab)
        for spec in self.slot_specs:
            priors.append(
                PriorSynapseRule(
                    src_name=spec.feature_name,
                    dst_name=spec.concept_name,
                    src_is_feature=True,
                    dst_is_concept=True,
                    signal_product=1.5,
                    lr=0.9,
                )
            )
        return priors

    def analyze_input(self, text: str, base_extractor: FeatureExtractor) -> SentenceAnalysis:
        analysis = base_extractor.analyze(text)
        # 叠加自定义槽位特征触发器
        for spec in self.slot_specs:
            fid = self._feature_ids.get(spec.feature_name)
            if fid is None:
                continue
            for kw in spec.trigger_keywords:
                start = 0
                while True:
                    idx = text.find(kw, start)
                    if idx == -1:
                        break
                    for p in range(idx, idx + len(kw)):
                        if fid not in analysis.profiles[p].feature_ids:
                            analysis.profiles[p].feature_ids.append(fid)
                    start = idx + len(kw)
            pat = self._compiled_patterns.get(spec.field_name)
            if pat is not None:
                for m in pat.finditer(text):
                    for p in range(m.start(), m.end()):
                        if fid not in analysis.profiles[p].feature_ids:
                            analysis.profiles[p].feature_ids.append(fid)
        return analysis

    def decode_from_pulses(self, ctx: PulseReadoutContext) -> TaskOutput:
        text = ctx.text
        neg_w = ctx.get_synapse_weight(
            ctx.vocab.feature_id("FEAT_NEGATION"), ctx.vocab.concept_id("GATE_NEGATION")
        )
        fields: Dict[str, Any] = {}
        slot_confs: Dict[str, float] = {}

        for spec in self.slot_specs:
            accum = ctx.slot_potentials[spec.field_name]
            slot_cid = ctx.vocab.concept_id(spec.concept_name)
            candidates: List[Tuple[float, str]] = []

            pat = self._compiled_patterns.get(spec.field_name)
            if pat is not None:
                for idx, m in enumerate(pat.finditer(text)):
                    s, e = m.start(), m.end()
                    val = m.group(1) if m.lastindex else m.group(0)
                    candidates.append((self._score_span(ctx, accum, slot_cid, s, e, neg_w) + 0.05 * idx, val.strip()))
            else:
                # 基于触发关键词向后扫描到标点边界提取片段
                for kw in sorted(spec.trigger_keywords, key=len, reverse=True):
                    start = 0
                    while True:
                        idx = text.find(kw, start)
                        if idx == -1:
                            break
                        val_s = idx + len(kw)
                        while val_s < len(text) and text[val_s] in " ：:是":
                            val_s += 1
                        val_e = val_s
                        while val_e < len(text) and text[val_e] not in "，,。.；;！!？?\n":
                            val_e += 1
                        if val_e > val_s:
                            span_str = text[val_s:val_e].strip()
                            score = self._score_span(ctx, accum, slot_cid, val_s, val_e, neg_w)
                            candidates.append((score, span_str))
                        start = idx + len(kw)

            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                best_score, best_val = candidates[0]
                fields[spec.field_name] = best_val
                slot_confs[spec.field_name] = round(min(0.98, max(0.35, 0.70 + 0.1 * best_score)), 4)
            else:
                fields[spec.field_name] = ""
                slot_confs[spec.field_name] = 0.2

        overall = sum(slot_confs.values()) / max(1, len(slot_confs))
        return TaskOutput(
            task_name=self.task_name,
            fields=fields,
            overall_confidence=overall,
            used_fallback_slow_path=ctx.slow_mode,
            total_pulse_steps=ctx.total_pulse_steps,
            slot_confidences=slot_confs,
        )

    @staticmethod
    def _score_span(
        ctx: PulseReadoutContext,
        accum: torch.Tensor,
        slot_cid: int,
        s: int,
        e: int,
        neg_w: float,
    ) -> float:
        length = max(1, e - s)
        role_sum = 0.0
        pulse_sum = 0.0
        aff_sum = 0.0
        for p in range(s, e):
            prof = ctx.analysis.profiles[p]
            if prof.is_negated and neg_w > 0.25:
                role_sum -= 2.5
            else:
                role_sum += prof.recipient_role_bias
            nid = ctx.pos_to_neuron[p]
            pulse_sum += float(accum[nid].item())
            aff_sum += ctx.get_synapse_weight(nid, slot_cid)
        return 1.8 * (role_sum / length) + 0.35 * (pulse_sum / length) + 0.6 * (aff_sum / length)
