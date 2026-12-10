"""中文快递收件人信息结构化提取任务插件 (`RecipientExtractionTask`)。

识别决策层完全由神经网络驱动：每个槽位独立施加指令门控，脉冲引擎按学习到的
“字符→槽位”突触权重做自顶向下注意门控，解码器仅依据突触权重与脉冲汇聚电位
提取最高激活的连续字符 span，**不使用任何正则表达式或硬编码词表做切分决策**。
词表/规则仅作为底层特征先验（innate_priors）注入网络，最终识别由网络激活决定。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import torch

from src.features.char_vocab import (
    CTX_ADDRESS,
    CTX_NAME,
    CTX_PHONE,
    CharVocab,
)
from src.features.feature_extractor import FeatureExtractor, SentenceAnalysis
from src.core.tagging_head import (
    build_features_pure,
    labels_from_annotations,
    labels_from_annotations_bio,
    labels_per_slot,
    spans_from_labels,
    spans_from_bio,
    spans_per_slot,
    align_span_positions,
)
from src.core.char_embedding import CharEmbedding
from src.core.sequence_tagger import SequenceTagger
from src.tasks.base_task import (
    BaseTaskAdapter,
    PriorSynapseRule,
    PulseReadoutContext,
    TaskOutput,
    TaskRegistry,
)


@TaskRegistry.register("recipient_extraction")
class RecipientExtractionTask(BaseTaskAdapter):
    """中文收件人信息结构化提取插件（纯神经决策层）."""

    task_name = "recipient_extraction"

    def __init__(self) -> None:
        from src.features.admin_divisions import ADMIN

        # 这些词典仅用于监督训练时记录共现，不参与识别决策
        self.known_provinces: Set[str] = set(ADMIN.known_provinces)
        self.known_cities: Set[str] = set(ADMIN.known_cities)
        self.known_districts: Set[str] = set(ADMIN.known_districts)
        self.city_to_province: Dict[str, str] = dict(ADMIN.city_to_province)
        self.county_level_cities: Set[str] = set(ADMIN.county_level_cities)
        # 纯神经序列标注头（BiLSTM+CRF）：嵌入 + 脉冲电位，无规则特征，建模地址长 span
        self._slot_order = ["recipient_name", "phone", "province", "city", "district", "street", "detail_address"]
        self.head = SequenceTagger(feat_dim=len(self._slot_order) * 4 + 64, hidden=64,
                                   num_slots=len(self._slot_order), use_crf=True, scheme="bio_per_slot",
                                   slot_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 3.0])
        self.embedding = None

    def register_schema(self, vocab: CharVocab) -> None:
        features = (
            "FEAT_DIGIT", "FEAT_PHONE_SPAN", "FEAT_SURNAME", "FEAT_RARE_CHAR",
            "FEAT_HIGH_STROKE", "FEAT_PROV_SUFFIX", "FEAT_CITY_SUFFIX", "FEAT_DIST_SUFFIX",
            "FEAT_DETAIL_MARKER", "FEAT_RADICAL_PERSON", "FEAT_RADICAL_PLACE",
            "FEAT_PUNCT_SEP", "FEAT_COMMON_CHAR", "FEAT_LATIN_ALNUM", "FEAT_FILLER_WORD",
            "FEAT_TRIG_RECIPIENT", "FEAT_TRIG_SENDER", "FEAT_TRIG_OVERRIDE",
            "FEAT_NEGATION", "FEAT_PHONE_KW", "FEAT_ADDR_KW", "FEAT_NAME_KW",
        )
        concepts = (
            "SLOT_RECIPIENT_NAME", "SLOT_PHONE", "SLOT_PROVINCE", "SLOT_CITY",
            "SLOT_DISTRICT", "SLOT_STREET", "SLOT_DETAIL_ADDR", "SLOT_SENDER_NAME",
            "CONCEPT_SEND_TO", "CONCEPT_SENDER_ROLE", "CONCEPT_OVERRIDE_TO",
            "GATE_NEGATION", "CONCEPT_NOISE_PAD",
            "BRIDGE_RARE_PERSON", "BRIDGE_CONTINUOUS_DIGITS", "BRIDGE_ADMIN_HIERARCHY",
        )
        for f in features:
            vocab.register_feature(f)
        for c in concepts:
            vocab.register_concept(c)
        vocab.register_functional_chars(
            {"给", "寄", "发", "送", "收", "省", "市", "区", "县", "路", "街", "号", "楼", "室", "的"}
        )
        if self.embedding is None:
            self.embedding = CharEmbedding(vocab.capacity, dim=64, device=vocab.dm.device)
            self.head.attach_extra_params(self.embedding.parameters())
            vocab.register_expand_callback(self._expand_embedding)

    def _expand_embedding(self, old_capacity: int, new_capacity: int) -> None:
        if self.embedding is not None:
            self.embedding.expand_capacity(old_capacity, new_capacity)
            self.head.attach_extra_params(self.embedding.parameters())

    def target_slots(self, vocab: CharVocab) -> List[Tuple[str, int]]:
        # 六个契约字段各自作为独立门控槽位，由脉冲引擎分别扩散激活
        return [
            ("recipient_name", vocab.concept_id("SLOT_RECIPIENT_NAME")),
            ("phone", vocab.concept_id("SLOT_PHONE")),
            ("province", vocab.concept_id("SLOT_PROVINCE")),
            ("city", vocab.concept_id("SLOT_CITY")),
            ("district", vocab.concept_id("SLOT_DISTRICT")),
            ("street", vocab.concept_id("SLOT_STREET")),
            ("detail_address", vocab.concept_id("SLOT_DETAIL_ADDR")),
        ]

    def innate_priors(self, vocab: CharVocab) -> List[PriorSynapseRule]:
        priors = super().innate_priors(vocab)
        priors.extend([
            PriorSynapseRule("FEAT_SURNAME", "BRIDGE_RARE_PERSON", True, True, 1.5, 0.9),
            PriorSynapseRule("FEAT_RARE_CHAR", "BRIDGE_RARE_PERSON", True, True, 1.6, 0.9),
            PriorSynapseRule("FEAT_HIGH_STROKE", "BRIDGE_RARE_PERSON", True, True, 1.1, 0.7),
            PriorSynapseRule("FEAT_RADICAL_PERSON", "BRIDGE_RARE_PERSON", True, True, 1.0, 0.7),
            PriorSynapseRule("BRIDGE_RARE_PERSON", "SLOT_RECIPIENT_NAME", False, True, 1.6, 0.95),
            PriorSynapseRule("FEAT_NAME_KW", "SLOT_RECIPIENT_NAME", True, True, 1.5, 0.9),
            PriorSynapseRule("FEAT_DIGIT", "BRIDGE_CONTINUOUS_DIGITS", True, True, 1.4, 0.85),
            PriorSynapseRule("FEAT_PHONE_SPAN", "BRIDGE_CONTINUOUS_DIGITS", True, True, 1.7, 0.95),
            PriorSynapseRule("BRIDGE_CONTINUOUS_DIGITS", "SLOT_PHONE", False, True, 1.7, 0.95),
            PriorSynapseRule("FEAT_PHONE_KW", "SLOT_PHONE", True, True, 1.5, 0.9),
            PriorSynapseRule("FEAT_PROV_SUFFIX", "BRIDGE_ADMIN_HIERARCHY", True, True, 1.5, 0.9),
            PriorSynapseRule("FEAT_CITY_SUFFIX", "BRIDGE_ADMIN_HIERARCHY", True, True, 1.5, 0.9),
            PriorSynapseRule("FEAT_DIST_SUFFIX", "BRIDGE_ADMIN_HIERARCHY", True, True, 1.5, 0.9),
            PriorSynapseRule("BRIDGE_ADMIN_HIERARCHY", "SLOT_PROVINCE", False, True, 1.3, 0.85),
            PriorSynapseRule("BRIDGE_ADMIN_HIERARCHY", "SLOT_CITY", False, True, 1.3, 0.85),
            PriorSynapseRule("BRIDGE_ADMIN_HIERARCHY", "SLOT_DISTRICT", False, True, 1.3, 0.85),
            PriorSynapseRule("FEAT_PROV_SUFFIX", "SLOT_PROVINCE", True, True, 1.5, 0.9),
            PriorSynapseRule("FEAT_CITY_SUFFIX", "SLOT_CITY", True, True, 1.5, 0.9),
            PriorSynapseRule("FEAT_DIST_SUFFIX", "SLOT_DISTRICT", True, True, 1.5, 0.9),
            PriorSynapseRule("FEAT_DETAIL_MARKER", "SLOT_DETAIL_ADDR", True, True, 1.6, 0.95),
            PriorSynapseRule("FEAT_RADICAL_PLACE", "SLOT_DETAIL_ADDR", True, True, 1.1, 0.75),
            PriorSynapseRule("FEAT_ADDR_KW", "SLOT_DETAIL_ADDR", True, True, 1.4, 0.85),
            PriorSynapseRule("FEAT_TRIG_RECIPIENT", "CONCEPT_SEND_TO", True, True, 1.6, 0.9),
            PriorSynapseRule("CONCEPT_SEND_TO", "SLOT_RECIPIENT_NAME", False, True, 1.6, 0.9),
            PriorSynapseRule("FEAT_TRIG_SENDER", "CONCEPT_SENDER_ROLE", True, True, 1.6, 0.9),
            PriorSynapseRule("CONCEPT_SENDER_ROLE", "SLOT_SENDER_NAME", False, True, 1.6, 0.9),
            PriorSynapseRule("CONCEPT_OVERRIDE_TO", "SLOT_RECIPIENT_NAME", False, True, 1.7, 0.95),
        ])
        return priors

    def critical_guard_probe_edges(self, vocab: CharVocab) -> List[Tuple[int, int]]:
        edges = super().critical_guard_probe_edges(vocab)
        edges.extend([
            (vocab.feature_id("FEAT_RARE_CHAR"), vocab.concept_id("BRIDGE_RARE_PERSON")),
            (vocab.concept_id("BRIDGE_ADMIN_HIERARCHY"), vocab.concept_id("SLOT_CITY")),
        ])
        return edges

    def analyze_input(self, text: str, base_extractor: FeatureExtractor) -> SentenceAnalysis:
        return base_extractor.analyze(text)

    def on_awake_supervision(
        self,
        net: Any,
        text: str,
        pos_neurons: List[int],
        annotations: Dict[str, Any],
    ) -> None:
        vocab = net.vocab
        prov = str(annotations.get("province", "")).strip()
        city = str(annotations.get("city", "")).strip()
        dist = str(annotations.get("district", "")).strip()
        detail = str(annotations.get("detail_address", "")).strip()
        name = str(annotations.get("recipient_name", "")).strip()
        phone = str(annotations.get("phone", "")).strip()

        if prov:
            self.known_provinces.add(prov)
        if city:
            self.known_cities.add(city)
            if prov:
                self.city_to_province[city] = prov
        if dist:
            self.known_districts.add(dist)

        slot_pairs = [
            (name, vocab.concept_id("SLOT_RECIPIENT_NAME"), CTX_NAME, vocab.concept_id("BRIDGE_RARE_PERSON")),
            (phone, vocab.concept_id("SLOT_PHONE"), CTX_PHONE, vocab.concept_id("BRIDGE_CONTINUOUS_DIGITS")),
            (prov, vocab.concept_id("SLOT_PROVINCE"), CTX_ADDRESS, vocab.concept_id("BRIDGE_ADMIN_HIERARCHY")),
            (city, vocab.concept_id("SLOT_CITY"), CTX_ADDRESS, vocab.concept_id("BRIDGE_ADMIN_HIERARCHY")),
            (dist, vocab.concept_id("SLOT_DISTRICT"), CTX_ADDRESS, vocab.concept_id("BRIDGE_ADMIN_HIERARCHY")),
            (detail, vocab.concept_id("SLOT_DETAIL_ADDR"), CTX_ADDRESS, None),
        ]

        for span_text, slot_id, ctx_chan, bridge_id in slot_pairs:
            if not span_text:
                continue
            positions = align_span_positions(text, span_text)
            if positions:
                span_nids = [pos_neurons[p] for p in positions if p < len(pos_neurons)]
            else:
                span_nids = [
                    vocab.get_or_create_char(ch, context_channel=ctx_chan, use_buffer_for_new=False)
                    for ch in span_text
                ]
                vocab.record_activations(span_nids)

            for k_i, nid in enumerate(span_nids):
                net.slow_memory.reinforce_synapse(nid, slot_id, signal_product=1.1, lr=net.supervised_lr)
                if k_i + 1 < len(span_nids):
                    net.slow_memory.reinforce_synapse(
                        nid, span_nids[k_i + 1], signal_product=1.25, lr=net.supervised_lr
                    )
            if span_nids and bridge_id is not None:
                net.record_trajectory([span_nids[0], bridge_id, slot_id])

    def decode_from_pulses(self, ctx: PulseReadoutContext) -> TaskOutput:
        """纯神经解码：可学习标注头对每字符预测槽位标签，聚合连续段为字段."""
        slot_order = self._slot_order
        slot_map = dict(self.target_slots(ctx.vocab))
        cids = [slot_map[n] for n in slot_order]
        if self.embedding is None:
            self.register_schema(ctx.vocab)
        feats = build_features_pure(
            ctx.pos_to_neuron, ctx.slot_potentials, slot_order, ctx.get_weights_batch, cids,
            self.embedding,
        )
        labels = self.head.predict(feats)
        probs = self.head.probs(feats)
        spans = spans_per_slot(labels, slot_order)

        fields: Dict[str, str] = {}
        confs: Dict[str, float] = {}
        for k, name in enumerate(slot_order):
            s, e = spans[name]
            if s is not None:
                fields[name] = ctx.text[s:e]
                idx = torch.tensor([labels[p][k] for p in range(s, e)], device=probs.device)
                conf = float(probs[s:e, k, :].gather(1, idx.unsqueeze(1)).mean().item()) if e > s else 0.1
            else:
                fields[name] = ""
                conf = 0.1
            confs[name] = conf

        overall = sum(confs.values()) / max(1, len(confs))
        if not fields["recipient_name"] or not fields["phone"]:
            overall *= 0.72
        if fields["recipient_name"] and fields["recipient_name"] in fields["detail_address"]:
            overall *= 0.6

        return TaskOutput(
            task_name=self.task_name,
            fields=fields,
            overall_confidence=min(0.99, max(0.05, overall)),
            used_fallback_slow_path=ctx.slow_mode,
            total_pulse_steps=ctx.total_pulse_steps,
            slot_confidences={k: round(v, 4) for k, v in confs.items()},
        )

    def train_head(self, ctx: PulseReadoutContext, annotations: Dict[str, Any]) -> float:
        """用标注 span 监督训练标注头（学习字段边界）."""
        slot_order = self._slot_order
        slot_map = dict(self.target_slots(ctx.vocab))
        cids = [slot_map[n] for n in slot_order]
        if self.embedding is None:
            self.register_schema(ctx.vocab)
        feats = build_features_pure(
            ctx.pos_to_neuron, ctx.slot_potentials, slot_order, ctx.get_weights_batch, cids,
            self.embedding,
        )
        labels = labels_per_slot(ctx.text, annotations, slot_order)
        return self.head.train_step(feats, labels)