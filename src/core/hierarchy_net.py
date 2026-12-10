"""领域无关的三层类脑层级网络：支持挂载任意一个或多个业务 `BaseTaskAdapter` 插件."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set
import torch

from src.core.fast_memory import FastMemorySTP, FastSequenceBinding
from src.core.slow_memory import BlockSparseSlowMemory
from src.features.char_vocab import CharVocab
from src.features.feature_extractor import FeatureExtractor, SentenceAnalysis
from src.features.text_normalizer import normalize
from src.hardware.device_manager import DeviceManager
from src.tasks.base_task import BaseTaskAdapter, PriorSynapseRule
from src.tasks.recipient_task import RecipientExtractionTask


@dataclass
class PreactivationState:
    """阶段一输入阈下预激活输出状态（领域无关）."""

    text: str
    task_name: str
    analysis: SentenceAnalysis
    pos_to_neuron: List[int]
    fast_binding: FastSequenceBinding
    priority_mask: torch.Tensor
    initial_spikes: torch.Tensor


class HierarchyNet:
    """整合底层特征层、中层字符微柱层与高层概念语法链层的可扩展三层类脑网络.

    支持通过 `register_task(adapter)` 动态挂载多个不同下游业务（共享同一神经元词表与快慢双权重核心）。
    """

    def __init__(
        self,
        device_manager: DeviceManager,
        vocab: CharVocab,
        feature_extractor: FeatureExtractor,
        slow_memory: BlockSparseSlowMemory,
        fast_memory: FastMemorySTP,
        default_task: Optional[BaseTaskAdapter] = None,
        supervised_lr: float = 0.38,
        preactivation_boost: float = 1.45,
        disable_priors: bool = False,
    ) -> None:
        self.dm = device_manager
        self.disable_priors = disable_priors
        self.vocab = vocab
        self.extractor = feature_extractor
        self.slow_memory = slow_memory
        self.fast_memory = fast_memory
        self.supervised_lr = supervised_lr
        self.preactivation_boost = preactivation_boost

        self.vocab.register_expand_callback(self.slow_memory.expand_capacity)

        self.recorded_paths: List[List[int]] = []
        self.tasks: Dict[str, BaseTaskAdapter] = {}

        primary_task = default_task if default_task is not None else RecipientExtractionTask()
        self.default_task_name = primary_task.task_name
        self.register_task(primary_task)

    @property
    def default_task(self) -> BaseTaskAdapter:
        return self.tasks[self.default_task_name]

    def register_task(self, adapter: BaseTaskAdapter) -> None:
        """动态挂载新业务插件：自动扩展特征/概念节点并注入该领域的先天桥接先验突触."""
        adapter.register_schema(self.vocab)
        if self.slow_memory.capacity < self.vocab.capacity:
            self.slow_memory.expand_capacity(self.slow_memory.capacity, self.vocab.capacity)

        if not self.disable_priors:
            for rule in adapter.innate_priors(self.vocab):
                self._apply_prior_rule(rule)

        self.tasks[adapter.task_name] = adapter

    def resolve_task(self, task: Optional[str | BaseTaskAdapter] = None) -> BaseTaskAdapter:
        if task is None:
            return self.default_task
        if isinstance(task, BaseTaskAdapter):
            if task.task_name not in self.tasks:
                self.register_task(task)
            return task
        if task not in self.tasks:
            raise KeyError(f"任务 '{task}' 尚未挂载到当前网络，已挂载任务: {list(self.tasks.keys())}")
        return self.tasks[task]

    def _apply_prior_rule(self, rule: PriorSynapseRule) -> None:
        src_id = (
            self.vocab.feature_id(rule.src_name)
            if rule.src_is_feature
            else self.vocab.concept_id(rule.src_name)
        )
        dst_id = (
            self.vocab.concept_id(rule.dst_name)
            if rule.dst_is_concept
            else self.vocab.feature_id(rule.dst_name)
        )
        self.slow_memory.reinforce_synapse(
            src_id=src_id,
            dst_id=dst_id,
            signal_product=rule.signal_product,
            lr=rule.lr,
            status=rule.status,
        )

    def train_awake_sample(
        self,
        text: str,
        annotations: Optional[Dict[str, Any]] = None,
        task: Optional[str | BaseTaskAdapter] = None,
    ) -> Dict[str, int]:
        """清醒期单样本在线学习：适用于任意已挂载的下游任务插件."""
        adapter = self.resolve_task(task)
        text = text.strip()
        self.extractor.observe_corpus_text(text)
        analysis = adapter.analyze_input(text, self.extractor)
        self.slow_memory.reset_trace()

        pos_neurons: List[int] = []
        filler_chain: List[int] = []
        trig_nodes: List[int] = []

        noise_cid = self.vocab.concept_id("CONCEPT_NOISE_PAD")
        trig_recip_fid = self.vocab.registered_features.get("FEAT_TRIG_RECIPIENT", -1)
        send_to_cid = self.vocab.registered_concepts.get("CONCEPT_SEND_TO", -1)
        target_slots = adapter.target_slots(self.vocab)
        primary_slot_cid = target_slots[-1][1] if target_slots else -1

        for prof in analysis.profiles:
            nid = self.vocab.get_or_create_char(
                prof.char,
                context_channel=prof.context_channel,
                use_buffer_for_new=True,
            )
            pos_neurons.append(nid)

            self.slow_memory.step_hebbian_sequence(
                active_post_ids=[nid],
                active_feature_ids=prof.feature_ids,
            )

            for fid in prof.feature_ids:
                self.slow_memory.reinforce_synapse(
                    nid, fid, signal_product=0.7, lr=self.slow_memory.hebb_lr * 0.6
                )

            if prof.is_filler:
                filler_chain.append(nid)
                self.slow_memory.reinforce_synapse(nid, noise_cid, signal_product=0.5, lr=0.15)

            if trig_recip_fid in prof.feature_ids and send_to_cid >= 0:
                trig_nodes.append(nid)
                self.slow_memory.reinforce_synapse(
                    nid, send_to_cid, signal_product=1.1, lr=self.supervised_lr
                )

        self.vocab.record_activations(pos_neurons)

        if primary_slot_cid >= 0 and send_to_cid >= 0 and trig_nodes:
            prefix = filler_chain[:3] if filler_chain else []
            self.record_trajectory(prefix + trig_nodes[:2] + [send_to_cid, primary_slot_cid])

        if annotations:
            adapter.on_awake_supervision(self, text, pos_neurons, annotations)
            # 特征层词表先验由监督 span 经验改写（可学习特征）
            self.extractor.learn_from_supervision(text, annotations, lr=self.supervised_lr)

        return {
            "seq_len": len(pos_neurons),
            "active_synapses": self.slow_memory.active_synapse_count(),
        }

    def record_trajectory(self, path: List[int]) -> None:
        dedup: List[int] = []
        for nid in path:
            if not dedup or dedup[-1] != nid:
                dedup.append(nid)
        if len(dedup) >= 3:
            self.recorded_paths.append(dedup)
            if len(self.recorded_paths) > 4096:
                self.recorded_paths = self.recorded_paths[-2048:]

    def preactivate(
        self,
        text: str,
        task: Optional[str | BaseTaskAdapter] = None,
    ) -> PreactivationState:
        """阶段一：前向扫描输入文本，构建优先激活子图掩码与短时快权重序列绑定."""
        adapter = self.resolve_task(task)
        text = text.strip()
        analysis = adapter.analyze_input(text, self.extractor)
        pos_to_neuron: List[int] = []
        active_features: Set[int] = set()

        for prof in analysis.profiles:
            cells = self.vocab.lookup_char_cells(prof.char)
            chan_idx = min(max(0, prof.context_channel), len(cells) - 1)
            pos_to_neuron.append(cells[chan_idx])
            active_features.update(prof.feature_ids)

        cap = self.vocab.capacity
        if self.slow_memory.capacity < cap:
            self.slow_memory.expand_capacity(self.slow_memory.capacity, cap)

        fast_binding = self.fast_memory.build_for_sentence(
            analysis=analysis,
            pos_to_neuron=pos_to_neuron,
            vocab_capacity=cap,
        )

        priority_mask = self.dm.zeros((cap,), dtype=torch.float32)
        priority_mask[: self.vocab.buffer_start] = 1.0

        initial_spikes = self.dm.zeros((cap,), dtype=torch.float32)
        for fid in active_features:
            if 0 <= fid < cap:
                initial_spikes[fid] = 1.0

        # 否定门控的脉冲级抑制由学习到的慢权重介导：门控越强，被否定区间初始放电越弱；
        # 门控缺失（未学习/被消融）时抑制解除，被否定实体以全强度参与竞争。
        neg_fid = self.vocab.registered_features.get("FEAT_NEGATION", -1)
        neg_cid = self.vocab.registered_concepts.get("GATE_NEGATION", -1)
        neg_gate_w = (
            self.slow_memory.get_synapse_weight(neg_fid, neg_cid)
            if neg_fid >= 0 and neg_cid >= 0
            else 0.0
        )
        neg_spike_scale = max(0.15, 1.0 - 0.55 * min(1.5, neg_gate_w) / 1.5)

        for pos, nid in enumerate(pos_to_neuron):
            prof = analysis.profiles[pos]
            priority_mask[nid] = self.preactivation_boost
            base_amp = 0.35 if prof.is_filler else 0.85
            if prof.is_negated:
                base_amp *= neg_spike_scale
            intrinsic_w = float(self.vocab.intrinsic_weights[nid].item())
            initial_spikes[nid] = max(initial_spikes[nid].item(), base_amp * min(1.8, intrinsic_w))

        return PreactivationState(
            text=text,
            task_name=adapter.task_name,
            analysis=analysis,
            pos_to_neuron=pos_to_neuron,
            fast_binding=fast_binding,
            priority_mask=priority_mask,
            initial_spikes=initial_spikes,
        )
