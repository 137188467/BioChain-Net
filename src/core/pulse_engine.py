"""领域无关的阶段二受限脉冲扩散、k-WTA 侧抑制、神经元不应期与快慢双轨回退推理引擎.

内核本身不绑定任何特定业务字段，所有目标槽位列表与脉冲电位解码均通过 `BaseTaskAdapter` 插件驱动；
同时保留 `extract()` 便捷方法以兼容默认收件人结构化提取契约。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import torch

from src.core.hierarchy_net import HierarchyNet, PreactivationState
from src.tasks.base_task import BaseTaskAdapter, PulseReadoutContext, TaskOutput


@dataclass
class ExtractionResult:
    """收件人任务结构化提取结果封装（兼容研发设计文档第五章契约）."""

    recipient_name: str
    phone: str
    province: str
    city: str
    district: str
    street: str
    detail_address: str
    overall_confidence: float
    used_fallback_slow_path: bool
    total_pulse_steps: int = 0
    slot_confidences: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_task_output(cls, out: TaskOutput) -> "ExtractionResult":
        f = out.fields
        return cls(
            recipient_name=str(f.get("recipient_name", "")),
            phone=str(f.get("phone", "")),
            province=str(f.get("province", "")),
            city=str(f.get("city", "")),
            district=str(f.get("district", "")),
            street=str(f.get("street", "")),
            detail_address=str(f.get("detail_address", "")),
            overall_confidence=out.overall_confidence,
            used_fallback_slow_path=out.used_fallback_slow_path,
            total_pulse_steps=out.total_pulse_steps,
            slot_confidences=dict(out.slot_confidences),
        )

    def to_contract_dict(self) -> Dict[str, Any]:
        return {
            "recipient_name": self.recipient_name,
            "phone": self.phone,
            "province": self.province,
            "city": self.city,
            "district": self.district,
            "street": self.street,
            "detail_address": self.detail_address,
            "confidence": {
                "overall": round(float(self.overall_confidence), 4),
                "used_fallback_slow_path": bool(self.used_fallback_slow_path),
            },
        }


class PulseEngine:
    """通用指令门控受限脉冲传播引擎（支持任意 `BaseTaskAdapter` 下游任务）."""

    def __init__(
        self,
        net: HierarchyNet,
        kwta_k: int = 12,
        firing_threshold: float = 0.42,
        gate_threshold_delta: float = 0.18,
        refractory_steps: int = 4,
        max_pulse_steps: int = 14,
        slow_fallback_threshold: float = 0.68,
    ) -> None:
        self.net = net
        self.dm = net.dm
        self.kwta_k = kwta_k
        self.firing_threshold = firing_threshold
        self.gate_threshold_delta = gate_threshold_delta
        self.refractory_steps = refractory_steps
        self.max_pulse_steps = max_pulse_steps
        self.slow_fallback_threshold = slow_fallback_threshold

    def infer(
        self,
        text: str,
        task: Optional[str | BaseTaskAdapter] = None,
        allow_slow_fallback: bool = True,
    ) -> TaskOutput:
        """通用多任务脉冲推理入口：支持任意已注册或临时传入的 `BaseTaskAdapter`."""
        adapter = self.net.resolve_task(task)
        clean_text = text.strip()
        if not clean_text:
            empty_fields = {slot_key: "" for slot_key, _ in adapter.target_slots(self.net.vocab)}
            return TaskOutput(adapter.task_name, empty_fields, 0.0, False, 0)

        state = self.net.preactivate(clean_text, task=adapter)
        fast_out = self._diffuse_and_decode(state, adapter, slow_mode=False)

        if allow_slow_fallback and (
            fast_out.overall_confidence < self.slow_fallback_threshold
            or (state.analysis.has_negation_or_override and fast_out.overall_confidence < 0.86)
        ):
            slow_out = self._diffuse_and_decode(state, adapter, slow_mode=True)
            slow_out.used_fallback_slow_path = True
            slow_out.total_pulse_steps += fast_out.total_pulse_steps
            self.net.fast_memory.clear()
            return slow_out

        self.net.fast_memory.clear()
        return fast_out

    def extract(self, text: str, allow_slow_fallback: bool = True) -> ExtractionResult:
        """默认收件人结构化提取便捷接口."""
        task_out = self.infer(text, task="recipient_extraction", allow_slow_fallback=allow_slow_fallback)
        return ExtractionResult.from_task_output(task_out)

    def diffuse_to_context(
        self,
        state: PreactivationState,
        adapter: BaseTaskAdapter,
        slow_mode: bool,
    ) -> PulseReadoutContext:
        sm = self.net.slow_memory
        cap = self.net.vocab.capacity
        total_steps = 0
        slot_potentials: Dict[str, torch.Tensor] = {}
        unique_sent_nodes = set(state.pos_to_neuron)

        for slot_name, slot_concept_id in adapter.target_slots(self.net.vocab):
            spikes = state.initial_spikes.clone()
            refractory = self.dm.zeros((cap,), dtype=torch.int32)
            accum = self.dm.zeros((cap,), dtype=torch.float32)

            gate_bias = self.dm.zeros((cap,), dtype=torch.float32)
            gate_bias[slot_concept_id] = self.gate_threshold_delta * 2.0

            # 自顶向下注意门控：按学习到的“字符→槽位”突触权重偏置句内字符（向量化，提升 GPU 利用率）。
            sent_ids = torch.tensor(sorted(unique_sent_nodes), dtype=torch.long, device=self.dm.device)
            assoc_ws = sm.get_synapse_weights_to(sent_ids, slot_concept_id)
            gate_bias[sent_ids] += self.gate_threshold_delta * 2.0 * torch.clamp(assoc_ws, max=1.5)

            # 检测句内节点或活跃特征是否存在直达当前目标槽位的高权重捷径边
            max_shortcut_w = max(
                (sm.get_synapse_weight(nid, slot_concept_id) for nid in unique_sent_nodes),
                default=0.0,
            )
            step_budget = self.max_pulse_steps
            if not slow_mode and max_shortcut_w >= 0.75:
                step_budget = max(4, self.max_pulse_steps // 2)

            prev_slot_amp = 0.0
            for step in range(step_budget):
                total_steps += 1
                slow_cur = sm.propagate_sparse(
                    spikes,
                    slow_fallback_mode=slow_mode,
                    priority_mask=state.priority_mask,
                )
                fast_cur = self.net.fast_memory.propagate_fast_neuron_currents(spikes, cap)

                potentials = (0.65 * slow_cur + 0.45 * fast_cur + gate_bias) * torch.clamp(
                    self.net.vocab.intrinsic_weights, max=2.2
                )

                potentials = torch.where(refractory > 0, torch.zeros_like(potentials), potentials)
                refractory = torch.clamp(refractory - 1, min=0)

                eff_thresh = max(0.15, self.firing_threshold - self.gate_threshold_delta)
                top_vals, top_idx = self.dm.safe_topk(potentials, k=self.kwta_k)
                fired_mask = top_vals >= eff_thresh

                next_spikes = self.dm.zeros((cap,), dtype=torch.float32)
                if not bool(fired_mask.any()):
                    break

                fired_nodes = top_idx[fired_mask]
                fired_amps = torch.clamp(top_vals[fired_mask], max=2.5)
                next_spikes[fired_nodes] = fired_amps
                accum[fired_nodes] += fired_amps

                char_fired = fired_nodes[fired_nodes >= self.net.vocab.buffer_start]
                if char_fired.numel() > 0:
                    refractory[char_fired] = self.refractory_steps

                slot_amp = float(accum[slot_concept_id].item())
                spikes = next_spikes

                if step >= 2 and slot_amp > 1.2 and abs(slot_amp - prev_slot_amp) < 1e-3:
                    break
                prev_slot_amp = slot_amp

            slot_potentials[slot_name] = accum

        readout_ctx = PulseReadoutContext(
            text=state.text,
            analysis=state.analysis,
            pos_to_neuron=state.pos_to_neuron,
            slot_potentials=slot_potentials,
            slow_mode=slow_mode,
            total_pulse_steps=total_steps,
            vocab=self.net.vocab,
            get_synapse_weight=sm.get_synapse_weight,
            get_weights_batch=sm.get_synapse_weights_to,
        )
        return readout_ctx

    def _diffuse_and_decode(
        self,
        state: PreactivationState,
        adapter: BaseTaskAdapter,
        slow_mode: bool,
    ) -> TaskOutput:
        ctx = self.diffuse_to_context(state, adapter, slow_mode)
        return adapter.decode_from_pulses(ctx)
