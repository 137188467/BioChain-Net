"""通用多任务运行底座 (`BioChainRuntime`): 负责组件装配、在线训练、睡眠期整理、字段级 F1 评测与模型持久化."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import json
import time
import torch

from src.consolidation.safe_pruner import PruningReport, SafePruner
from src.consolidation.shortcut_finder import ShortcutFinder
from src.core.fast_memory import FastMemorySTP
from src.core.hierarchy_net import HierarchyNet
from src.core.pulse_engine import ExtractionResult, PulseEngine
from src.core.slow_memory import BlockSparseSlowMemory
from src.features.char_vocab import CharVocab
from src.features.feature_extractor import FeatureExtractor
from src.features.text_normalizer import normalize
from src.hardware.device_manager import DeviceManager, load_simple_yaml
from src.tasks.base_task import BaseTaskAdapter, TaskOutput, TaskRegistry


class BioChainRuntime:
    """整合硬件管理、三层脉冲网络、睡眠提炼与可扩展任务插件的统一编排器."""

    def __init__(
        self,
        hardware_config: Optional[str | Path] = None,
        network_config: Optional[str | Path] = None,
        default_task: Optional[str | BaseTaskAdapter] = None,
        force_backend: Optional[str] = None,
        disable_priors: bool = False,
    ) -> None:
        root_dir = Path(__file__).resolve().parents[2]
        hw_path = Path(hardware_config) if hardware_config else root_dir / "configs" / "hardware.yaml"
        net_path = Path(network_config) if network_config else root_dir / "configs" / "network.yaml"

        net_cfg = load_simple_yaml(net_path) if net_path.exists() else {}
        part_cfg = net_cfg.get("partitions", {})
        awake_cfg = net_cfg.get("awake_learning", {})
        pulse_cfg = net_cfg.get("pulse_inference", {})
        sleep_cfg = net_cfg.get("sleep_consolidation", {})

        self.dm = DeviceManager(config_path=hw_path if hw_path.exists() else None, force_backend=force_backend)

        self.vocab = CharVocab(
            device_manager=self.dm,
            feature_capacity=int(part_cfg.get("feature_capacity", 64)),
            concept_capacity=int(part_cfg.get("concept_capacity", 64)),
            microcolumn_cells=int(part_cfg.get("microcolumn_cells", 4)),
            new_char_buffer_size=int(part_cfg.get("new_char_buffer_size", 512)),
            promotion_min_count=int(part_cfg.get("promotion_min_count", 3)),
            intrinsic_alpha=float(awake_cfg.get("intrinsic_alpha", 0.35)),
        )

        self.extractor = FeatureExtractor()

        self.slow_memory = BlockSparseSlowMemory(
            device_manager=self.dm,
            initial_capacity=self.vocab.capacity,
            top_k=self.dm.top_k_synapses,
            trace_gamma=float(awake_cfg.get("trace_gamma", 0.72)),
            hebb_lr=float(awake_cfg.get("hebb_lr", 0.22)),
            w_max=float(awake_cfg.get("w_max", 2.0)),
            low_priority_scale=float(sleep_cfg.get("low_priority_scale", 0.35)),
        )

        self.fast_memory = FastMemorySTP(
            device_manager=self.dm,
            adjacent_weight=float(pulse_cfg.get("fast_weight_adjacent", 1.35)),
            skip_weight=float(pulse_cfg.get("fast_weight_skip", 0.50)),
        )

        if isinstance(default_task, str):
            task_obj: Optional[BaseTaskAdapter] = TaskRegistry.create(default_task)
        else:
            task_obj = default_task

        self.net = HierarchyNet(
            device_manager=self.dm,
            vocab=self.vocab,
            feature_extractor=self.extractor,
            slow_memory=self.slow_memory,
            fast_memory=self.fast_memory,
            default_task=task_obj,
            supervised_lr=float(awake_cfg.get("supervised_lr", 0.38)),
            preactivation_boost=float(pulse_cfg.get("preactivation_boost", 1.45)),
            disable_priors=disable_priors,
        )

        self.engine = PulseEngine(
            net=self.net,
            kwta_k=int(pulse_cfg.get("kwta_k", 12)),
            firing_threshold=float(pulse_cfg.get("firing_threshold", 0.42)),
            gate_threshold_delta=float(pulse_cfg.get("gate_threshold_delta", 0.18)),
            refractory_steps=int(pulse_cfg.get("refractory_steps", 4)),
            max_pulse_steps=int(pulse_cfg.get("max_pulse_steps", 14)),
            slow_fallback_threshold=float(pulse_cfg.get("slow_fallback_threshold", 0.68)),
        )

        self.shortcut_finder = ShortcutFinder(
            min_support=int(sleep_cfg.get("shortcut_min_support", 2)),
            shortcut_init_weight=float(sleep_cfg.get("shortcut_init_weight", 0.88)),
        )

        self.safe_pruner = SafePruner(
            noise_reuse_threshold=float(sleep_cfg.get("noise_reuse_threshold", 0.15)),
            eval_drop_tolerance=float(sleep_cfg.get("eval_drop_tolerance", 0.01)),
            ltd_decay_factor=float(sleep_cfg.get("ltd_decay_factor", 0.40)),
        )

    def register_task(self, adapter: BaseTaskAdapter) -> None:
        """动态挂载新业务插件到当前运行时."""
        self.net.register_task(adapter)

    def train_online(
        self,
        samples: Iterable[Dict[str, Any]],
        epochs: int = 1,
        task: Optional[str | BaseTaskAdapter] = None,
    ) -> Dict[str, Any]:
        """执行清醒期批量/流式在线赫布训练."""
        sample_list = list(samples)
        t0 = time.perf_counter()
        total_steps = 0
        ep = max(1, epochs)
        n_samples = len(sample_list)
        hebbian_total = ep * n_samples
        head_total = ep * n_samples
        progress = {"running": True, "phase": "hebbian", "epochs": ep,
                    "samples": n_samples, "head_loss": None}
        self._write_progress(progress, t0, total_steps, hebbian_total, 0, head_total)

        for e in range(ep):
            for item in sample_list:
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                labels = item.get("labels") or {
                    k: v for k, v in item.items() if k not in ("text", "category", "id")
                }
                self.net.train_awake_sample(text=text, annotations=labels, task=task)
                total_steps += 1
                if total_steps % 10 == 0:
                    progress.update(phase="hebbian", epoch=e + 1, step=total_steps)
                    self._write_progress(progress, t0, total_steps, hebbian_total, 0, head_total)

        # 训练可学习槽位标注头（神经解码器）：以网络激活为特征，监督学习字段边界
        adapter = self.net.resolve_task(task)
        head_steps = 0
        loss_sum = 0.0
        loss_cnt = 0
        if hasattr(adapter, "train_head"):
            for e in range(ep):
                if hasattr(adapter.head, "set_lr"):
                    adapter.head.set_lr(adapter.head.lr * (0.9 ** e))
                for item in sample_list:
                    text = str(item.get("text", "")).strip()
                    if not text:
                        continue
                    labels = item.get("labels") or {
                        k: v for k, v in item.items() if k not in ("text", "category", "id")
                    }
                    state = self.net.preactivate(text, task=adapter)
                    ctx = self.engine.diffuse_to_context(state, adapter, slow_mode=False)
                    loss = adapter.train_head(ctx, labels)
                    head_steps += 1
                    if loss:
                        loss_sum += loss
                        loss_cnt += 1
                    if head_steps % 5 == 0:
                        progress.update(phase="head", epoch=e + 1, head_step=head_steps,
                                        head_loss=round(loss_sum / max(1, loss_cnt), 4))
                        self._write_progress(progress, t0, total_steps, hebbian_total, head_steps, head_total)

        self.dm.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "samples_processed": total_steps,
            "head_train_steps": head_steps,
            "epochs": ep,
            "head_loss_final": round(loss_sum / max(1, loss_cnt), 4) if loss_cnt else None,
            "active_synapses": self.slow_memory.active_synapse_count(),
            "vocab_stats": self.vocab.stats(),
            "slow_memory_mb": self.slow_memory.tensor_memory_mb(),
            "elapsed_ms": round(elapsed_ms, 2),
            "ms_per_step": round(elapsed_ms / max(1, total_steps), 3),
        }
        self.last_train_stats = stats
        self._write_last_training(stats)
        progress.update(running=False, phase="done", head_step=head_steps,
                        head_loss=stats["head_loss_final"], elapsed_ms=round(elapsed_ms, 1))
        self._write_progress(progress, t0, total_steps, hebbian_total, head_steps, head_total)
        return stats

    def _write_progress(self, progress: dict, t0: float, step: int, total: int,
                        head_step: int, head_total: int) -> None:
        try:
            path = Path(__file__).resolve().parents[2] / "data" / "training_progress.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = dict(progress)
            payload.update(step=step, total_steps=total, head_step=head_step, head_total=head_total,
                           elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                           active_synapses=self.slow_memory.active_synapse_count(),
                           updated_at=time.time())
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def _write_last_training(self, stats: Dict[str, Any]) -> None:
        try:
            path = Path(__file__).resolve().parents[2] / "data" / "last_training.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = dict(stats)
            payload["updated_at"] = time.time()
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def infer(
        self,
        text: str,
        task: Optional[str | BaseTaskAdapter] = None,
        allow_slow_fallback: bool = True,
    ) -> TaskOutput:
        return self.engine.infer(text, task=task, allow_slow_fallback=allow_slow_fallback)

    def extract_recipient(self, text: str, allow_slow_fallback: bool = True) -> ExtractionResult:
        return self.engine.extract(text, allow_slow_fallback=allow_slow_fallback)

    def evaluate_samples(
        self,
        samples: List[Dict[str, Any]],
        eval_fields: Optional[Tuple[str, ...]] = None,
        task: Optional[str | BaseTaskAdapter] = None,
        allow_slow_fallback: bool = True,
    ) -> Dict[str, Any]:
        """统计字段级精确匹配率 / F1 值、全字段完全通过率及单条平均脉冲扩散步数."""
        if not samples:
            return {"field_accuracy": 1.0, "exact_sample_rate": 1.0, "avg_pulse_steps": 0.0, "per_field": {}}

        adapter = self.net.resolve_task(task)
        if eval_fields is None:
            if adapter.task_name == "recipient_extraction":
                fields_to_check: Tuple[str, ...] = (
                    "recipient_name", "phone", "province", "city", "district", "street", "detail_address"
                )
            else:
                fields_to_check = tuple(k for k, _ in adapter.target_slots(self.vocab))
        else:
            fields_to_check = eval_fields

        field_correct: Dict[str, int] = {f: 0 for f in fields_to_check}
        field_total: Dict[str, int] = {f: 0 for f in fields_to_check}
        sample_exact = 0
        total_pulse_steps = 0

        for item in samples:
            text = str(item["text"])
            gold = item.get("labels") or item
            out = self.infer(text, task=adapter, allow_slow_fallback=allow_slow_fallback)
            total_pulse_steps += out.total_pulse_steps

            all_ok = True
            for f in fields_to_check:
                if f not in gold:
                    continue
                gold_val = str(gold[f]).strip()
                pred_val = str(out.fields.get(f, "")).strip()
                field_total[f] += 1
                if normalize(pred_val) == normalize(gold_val):
                    field_correct[f] += 1
                else:
                    all_ok = False
            if all_ok:
                sample_exact += 1

        total_checked = sum(field_total.values())
        total_matched = sum(field_correct.values())
        per_field_acc = {
            f: round(field_correct[f] / max(1, field_total[f]), 4) for f in fields_to_check if field_total[f] > 0
        }
        return {
            "field_accuracy": round(total_matched / max(1, total_checked), 4),
            "exact_sample_rate": round(sample_exact / len(samples), 4),
            "avg_pulse_steps": round(total_pulse_steps / len(samples), 2),
            "per_field": per_field_acc,
        }

    def run_sleep_consolidation(
        self,
        normal_val_samples: List[Dict[str, Any]],
        edge_case_samples: List[Dict[str, Any]],
        task: Optional[str | BaseTaskAdapter] = None,
    ) -> PruningReport:
        """睡眠期离线进化：多路径捷径生成 -> 反例压力校验与 LTD 回滚 -> 三级安全修剪."""
        adapter = self.net.resolve_task(task)
        syn_before = self.slow_memory.active_synapse_count()

        def eval_normal() -> float:
            return float(
                self.evaluate_samples(normal_val_samples, task=adapter, allow_slow_fallback=True)["field_accuracy"]
            )

        def eval_edge() -> float:
            # 用快思考模式探测关键门控边被移除时的直接性能衰退，确保条件/否定边被精准捕获加锁
            return float(
                self.evaluate_samples(edge_case_samples, task=adapter, allow_slow_fallback=False)["field_accuracy"]
            )

        baseline_edge_acc = eval_edge()

        # 1. 多路径统计与跨步捷径写入
        candidates = self.shortcut_finder.discover_shortcuts(self.net.recorded_paths)
        installed = self.shortcut_finder.install_shortcuts(self.slow_memory, candidates)

        # 2. 新捷径的反例压力回归校验（出错则触发 LTD 削弱）
        rolled_back, _ = self.safe_pruner.validate_shortcuts_with_counterexamples(
            slow_memory=self.slow_memory,
            installed_shortcuts=installed,
            eval_fn=eval_edge,
            baseline_acc=baseline_edge_acc,
        )

        all_skipped = set()
        for c in installed:
            all_skipped.update(c.skipped_edges)

        # 3. 三级安全修剪（纯噪音删除 / 高复用中间积木降级 / 条件否定边加锁）
        probe_edges = adapter.critical_guard_probe_edges(self.vocab)
        pruned_cnt, demoted_cnt, locked_cnt, logs = self.safe_pruner.run_three_tier_pruning(
            slow_memory=self.slow_memory,
            recorded_paths=self.net.recorded_paths,
            skipped_edges=all_skipped,
            normal_eval_fn=eval_normal,
            edge_case_eval_fn=eval_edge,
            extra_probe_edges=probe_edges,
        )

        final_edge_acc = float(
            self.evaluate_samples(edge_case_samples, task=adapter, allow_slow_fallback=True)["field_accuracy"]
        )
        syn_after = self.slow_memory.active_synapse_count()

        return PruningReport(
            synapses_before=syn_before,
            synapses_after=syn_after,
            shortcuts_installed=len(installed),
            shortcuts_rolled_back_ltd=rolled_back,
            pruned_noise_edges=pruned_cnt,
            demoted_building_blocks=demoted_cnt,
            locked_guard_edges=locked_cnt,
            baseline_edge_case_acc=baseline_edge_acc,
            final_edge_case_acc=final_edge_acc,
            details=logs,
        )

    def save_checkpoint(self, path: str | Path) -> None:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        recip_task = self.net.tasks.get("recipient_extraction")
        state = {
            "vocab_capacity": self.vocab.capacity,
            "feature_registry": self.vocab.registered_features,
            "concept_registry": self.vocab.registered_concepts,
            "functional_chars": list(self.vocab.functional_chars),
            "char_to_cells": self.vocab.char_to_cells,
            "id_to_label": self.vocab.id_to_label,
            "buffered_chars": self.vocab.buffered_chars,
            "promoted_from_buffer": list(self.vocab.promoted_from_buffer),
            "next_buffer_cursor": self.vocab._next_buffer_cursor,
            "next_main_id": self.vocab._next_main_id,
            "activation_counts": self.vocab.activation_counts.cpu(),
            "intrinsic_weights": self.vocab.intrinsic_weights.cpu(),
            "dynamic_char_freq": self.extractor.dynamic_char_freq,
            "nbr_indices": self.slow_memory.nbr_indices.cpu(),
            "nbr_weights": self.slow_memory.nbr_weights.cpu(),
            "edge_status": self.slow_memory.edge_status.cpu(),
            "edge_usage": self.slow_memory.edge_usage.cpu(),
            "recorded_paths": self.net.recorded_paths,
            "tagging_head": recip_task.head.state_dict() if recip_task is not None and hasattr(recip_task, "head") else None,
            "char_embedding": recip_task.embedding.state_dict() if recip_task is not None and getattr(recip_task, "embedding", None) is not None else None,
            "lexicon_char_w": dict(self.extractor.lexicon.char_w),
            "lexicon_phrase_w": dict(self.extractor.lexicon.phrase_w),
            "recipient_lexicon": {
                "known_provinces": list(getattr(recip_task, "known_provinces", [])),
                "known_cities": list(getattr(recip_task, "known_cities", [])),
                "known_districts": list(getattr(recip_task, "known_districts", [])),
                "city_to_province": dict(getattr(recip_task, "city_to_province", {})),
            }
            if recip_task is not None
            else {},
        }
        torch.save(state, ckpt_path)

    def load_checkpoint(self, path: str | Path) -> None:
        state = torch.load(Path(path), map_location="cpu", weights_only=False)
        cap = int(state["vocab_capacity"])
        if cap > self.vocab.capacity:
            self.vocab._ensure_capacity(cap - 1)

        self.vocab._feature_registry = dict(state["feature_registry"])
        self.vocab._concept_registry = dict(state["concept_registry"])
        self.vocab.functional_chars = set(state["functional_chars"])
        self.vocab.char_to_cells = dict(state["char_to_cells"])
        self.vocab.id_to_label = {int(k): v for k, v in state["id_to_label"].items()}
        self.vocab.buffered_chars = dict(state["buffered_chars"])
        self.vocab.promoted_from_buffer = set(state["promoted_from_buffer"])
        self.vocab._next_buffer_cursor = int(state["next_buffer_cursor"])
        self.vocab._next_main_id = int(state["next_main_id"])
        self.vocab.activation_counts = self.dm.to_device(state["activation_counts"], dtype=torch.float32)
        self.vocab.intrinsic_weights = self.dm.to_device(state["intrinsic_weights"], dtype=torch.float32)

        self.extractor.dynamic_char_freq = dict(state["dynamic_char_freq"])

        if self.slow_memory.capacity < cap:
            self.slow_memory.expand_capacity(self.slow_memory.capacity, cap)
        self.slow_memory.nbr_indices = self.dm.to_device(state["nbr_indices"], dtype=torch.long)
        self.slow_memory.nbr_weights = self.dm.to_device(state["nbr_weights"], dtype=torch.float32)
        self.slow_memory.edge_status = self.dm.to_device(state["edge_status"], dtype=torch.int8)
        self.slow_memory.edge_usage = self.dm.to_device(state["edge_usage"], dtype=torch.float32)
        self.net.recorded_paths = list(state.get("recorded_paths", []))

        lex = state.get("recipient_lexicon", {})
        recip_task = self.net.tasks.get("recipient_extraction")
        if recip_task is not None and lex:
            recip_task.known_provinces.update(lex.get("known_provinces", []))
            recip_task.known_cities.update(lex.get("known_cities", []))
            recip_task.known_districts.update(lex.get("known_districts", []))
            recip_task.city_to_province.update(lex.get("city_to_province", {}))

        head_state = state.get("tagging_head")
        if recip_task is not None and head_state is not None and hasattr(recip_task, "head"):
            # 架构/维度演进后旧检查点头不兼容：跳过加载保留新初始化头，避免推理期矩阵形状崩溃
            if recip_task.head.compatible(head_state):
                recip_task.head.load_state_dict(head_state)
        emb_state = state.get("char_embedding")
        if recip_task is not None and emb_state is not None and getattr(recip_task, "embedding", None) is not None:
            if recip_task.embedding.compatible(emb_state):
                recip_task.embedding.load_state_dict(emb_state)
                recip_task.head.attach_extra_params(recip_task.embedding.parameters())
        if "lexicon_char_w" in state:
            self.extractor.lexicon.char_w = dict(state["lexicon_char_w"])
        if "lexicon_phrase_w" in state:
            self.extractor.lexicon.phrase_w = dict(state["lexicon_phrase_w"])

    @staticmethod
    def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
        file_path = Path(path)
        items: List[Dict[str, Any]] = []
        for line in file_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))
        return items
