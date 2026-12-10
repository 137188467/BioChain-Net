"""BioChain-Net 跨硬件算子、M1-M4 全里程碑机制与跨领域新应用扩展单元测试."""

from __future__ import annotations

from pathlib import Path
import torch
import pytest

from src.core.slow_memory import EDGE_EMPTY, EDGE_LOCKED_GUARD, EDGE_LOW_PRIORITY
from src.hardware.device_manager import DeviceManager
from src.pipeline.extract_recipient import extract_recipient_json
from src.pipeline.runtime import BioChainRuntime
from src.tasks.base_task import GenericRegexSlotTask, SlotRuleSpec


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT_DIR / "data" / "train_corpus" / "recipient_train.jsonl"
EDGE_PATH = ROOT_DIR / "data" / "eval_edge_cases" / "recipient_edge_cases.jsonl"


@pytest.fixture(scope="module")
def trained_runtime() -> BioChainRuntime:
    rt = BioChainRuntime(default_task="recipient_extraction")
    train_samples = rt.load_jsonl(TRAIN_PATH)
    rt.train_online(train_samples, epochs=2)
    return rt


def test_m1_hardware_and_block_sparse_hebbian(trained_runtime: BioChainRuntime) -> None:
    """验证 M1：硬件抽象层自动绑定、基础稀疏算子、无 O(N^2) 分块扩容与省市共现赫布连接."""
    dm = trained_runtime.dm
    summary = dm.summary()
    assert summary["backend"] in ("npu", "rocm", "cuda", "directml", "cpu")
    assert summary["block_size"] >= 1024

    # 验证安全 Top-K 与一维脉冲电流汇聚算子
    vec = dm.to_device(torch.tensor([0.2, 1.5, 0.9, 3.1, 0.4], dtype=torch.float32))
    top_v, top_i = dm.safe_topk(vec, k=2)
    assert top_i.tolist() == [3, 1]
    assert pytest.approx(top_v[0].item(), rel=1e-4) == 3.1

    target = dm.zeros((4,), dtype=torch.float32)
    idx = dm.to_device(torch.tensor([1, -1, 3, 1], dtype=torch.long))
    src = dm.to_device(torch.tensor([0.5, 9.0, 1.2, 0.3], dtype=torch.float32))
    dm.safe_scatter_add_1d(target, idx, src)
    assert pytest.approx(target[1].item(), rel=1e-4) == 0.8
    assert pytest.approx(target[3].item(), rel=1e-4) == 1.2

    # 验证高频词“深圳”在慢权重中已建立强有向赫布连接，且神经元固有权重已增长
    vocab = trained_runtime.vocab
    shen_id = vocab.lookup_char_cells("深")[0]
    zhen_id = vocab.lookup_char_cells("圳")[0]
    w_shen_zhen = trained_runtime.slow_memory.get_synapse_weight(shen_id, zhen_id)
    assert w_shen_zhen > 0.35
    assert float(vocab.intrinsic_weights[shen_id].item()) > 1.0

    # 验证预分配分块扩容（不会创建 N*N 稠密矩阵）
    old_cap = vocab.capacity
    vocab._ensure_capacity(old_cap + 10)
    assert vocab.capacity == old_cap + vocab.block_size
    assert trained_runtime.slow_memory.nbr_indices.shape == (vocab.capacity, dm.top_k_synapses)
    assert trained_runtime.slow_memory.tensor_memory_mb() < 50.0


def test_m2_rare_char_fast_weights_and_preactivation(trained_runtime: BioChainRuntime) -> None:
    """验证 M2：生僻字特征自下而上触发、短时快权重临时焊通陌生序列、优先激活子图屏蔽无关字."""
    sample = "请寄给广东省深圳市南山区科技园B座1904室的蹇彧，电话13987654321"
    state = trained_runtime.net.preactivate(sample)

    rare_fid = trained_runtime.vocab.feature_id("FEAT_RARE_CHAR")
    jian_pos = sample.index("蹇")
    yu_pos = sample.index("彧")
    assert rare_fid in state.analysis.profiles[jian_pos].feature_ids
    assert rare_fid in state.analysis.profiles[yu_pos].feature_ids

    # 验证短时快权重已将从未共现的“蹇 -> 彧”临时强连接
    adj_targets = dict(state.fast_binding.pos_adj[jian_pos])
    assert yu_pos in adj_targets
    assert adj_targets[yu_pos] >= 1.0

    # 验证优先激活子图将未出现在句中的其他城市字（如“杭”）严格抑制为 0
    hang_id = trained_runtime.vocab.lookup_char_cells("杭")[0]
    assert float(state.priority_mask[hang_id].item()) == 0.0


def test_m3_recipient_extraction_contract_and_edge_cases(trained_runtime: BioChainRuntime) -> None:
    """验证 M3：收件人结构化 JSON Schema 契约及生僻名、寄收混淆、否定改寄、无标点粘连全量边界集."""
    contract_json = extract_recipient_json(
        "我是张伟13800138000，麻烦帮我寄个顺丰给广东省深圳市南山区高新南一道科技园B座1904室的蹇彧，电话13987654321",
        runtime=trained_runtime,
    )
    assert contract_json["recipient_name"] == "蹇彧"
    assert contract_json["phone"] == "13987654321"
    assert contract_json["province"] == "广东省"
    assert contract_json["city"] == "深圳市"
    assert contract_json["district"] == "南山区"
    assert contract_json["detail_address"] == "高新南一道科技园B座1904室"
    assert isinstance(contract_json["confidence"]["overall"], float)
    assert contract_json["confidence"]["overall"] > 0.65
    assert isinstance(contract_json["confidence"]["used_fallback_slow_path"], bool)

    edge_samples = trained_runtime.load_jsonl(EDGE_PATH)
    metrics = trained_runtime.evaluate_samples(edge_samples)
    assert metrics["field_accuracy"] >= 0.95, f"边界测试集准确率不达标: {metrics}"
    assert metrics["exact_sample_rate"] >= 0.85, f"边界测试集整句通过率不达标: {metrics}"


def test_m4_sleep_consolidation_pruning_and_checkpoint(tmp_path: Path) -> None:
    """验证 M4：多路径捷径缩短脉冲步数、三级安全修剪（删除噪音/降级积木/加锁否定边）及持久化."""
    rt = BioChainRuntime(default_task="recipient_extraction")
    train_samples = rt.load_jsonl(TRAIN_PATH)
    edge_samples = rt.load_jsonl(EDGE_PATH)
    rt.train_online(train_samples, epochs=2)

    before_metrics = rt.evaluate_samples(edge_samples)
    report = rt.run_sleep_consolidation(train_samples, edge_samples)
    after_metrics = rt.evaluate_samples(edge_samples)

    assert report.shortcuts_installed >= 1
    # 验证否定门控边在反例校验中被自动识别并加锁为 EDGE_LOCKED_GUARD，不可被物理删除
    neg_fid = rt.vocab.feature_id("FEAT_NEGATION")
    neg_cid = rt.vocab.concept_id("GATE_NEGATION")
    assert not rt.slow_memory.set_edge_status(neg_fid, neg_cid, EDGE_EMPTY)

    # 验证存在被修剪的噪音边与被降级的高复用中间积木，且边界集准确率不回退
    assert report.pruned_noise_edges >= 1
    assert report.demoted_building_blocks >= 1
    assert report.locked_guard_edges >= 1
    assert after_metrics["field_accuracy"] >= before_metrics["field_accuracy"] - 0.01

    # 验证检查点保存与重载一致性
    ckpt_file = tmp_path / "model_sleep.pt"
    rt.save_checkpoint(ckpt_file)
    rt_reloaded = BioChainRuntime(default_task="recipient_extraction")
    rt_reloaded.load_checkpoint(ckpt_file)
    reloaded_metrics = rt_reloaded.evaluate_samples(edge_samples)
    assert reloaded_metrics["field_accuracy"] == after_metrics["field_accuracy"]


def test_extensibility_custom_medical_task_on_same_core() -> None:
    """验证跨应用扩展能力：不修改任何 core 代码，在同一脉冲网络上动态挂载全新的医疗处方提取任务."""
    rt = BioChainRuntime(default_task="recipient_extraction")
    rt.train_online(rt.load_jsonl(TRAIN_PATH), epochs=1)

    medical_task = GenericRegexSlotTask(
        task_name="medical_prescription",
        slot_specs=[
            SlotRuleSpec(
                field_name="patient_name",
                concept_name="SLOT_MED_PATIENT",
                feature_name="FEAT_MED_PATIENT_KW",
                trigger_keywords=("患者", "病人"),
                value_pattern=r"(?:患者|病人)[:：是]?([\u4e00-\u9fa5]{2,4})",
            ),
            SlotRuleSpec(
                field_name="drug_name",
                concept_name="SLOT_MED_DRUG",
                feature_name="FEAT_MED_DRUG_KW",
                trigger_keywords=("开具", "处方", "服用", "改成", "改为"),
                value_pattern=r"(?:开具|服用|不要开|改成|改为)([\u4e00-\u9fa5]{3,6}?)(?=\d)",
            ),
            SlotRuleSpec(
                field_name="dosage",
                concept_name="SLOT_MED_DOSAGE",
                feature_name="FEAT_MED_DOSAGE",
                value_pattern=r"(\d+(?:\.\d+)?\s*(?:mg|g|ml|片|粒))",
            ),
        ],
    )
    rt.register_task(medical_task)

    med_train = [
        {
            "text": "患者林黛玉，处方开具头孢克肟100mg",
            "patient_name": "林黛玉",
            "drug_name": "头孢克肟",
            "dosage": "100mg",
        }
    ]
    rt.train_online(med_train, epochs=2, task="medical_prescription")

    # 测试带“不要…改成…”否定与覆盖冲突的医疗指令，验证通用否定门控跨领域直接生效
    med_out = rt.infer(
        "患者林黛玉，原本不要开阿莫西林250mg了，改成头孢克肟100mg",
        task="medical_prescription",
    )
    assert med_out.fields["patient_name"] == "林黛玉"
    assert med_out.fields["drug_name"] == "头孢克肟"
    assert med_out.fields["dosage"] == "100mg"

    # 同时验证原有快递收件人插件在同一网络内依然正常工作、互不干扰
    courier_out = rt.extract_recipient(
        "收件人：钱学森，电话13910002000，北京市海淀区中关村南大街5号1号楼805室"
    )
    assert courier_out.recipient_name == "钱学森"
    assert courier_out.phone == "13910002000"
