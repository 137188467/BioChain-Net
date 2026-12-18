"""Numerical Equivalence, Strict Causality, Lossless LoRA Merge, and Sleep Rollback Tests."""

from __future__ import annotations

import json
from pathlib import Path
import torch

from data._migrate_preserve_trad import is_trad, migrate_row
from src.continual.replay_buffer import EpisodicReplayBuffer, ReplayRecord
from src.continual.sleep_consolidator import RegressionMetrics, SleepConsolidator
from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model
from src.model.delta_memory import ChunkwiseDeltaMemory
from src.pipeline.evaluate import check_mask_fidelity


def test_traditional_detection_ignores_unchanged_mapped_characters() -> None:
    assert not is_trad("☎️收件人：陈思远，深圳市南山区粤海街道高新南一道")
    assert is_trad("收件人：陳思遠，深圳市南山區粤海街道高新南一道")

    row = {
        "category": "missing_prov_aug",
        "raw_text": "收件人：陈思远，深圳市南山区粤海街道高新南一道",
        "target_json": {
            "recipient_name": "陈思远",
            "province": "广东省",
            "city": "深圳市",
            "district": "南山区",
            "street": "粤海街道",
            "detail_address": "高新南一道",
        },
    }
    migrated = migrate_row(row)
    assert migrated["target_json"]["recipient_name"] == "陈思远"
    assert migrated["target_json"]["province"] == "广东省"
    assert migrated["target_json"]["district"] == "南山区"

    traditional_row = {
        **row,
        "raw_text": "收件人：陳思遠，深圳市南山區粤海街道高新南一道",
        "target_json": dict(row["target_json"]),
    }
    traditional = migrate_row(traditional_row)
    assert traditional["target_json"]["recipient_name"] == "陳思远"
    assert traditional["target_json"]["province"] == "廣東省"
    assert traditional["target_json"]["district"] == "南山區"


def test_masked_room_suffix_regression_case_registered() -> None:
    with Path("data/eval_edge_cases/user_hard_cases.jsonl").open(encoding="utf-8") as fh:
        cases = [json.loads(line) for line in fh if line.strip()]
    case = next(item for item in cases if item["id"] == "user_hard_009")
    assert case["text"] == "★收件人：張＊，電話：１３８－＊＊＊＊　８０００轉１２３４，地址：廣東省深圳市南山區高新南一道****室🙏"
    assert case["phone"] == "138****8000-1234"
    assert case["detail_address"] == "高新南一道****室"

    split_case = next(item for item in cases if item["id"] == "user_hard_010")
    assert "所在地区: 广东省广州市黄埔区联和街道" in split_case["text"]
    assert split_case["province"] == "广东省"
    assert split_case["street"] == "联和街道"
    assert split_case["detail_address"] == "开泰大道18号鼎峰国际中心A栋603恒康科技有限公司"

    traditional_case = next(item for item in cases if item["id"] == "user_hard_011")
    assert traditional_case["recipient_name"] == "黃志強"
    assert traditional_case["phone"] == "010-62781234-801"
    assert traditional_case["district"] == "油尖旺區"
    assert traditional_case["detail_address"] == "彌敦道300號"

    hk_trad_case = next(item for item in cases if item["id"] == "user_hard_013")
    assert hk_trad_case["recipient_name"] == "陳小明"
    assert hk_trad_case["phone"] == "00000001"
    assert hk_trad_case["province"] == "香港特別行政區"
    assert hk_trad_case["city"] == "香港島"
    assert hk_trad_case["district"] == "中西區"
    assert hk_trad_case["detail_address"] == "中環皇后大道中000號示例大廈10樓A室"

    hk_probe_path = Path("data/eval_edge_cases/hk_real_probe.jsonl")
    assert hk_probe_path.exists()
    hk_probes = [json.loads(line) for line in hk_probe_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(hk_probes) == 16

    hk_gf_case = next(item for item in cases if item["id"] == "user_hard_014")
    assert hk_gf_case["recipient_name"] == "王美丽"
    assert hk_gf_case["phone"] == "98765432"
    assert hk_gf_case["province"] == "香港特别行政区"
    assert hk_gf_case["city"] == "新界"
    assert hk_gf_case["district"] == "沙田区"
    assert hk_gf_case["detail_address"] == "火炭村12号地下 (G/F)"


def _reference_step_delta_rule(layer: ChunkwiseDeltaMemory, x: torch.Tensor) -> torch.Tensor:
    """Exact sequential reference implementation of M_t = lam_t M_{t-1} + beta_t (v_t - M_{t-1} k_t) k_t^T."""
    bsz, seq_len, _ = x.shape
    q = torch.nn.functional.normalize(
        layer.q_proj(x).view(bsz, seq_len, layer.n_heads, layer.head_dim).transpose(1, 2), p=2, dim=-1, eps=1e-6
    ).float()
    k = torch.nn.functional.normalize(
        layer.k_proj(x).view(bsz, seq_len, layer.n_heads, layer.head_dim).transpose(1, 2), p=2, dim=-1, eps=1e-6
    ).float()
    v = layer.v_proj(x).view(bsz, seq_len, layer.n_heads, layer.head_dim).transpose(1, 2).float()
    lam = torch.sigmoid(layer.forget_proj(x)).transpose(1, 2).unsqueeze(-1).float().clamp(min=1e-4, max=1.0)
    beta = torch.sigmoid(layer.write_proj(x)).transpose(1, 2).unsqueeze(-1).float()

    state = torch.zeros(bsz, layer.n_heads, layer.head_dim, layer.head_dim, dtype=torch.float32)
    outputs: list[torch.Tensor] = []
    for t in range(seq_len):
        kt = k[:, :, t]
        vt = v[:, :, t]
        qt = q[:, :, t]
        lt = lam[:, :, t].unsqueeze(-1)
        bt = beta[:, :, t]
        prev_v = torch.einsum("bhij,bhj->bhi", state, kt)
        ut = bt * (vt - prev_v)
        state = lt * state + torch.einsum("bhi,bhj->bhij", ut, kt)
        ot = torch.einsum("bhij,bhj->bhi", state, qt)
        outputs.append(ot)

    out = torch.stack(outputs, dim=2).to(x.dtype)
    out = layer.out_norm(out).transpose(1, 2).contiguous().view(bsz, seq_len, layer.d_model)
    return layer.o_proj(out * torch.nn.functional.silu(layer.out_gate(x)))


def test_chunkwise_delta_memory_exact_equivalence() -> None:
    torch.manual_seed(7)
    layer = ChunkwiseDeltaMemory(d_model=64, n_heads=4, chunk_size=8, plastic_rank=4).eval()
    x = torch.randn(2, 20, 64)
    with torch.no_grad():
        fast_out = layer(x)
        ref_out = _reference_step_delta_rule(layer, x)
    assert torch.allclose(fast_out, ref_out, atol=1e-4, rtol=1e-4)


def test_strict_byte_causality_no_future_leakage() -> None:
    torch.manual_seed(11)
    cfg = BioChainV2Config(
        tier="causal_test",
        d_model=64,
        n_layers=3,
        delta_layer_stride=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_dim=128,
        delta_chunk_size=8,
        patch_size=2,
        plastic_lora_rank=4,
    )
    model = BioChainV2Model(cfg).eval()
    seq_a = torch.randint(0, 256, (1, 18))
    seq_b = seq_a.clone()
    # Mutate future bytes from index 11 onward
    seq_b[:, 11:] = (seq_b[:, 11:] + 13) % 256
    with torch.no_grad():
        logits_a = model(seq_a)
        logits_b = model(seq_b)
    # Logits at positions 0..10 must be strictly identical (zero future-byte leakage)
    assert torch.allclose(logits_a[:, :11], logits_b[:, :11], atol=1e-5)


def test_plastic_lora_lossless_merge() -> None:
    torch.manual_seed(13)
    cfg = BioChainV2Config(
        tier="lora_merge",
        d_model=64,
        n_layers=3,
        delta_layer_stride=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_dim=128,
        delta_chunk_size=8,
        plastic_lora_rank=4,
    )
    model = BioChainV2Model(cfg).eval()
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        before = model(x)
        merged_count = model.merge_plastic_to_slow()
        after = model(x)
    assert merged_count > 0
    assert torch.allclose(before, after, atol=1e-3)


def test_sleep_regression_gate_auto_rollback(tmp_path: Path) -> None:
    torch.manual_seed(19)
    cfg = BioChainV2Config(
        tier="rollback_test",
        d_model=32,
        n_layers=3,
        delta_layer_stride=3,
        n_heads=2,
        n_kv_heads=2,
        ffn_hidden_dim=64,
        delta_chunk_size=8,
        plastic_lora_rank=2,
    )
    model = BioChainV2Model(cfg)
    dm = DeviceManager(priority=["cpu"], amp_dtype_name="float32")
    buf = EpisodicReplayBuffer(tmp_path / "replay.jsonl")
    buf.append(
        ReplayRecord(
            raw_text="张* 138****8000 深圳市南山区",
            target_json={
                "recipient_name": "张*",
                "phone": "138****8000",
                "province": "广东省",
                "city": "深圳市",
                "district": "南山区",
                "street": "",
                "detail_address": "",
            },
        )
    )
    snap = {k: v.clone() for k, v in model.state_dict().items()}
    consolidator = SleepConsolidator(model, buf, dm, max_allowed_drop=0.005)
    calls = {"n": 0}

    def _simulated_degrading_eval(_m: BioChainV2Model) -> RegressionMetrics:
        calls["n"] += 1
        if calls["n"] == 1:
            return RegressionMetrics(field_accuracy=0.96, exact_match=0.88, mask_fidelity=0.998)
        return RegressionMetrics(field_accuracy=0.91, exact_match=0.80, mask_fidelity=0.998)

    report = consolidator.consolidate(_simulated_degrading_eval, steps=2)
    assert report.rolled_back is True
    assert report.promoted is False
    for k, v in model.state_dict().items():
        assert torch.equal(v, snap[k])


def test_mask_fidelity_anti_hallucination_checker() -> None:
    target = {
        "recipient_name": "张*",
        "phone": "138****8000-1234",
        "province": "广东省",
        "city": "深圳市",
        "district": "南山区",
        "street": "",
        "detail_address": "高新南一道****室",
    }
    hallucinated = {**target, "recipient_name": "张三"}
    assert check_mask_fidelity(target, target) == (True, True)
    assert check_mask_fidelity(target, hallucinated) == (True, False)


def test_incremental_cache_exact_equivalence() -> None:
    """Verify O(T) KV-Cache + DeltaMem M_t + Conv1d buffer matches full-prefix decoding bit-for-bit."""
    torch.manual_seed(29)
    cfg = BioChainV2Config(
        tier="cache_equiv",
        d_model=64,
        n_layers=3,
        delta_layer_stride=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_dim=128,
        delta_chunk_size=8,
        patch_size=2,
        plastic_lora_rank=4,
    )
    model = BioChainV2Model(cfg).eval()
    prompts = torch.randint(0, 256, (2, 13))
    lengths = torch.tensor([11, 13], dtype=torch.long)
    with torch.no_grad():
        seq_ref, conf_ref = model.generate_ragged_batch(prompts, lengths, min_prompt_len=11, max_new_bytes=16)
        seq_cached, conf_cached = model.generate_cached(prompts, lengths, min_prompt_len=11, max_new_bytes=16)
    assert torch.equal(seq_ref, seq_cached)
    assert torch.allclose(conf_ref, conf_cached, atol=1e-4)


def test_bidirectional_orthography_quality_gate() -> None:
    from src.data.trad_converter import check_orthography_gate, to_traditional

    trad = to_traditional("香港岛中环皇后大道中100号示例大厦10楼A室", "s2t")
    assert trad == "香港島中環皇后大道中100號示例大廈10樓A室"

    ok_simp = check_orthography_gate(
        "王美丽 98765432 新界沙田区火炭村12号地下 (G/F)",
        {"province": "香港特别行政区", "city": "新界", "district": "沙田区", "detail_address": "火炭村12号地下 (G/F)"},
    )
    assert ok_simp == []
    bad_simp = check_orthography_gate(
        "王美丽 98765432 新界沙田区火炭村12号地下 (G/F)",
        {"province": "香港特別行政區", "city": "新界", "district": "沙田區", "detail_address": "火炭村12號地下 (G/F)"},
    )
    assert len(bad_simp) > 0

    ok_trad = check_orthography_gate(
        "收件人：陳小明\n電話：+852 0000 0001\n地址：香港島中環皇后大道中000號示例大廈10樓A室",
        {"recipient_name": "陳小明", "province": "香港特別行政區", "city": "香港島", "district": "中西區", "detail_address": "中環皇后大道中000號示例大廈10樓A室"},
    )
    assert ok_trad == []
    bad_trad = check_orthography_gate(
        "收件人：陳小明\n電話：+852 0000 0001\n地址：香港島中環皇后大道中000號示例大廈10樓A室",
        {"recipient_name": "陳小明", "province": "香港特别行政区", "city": "香港岛", "district": "中西区", "detail_address": "中环皇后大道中000号示例大厦10楼A室"},
    )
    assert len(bad_trad) > 0

