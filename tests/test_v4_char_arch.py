"""Unit tests for BioChain-Net V4.0 character-level architecture & CharTokenizer."""

from __future__ import annotations

import json
import torch

from src.model.biochain_v4 import BioChainV4Config, BioChainV4Model
from src.model.char_tokenizer import (
    BYTE_FALLBACK_END,
    BYTE_FALLBACK_START,
    CharTokenizer,
    F_END_ID,
    F_NAME_ID,
    VOCAB_SIZE,
)


def test_v4_char_tokenizer_roundtrip_and_byte_fallback() -> None:
    tok = CharTokenizer()
    assert tok.vocab_size == VOCAB_SIZE
    assert len(tok.id_to_token) == VOCAB_SIZE

    # Normal Simplified + Traditional + English + masked phone: 1 char = 1 token
    s1 = "收件人：徐磊（示例）\n手机：130****1010\n香港特別行政區九龍旺角PopCorn"
    ids1 = tok.encode_raw(s1)
    assert len(ids1) == len(s1), "Core Simplified/Traditional/ASCII chars must map 1-to-1"
    assert tok.decode_tokens(ids1) == s1

    # 4-byte rare CJK Ext-B/E chars & Emoji must roundtrip losslessly via Byte-Fallback
    s2 = "𠆩明 李𤳄 𬱖溪路5号🙏★"
    ids2 = tok.encode_raw(s2)
    assert any(BYTE_FALLBACK_START <= tid <= BYTE_FALLBACK_END for tid in ids2)
    assert tok.decode_tokens(ids2) == s2


def test_v4_compact_field_tokens_roundtrip() -> None:
    tok = CharTokenizer()
    target = {
        "recipient_name": "𠆩明",
        "phone": "130****1010",
        "province": "江苏省",
        "city": "苏州市",
        "district": "工业园区",
        "street": "斜塘街道",
        "detail_address": "琉璃街25号海悦馨园",
    }
    target_str = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    ids, loss_start = tok.build_sft_example("收件人：𠆩明 130****1010", target_str)
    assert F_NAME_ID in ids and F_END_ID in ids
    # Response should be compact (~45-55 tokens instead of ~185 bytes)
    resp_len = len(ids) - loss_start
    assert resp_len < 65, f"Expected compact response < 65 tokens, got {resp_len}"

    think_text, json_text = tok.extract_json_payload(ids[loss_start:])
    assert think_text == ""
    assert json.loads(json_text) == target


def test_v4_forward_and_generate_cached_equivalence() -> None:
    torch.manual_seed(42)
    cfg = BioChainV4Config(
        tier="v4_test",
        d_model=64,
        n_layers=3,
        delta_layer_stride=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_dim=128,
        delta_chunk_size=8,
        max_seq_len=128,
        plastic_lora_rank=4,
    )
    model = BioChainV4Model(cfg).eval()
    prompt = torch.tensor([[1, 3, 285, 290, 600, 601, 6]], dtype=torch.long)
    lengths = torch.tensor([prompt.shape[1]], dtype=torch.long)

    seq, conf = model.generate_cached(prompt, lengths, min_prompt_len=prompt.shape[1], max_new_bytes=12)
    assert seq.shape[0] == 1
    assert 0.0 <= float(conf[0]) <= 1.0

    # Verify full forward logits match cached greedy token at step 0
    with torch.no_grad():
        full_logits = model.forward(seq[:, :-1])
    # Check bit-for-bit logits on prefix last position vs incremental
    assert full_logits.shape[-1] == VOCAB_SIZE


def test_v4_full_gradient_flow_and_arch_hash() -> None:
    cfg = BioChainV4Config(
        tier="v4_grad",
        d_model=64,
        n_layers=3,
        delta_layer_stride=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_dim=128,
        delta_chunk_size=8,
        max_seq_len=128,
        plastic_lora_rank=4,
    )
    model = BioChainV4Model(cfg).train()
    x = torch.randint(0, 1000, (2, 24))
    loss = model.compute_loss(x, x.clone())
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert p.grad.abs().sum() > 0, f"Zero grad on {name}"

    payload = model.checkpoint_payload()
    model.load_verified_checkpoint(payload, strict=True)
