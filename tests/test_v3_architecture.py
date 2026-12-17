"""Unit & Compliance Tests for BioChain-Net V3.0 UTF-8 Boundary-Aware Patch Architecture."""

from __future__ import annotations

import torch

from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model
from src.model.byte_tokenizer import BOS_ID, ByteTokenizer, JSON_START_ID, TASK_ID
from src.model.utf8_patcher import compute_utf8_boundary_plan


def _make_tiny_v3_model() -> BioChainV2Model:
    torch.manual_seed(42)
    cfg = BioChainV2Config(
        tier="v3_test",
        patch_mode="utf8_boundary_4b",
        patch_size=4,
        d_model=64,
        n_layers=3,
        delta_layer_stride=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_dim=128,
        delta_chunk_size=8,
        plastic_lora_rank=4,
    )
    return BioChainV2Model(cfg).eval()


def test_v3_cjk_translation_invariance_across_ascii_parity() -> None:
    """A Chinese char must ALWAYS occupy offsets (0, 1, 2) regardless of preceding ASCII count."""
    tok = ByteTokenizer()
    # Odd vs even preceding ASCII digits glued to "高雄市"
    s_odd = [BOS_ID] + tok.encode_raw("1高雄市")
    s_even = [BOS_ID] + tok.encode_raw("12高雄市")
    s_four = [BOS_ID] + tok.encode_raw("1234高雄市")
    s_five = [BOS_ID] + tok.encode_raw("12345高雄市")

    for seq in (s_odd, s_even, s_four, s_five):
        t = torch.tensor([seq], dtype=torch.long)
        pid, off, closes, starts = compute_utf8_boundary_plan(t, max_ascii_patch=4)
        # Find where '高' (0xE9 0xAB 0x98) starts
        idx = seq.index(0xE9)
        assert starts[0, idx].item() is True
        assert off[0, idx : idx + 3].tolist() == [0, 1, 2]
        assert closes[0, idx : idx + 3].tolist() == [False, False, True]
        assert pid[0, idx].item() == pid[0, idx + 1].item() == pid[0, idx + 2].item()


def test_v3_strict_causality_no_future_byte_leakage() -> None:
    """Modifying any byte at position >= k must NEVER change logits at positions 0..k-1."""
    model = _make_tiny_v3_model()
    tok = ByteTokenizer()
    base_ids = [BOS_ID, TASK_ID] + tok.encode_raw("蔡依林0922333444高雄市🙏A") + [JSON_START_ID]
    seq_a = torch.tensor([base_ids], dtype=torch.long)

    # Test mutating right after ASCII run, mid-CJK, and right after CJK
    for cut in (5, 11, 14, 18, len(base_ids) - 2):
        mutated = list(base_ids)
        mutated[cut] = ord("Z") if mutated[cut] != ord("Z") else ord("9")
        seq_b = torch.tensor([mutated], dtype=torch.long)
        with torch.no_grad():
            logits_a = model(seq_a)
            logits_b = model(seq_b)
        assert torch.allclose(logits_a[:, :cut], logits_b[:, :cut], atol=1e-5), f"Future leakage at cut={cut}"


def test_v3_streaming_cache_exact_equivalence() -> None:
    """O(T) streaming UTF-8 cached decoding must match full-prefix forward bit-for-bit."""
    model = _make_tiny_v3_model()
    tok = ByteTokenizer()
    for text in (
        "蔡依林0922333444高雄市🙏",
        "12345ABCD",
        "王美丽 98765432 火炭村12号(G/F)",
    ):
        prompt_ids = tok.build_prompt_ids(text)
        prompt = torch.tensor([prompt_ids], dtype=torch.long)
        lengths = torch.tensor([len(prompt_ids)], dtype=torch.long)
        with torch.no_grad():
            seq_ref, conf_ref = model.generate_ragged_batch(
                prompt, lengths, min_prompt_len=len(prompt_ids), max_new_bytes=20
            )
            seq_cached, conf_cached = model.generate_cached(
                prompt, lengths, min_prompt_len=len(prompt_ids), max_new_bytes=20
            )
        assert torch.equal(seq_ref, seq_cached), f"Mismatch on '{text}'"
        assert torch.allclose(conf_ref, conf_cached, atol=1e-4), f"Conf mismatch on '{text}'"


def test_v3_arch_hash_distinct_from_v2() -> None:
    v2 = BioChainV2Config(tier="v2_small", patch_mode="fixed", patch_size=2)
    v3 = BioChainV2Config(tier="v3_small", patch_mode="utf8_boundary_4b", patch_size=4)
    assert v2.arch_hash == "5855fa9e9f16e2629dbba3bf9dc10f794439095a2e8f98ef73a127c730d232d3"
    assert v3.arch_hash != v2.arch_hash
