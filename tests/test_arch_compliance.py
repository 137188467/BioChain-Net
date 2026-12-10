"""Automated BioChain-Net V2.0 Compliance & Anti-Drift Hard Gate Suite.

Enforces biochain_net.md Chapter 9 & CONSTRAINTS.md:
1. AST Zero-Rule Scan: forbids `re`, `regex`, `opencc`, `zhconv`, and `data/admin` in
   `src/model/` and `src/pipeline/infer.py`.
2. AST Zero-Sync Scan: forbids `.item()`, `.cpu()`, `.tolist()` inside `src/model/`.
3. Architecture Hash Lock: deterministic arch_hash and mismatch rejection on checkpoint load.
4. Full-Chain Non-Zero Gradient Flow: every trainable parameter across ByteEncoder,
   PatchCodec, GQA Slow Weights, DeltaMem Fast Weights, PlasticLoRA, and ByteDecoder
   receives non-None, non-zero gradient.
5. Random-Weight Anti-Cheat Probe: an untrained random-weight model MUST NOT output valid
   canonical Chinese provinces or clean phone numbers.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model
from src.pipeline.infer import infer_single

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {"re", "regex", "opencc", "zhconv", "jieba", "pypinyin"}
FORBIDDEN_SYNC_CALLS = {"item", "cpu", "tolist"}


def _iter_model_and_infer_files() -> list[Path]:
    files = sorted((ROOT / "src" / "model").glob("*.py"))
    infer_file = ROOT / "src" / "pipeline" / "infer.py"
    if infer_file.exists():
        files.append(infer_file)
    return files


def test_ast_zero_rule_imports_and_admin_dict_lock() -> None:
    violations: list[str] = []
    for path in _iter_model_and_infer_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in FORBIDDEN_IMPORTS:
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno} imports forbidden '{root_mod}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in FORBIDDEN_IMPORTS:
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno} imports from forbidden '{root_mod}'")
        if "data/admin" in source or "adminDivisions" in source:
            violations.append(f"{path.relative_to(ROOT)} references external administrative dictionary")
    assert not violations, "Zero-rule red line violated:\n" + "\n".join(violations)


def test_ast_zero_hotpath_sync_in_model() -> None:
    violations: list[str] = []
    for path in sorted((ROOT / "src" / "model").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in FORBIDDEN_SYNC_CALLS:
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno} calls '.{node.func.attr}()'")
    assert not violations, "GPU hot-path sync red line violated:\n" + "\n".join(violations)


def test_arch_hash_checkpoint_lock() -> None:
    cfg_a = BioChainV2Config(tier="test_a", d_model=64, n_layers=3, delta_layer_stride=3, n_heads=4, n_kv_heads=2, ffn_hidden_dim=128)
    cfg_b = BioChainV2Config(tier="test_b", d_model=96, n_layers=3, delta_layer_stride=3, n_heads=4, n_kv_heads=2, ffn_hidden_dim=192)
    assert cfg_a.arch_hash != cfg_b.arch_hash

    model_a = BioChainV2Model(cfg_a)
    model_b = BioChainV2Model(cfg_b)
    payload_a = model_a.checkpoint_payload()

    model_a.load_verified_checkpoint(payload_a)
    with pytest.raises(ValueError, match="Architecture hash mismatch"):
        model_b.load_verified_checkpoint(payload_a)


def test_full_chain_nonzero_gradient_flow() -> None:
    cfg = BioChainV2Config(
        tier="grad_check",
        d_model=64,
        n_layers=3,
        delta_layer_stride=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_dim=128,
        delta_chunk_size=8,
        max_byte_len=128,
        plastic_lora_rank=4,
    )
    model = BioChainV2Model(cfg)
    model.train()
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    loss = model.compute_loss(x, x.clone())
    loss.backward()

    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    zeros = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum() == 0]
    assert not missing, f"Disconnected parameters (grad is None): {missing}"
    assert not zeros, f"Dead parameters (zero grad): {zeros}"


def test_random_weight_anti_cheat_probe() -> None:
    """An untrained random-weight model must NOT magically extract provinces or clean phones."""
    torch.manual_seed(0)
    cfg = BioChainV2Config(
        tier="anti_cheat",
        d_model=64,
        n_layers=3,
        delta_layer_stride=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_dim=128,
        delta_chunk_size=8,
        max_byte_len=128,
        plastic_lora_rank=4,
    )
    model = BioChainV2Model(cfg)
    raw = "★收件人：張三，電話：１３８－００１３　８０００轉１２３４，廣東省深圳市南山區高新南一道1904室"
    out = infer_single(model, raw, torch.device("cpu"), max_new_bytes=64)
    assert out["fields"]["province"] != "广东省", "Random weights extracted canonical province -> hidden rule leak!"
    assert out["fields"]["phone"] != "13800138000-1234", "Random weights cleaned phone -> hidden regex leak!"
