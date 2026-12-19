"""Export BioChain-Net V2.0 checkpoint to a LibTorch-loadable TorchScript weight archive.

Usage:
    python deploy/cpp/export_weights.py \
        --config configs/model_v2_base.yaml \
        --checkpoint checkpoints/sft_v2_base.pt \
        --out-dir deploy/cpp/exported \
        --dtype int4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.infer import infer_single, load_model_from_config


_SKIP_QUANT_KEYS = {
    "patch_encoder.byte_embedding.weight",
    "byte_decoder.pos_in_patch.weight",
}

INT4_GROUP_SIZE = 32


class WeightArchive(nn.Module):
    """Pure tensor container loadable via torch::jit::load() in C++ LibTorch."""

    def __init__(self, state_dict: dict[str, torch.Tensor], quant_mode: str = "float32", tie_word_embeddings: bool = False) -> None:
        super().__init__()
        # Register tensors as buffers with dots replaced by '__' so TorchScript preserves every key cleanly.
        for key, tensor in state_dict.items():
            # Skip plastic_a / plastic_b since prepare_for_inference() already folded them into .weight
            if key.endswith(".plastic_a") or key.endswith(".plastic_b"):
                continue
            # When weight-tied (V4), skip duplicate lm_head.weight (C++ shares token_embedding.weight)
            if tie_word_embeddings and key == "lm_head.weight":
                continue
            t = tensor.detach().cpu().contiguous()
            is_quant_linear = (
                key.endswith(".weight")
                and t.ndim == 2
                and key not in _SKIP_QUANT_KEYS
            )
            if quant_mode == "int4" and is_quant_linear and (t.shape[1] % INT4_GROUP_SIZE == 0):
                t_f = t.float().view(t.shape[0], -1, INT4_GROUP_SIZE)
                max_abs = t_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                scale = (max_abs / 7.0).squeeze(-1).to(torch.float32)
                q = torch.round(t_f / scale.unsqueeze(-1)).clamp(-7, 7).to(torch.int16) + 8  # [1..15]
                lo = q[:, :, :16]
                hi = q[:, :, 16:]
                packed = (lo | (hi << 4)).to(torch.uint8).contiguous()
                safe_base = key.replace(".", "__")
                self.register_buffer(f"{safe_base}__qint4", packed)
                self.register_buffer(f"{safe_base}__scale4", scale.contiguous())
            elif quant_mode in ("int8", "int4") and is_quant_linear:
                t_f = t.float()
                max_abs = t_f.abs().amax(dim=1).clamp(min=1e-8)
                scale = (max_abs / 127.0).to(torch.float32)
                q_int8 = torch.round(t_f / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
                safe_base = key.replace(".", "__")
                self.register_buffer(f"{safe_base}__qint8", q_int8.contiguous())
                self.register_buffer(f"{safe_base}__scale", scale.contiguous())
            else:
                safe_name = key.replace(".", "__")
                self.register_buffer(safe_name, t)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BioChain-Net V2 weights for C++ LibTorch")
    parser.add_argument("--config", default="configs/model_v2_base.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/sft_v2_base.pt")
    parser.add_argument("--out-dir", default="deploy/cpp/exported")
    parser.add_argument("--dtype", choices=["float32", "int8", "int4", "bfloat16", "float16"], default="float32")
    args = parser.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_model_from_config(
        ROOT / args.config,
        ROOT / args.checkpoint,
        optimize_for_inference=True,
    )

    dtype_map = {
        "float32": torch.float32,
        "int8": torch.float32,
        "int4": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    target_dtype = dtype_map[args.dtype]
    model = model.to(dtype=target_dtype).cpu().eval()

    # Generate reference test cases from Python before saving
    sample_inputs = [
        "收件人：张三，13800138000，北京市朝阳区建国路88号SOHO现代城A座1201",
        "李四 139-1234-5678 广东省深圳市南山区科技园南区高新南一道9号",
    ]
    references = []
    for text in sample_inputs:
        res = infer_single(model, text, torch.device("cpu"), task_name="recipient_extraction", enable_think=False, max_new_bytes=256)
        references.append({"input": text, "output": res})

    tie_emb = bool(getattr(model.config, "tie_word_embeddings", False))
    archive = WeightArchive(model.state_dict(), quant_mode=args.dtype, tie_word_embeddings=tie_emb)
    scripted = torch.jit.script(archive)

    suffix = f"_{args.dtype}" if args.dtype in ("int8", "int4") else ""
    weights_path = out_dir / f"{model.config.tier}{suffix}_weights.pt"
    scripted.save(str(weights_path))

    cfg_payload = model.config.to_dict()
    cfg_payload["export_dtype"] = args.dtype
    cfg_payload["weights_file"] = weights_path.name
    if getattr(model.config, "tokenizer_mode", "") == "char_byte_fallback":
        vocab_src = ROOT / "configs" / "v4_char_vocab.json"
        vocab_dst = out_dir / f"{model.config.tier}{suffix}_vocab.json"
        vocab_dst.write_text(vocab_src.read_text(encoding="utf-8"), encoding="utf-8")
        cfg_payload["vocab_file"] = vocab_dst.name
    cfg_path = out_dir / f"{model.config.tier}{suffix}_config.json"
    cfg_path.write_text(json.dumps(cfg_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    ref_path = out_dir / f"{model.config.tier}{suffix}_references.json"
    ref_path.write_text(json.dumps(references, ensure_ascii=False, indent=2), encoding="utf-8")

    size_mb = weights_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Exported weights : {weights_path} ({size_mb:.1f} MB)")
    print(f"[OK] Exported config  : {cfg_path}")
    print(f"[OK] Reference cases  : {ref_path}")
    print(f"[OK] arch_hash        : {model.arch_hash}")


if __name__ == "__main__":
    main()
