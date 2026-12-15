"""Export BioChain-Net V2.0 checkpoint to a LibTorch-loadable TorchScript weight archive.

Usage:
    python deploy/cpp/export_weights.py \
        --config configs/model_v2_base.yaml \
        --checkpoint checkpoints/sft_v2_base.pt \
        --out-dir deploy/cpp/exported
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


class WeightArchive(nn.Module):
    """Pure tensor container loadable via torch::jit::load() in C++ LibTorch."""

    def __init__(self, state_dict: dict[str, torch.Tensor]) -> None:
        super().__init__()
        # Register tensors as buffers with dots replaced by '__' so TorchScript preserves every key cleanly.
        for key, tensor in state_dict.items():
            # Skip plastic_a / plastic_b since prepare_for_inference() already folded them into slow.weight
            if key.endswith(".plastic_a") or key.endswith(".plastic_b"):
                continue
            safe_name = key.replace(".", "__")
            self.register_buffer(safe_name, tensor.detach().cpu().contiguous())


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BioChain-Net V2 weights for C++ LibTorch")
    parser.add_argument("--config", default="configs/model_v2_base.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/sft_v2_base.pt")
    parser.add_argument("--out-dir", default="deploy/cpp/exported")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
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

    archive = WeightArchive(model.state_dict())
    scripted = torch.jit.script(archive)
    weights_path = out_dir / f"{model.config.tier}_weights.pt"
    scripted.save(str(weights_path))

    cfg_payload = model.config.to_dict()
    cfg_payload["export_dtype"] = args.dtype
    cfg_payload["weights_file"] = weights_path.name
    cfg_path = out_dir / f"{model.config.tier}_config.json"
    cfg_path.write_text(json.dumps(cfg_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    ref_path = out_dir / f"{model.config.tier}_references.json"
    ref_path.write_text(json.dumps(references, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] Exported weights : {weights_path}")
    print(f"[OK] Exported config  : {cfg_path}")
    print(f"[OK] Reference cases  : {ref_path}")
    print(f"[OK] arch_hash        : {model.arch_hash}")


if __name__ == "__main__":
    main()
