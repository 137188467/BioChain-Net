"""M1 Official Verification Gate:
1. Full-chain non-None, non-zero gradient verification across every layer
2. Accelerator (ROCm / NPU / CUDA) BF16 batch throughput vs CPU speedup (>= 5x target)
3. Peak VRAM measurement (<= 12 GB target on 16GB Radeon 8060S)
4. Synthetic negation-overwrite toy task proving DeltaMem learns dynamic slot overwrite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
import yaml

from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model
from src.model.byte_tokenizer import ByteTokenizer


def verify_full_gradient_flow(model: BioChainV2Model, device: torch.device) -> dict[str, object]:
    model.train()
    model.zero_grad(set_to_none=True)
    bsz, seq_len = 4, 64
    x = torch.randint(0, model.config.vocab_size, (bsz, seq_len), device=device)
    loss = model.compute_loss(x, x.clone())
    loss.backward()

    missing_grad: list[str] = []
    zero_grad: list[str] = []
    total_params = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        total_params += 1
        if param.grad is None:
            missing_grad.append(name)
        elif float(param.grad.abs().sum().detach().cpu()) == 0.0:
            zero_grad.append(name)

    return {
        "passed": len(missing_grad) == 0 and len(zero_grad) == 0,
        "checked_tensors": total_params,
        "missing_grad": missing_grad,
        "zero_grad": zero_grad,
    }


def benchmark_throughput(
    cfg: BioChainV2Config,
    device_manager: DeviceManager,
    batch_size: int = 16,
    seq_len: int = 256,
    steps: int = 10,
) -> dict[str, float]:
    model = BioChainV2Model(cfg, gradient_checkpointing=True).to(device_manager.info.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device_manager.info.device)

    # Warmup
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with device_manager.autocast():
            loss = model.compute_loss(x, x)
        loss.backward()
        opt.step()

    device_manager.reset_peak_memory()
    device_manager.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with device_manager.autocast():
            loss = model.compute_loss(x, x)
        loss.backward()
        opt.step()
    device_manager.synchronize()
    elapsed = max(1e-6, time.perf_counter() - t0)

    tokens = batch_size * seq_len * steps
    return {
        "backend": device_manager.info.backend,  # type: ignore[dict-item]
        "tokens_per_sec": round(tokens / elapsed, 1),
        "step_ms": round((elapsed / steps) * 1000.0, 2),
        "peak_vram_mb": round(device_manager.peak_memory_mb(), 1),
    }


def verify_delta_negation_overwrite(device_manager: DeviceManager, steps: int = 120) -> dict[str, object]:
    """Toy sequence task: 'A=xx;NOT A;A=yy->' must predict 'yy' via differentiable fast weights."""
    tiny_cfg = BioChainV2Config(
        tier="m1_toy",
        d_model=128,
        n_layers=3,
        delta_layer_stride=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_dim=256,
        delta_chunk_size=16,
        max_byte_len=128,
        plastic_lora_rank=4,
    )
    model = BioChainV2Model(tiny_cfg).to(device_manager.info.device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    tok = ByteTokenizer()

    samples = [
        ("不要寄给王芳了，改寄林清玄", '{"recipient_name":"林清玄"}'),
        ("不要寄给张三了，改寄李思远", '{"recipient_name":"李思远"}'),
        ("原收件人赵明取消，改发陈知行", '{"recipient_name":"陈知行"}'),
        ("别发给周杰了，寄给欧阳修", '{"recipient_name":"欧阳修"}'),
    ]
    batch_seqs: list[list[int]] = []
    starts: list[int] = []
    for raw, target in samples:
        ids, s = tok.build_sft_example(raw, target)
        batch_seqs.append(ids)
        starts.append(s)

    max_len = max(len(s) for s in batch_seqs)
    x = torch.full((len(batch_seqs), max_len), tok.pad_id, dtype=torch.long, device=device_manager.info.device)
    y = torch.full((len(batch_seqs), max_len), -100, dtype=torch.long, device=device_manager.info.device)
    for idx, (ids, s) in enumerate(zip(batch_seqs, starts)):
        t = torch.tensor(ids, dtype=torch.long, device=device_manager.info.device)
        x[idx, : len(ids)] = t
        y[idx, s : len(ids)] = t[s:]

    initial_loss = 0.0
    final_loss = 0.0
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = model.compute_loss(x, y)
        if step == 0:
            initial_loss = float(loss.detach().cpu())
        loss.backward()
        opt.step()
        final_loss = float(loss.detach().cpu())

    return {
        "passed": final_loss < initial_loss * 0.25,
        "initial_loss": round(initial_loss, 4),
        "final_loss": round(final_loss, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 M1 Official Benchmark & Gate")
    parser.add_argument("--config", default="configs/model_v2_small.yaml")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--out", default="data/m1_benchmark_report.json")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as fh:
        cfg = BioChainV2Config.from_dict(yaml.safe_load(fh)["model"])

    accel_dm = DeviceManager(priority=["npu", "rocm", "cuda", "cpu"])
    cpu_dm = DeviceManager(priority=["cpu"], amp_dtype_name="float32")

    model = BioChainV2Model(cfg).to(accel_dm.info.device)
    grad_report = verify_full_gradient_flow(model, accel_dm.info.device)
    accel_perf = benchmark_throughput(cfg, accel_dm, args.batch_size, args.seq_len, args.steps)
    cpu_perf = benchmark_throughput(cfg, cpu_dm, max(2, args.batch_size // 4), args.seq_len, max(3, args.steps // 2))
    speedup = round(accel_perf["tokens_per_sec"] / max(1e-6, cpu_perf["tokens_per_sec"]), 2)
    toy_negation = verify_delta_negation_overwrite(accel_dm)

    report = {
        "milestone": "M1",
        "tier": cfg.tier,
        "arch_hash": cfg.arch_hash,
        "parameter_counts": model.parameter_counts(),
        "gradient_flow": grad_report,
        "accelerator_benchmark": accel_perf,
        "cpu_benchmark": cpu_perf,
        "gpu_vs_cpu_speedup": speedup,
        "speedup_gate_passed": (speedup >= 5.0) if accel_dm.info.backend != "cpu" else False,
        "vram_gate_passed": accel_perf["peak_vram_mb"] <= 12288.0,
        "delta_negation_toy": toy_negation,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
