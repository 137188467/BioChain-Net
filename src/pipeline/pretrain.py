"""Stage 1 (M2): From-Scratch General Chinese + Geographic + Denoising Pretraining CLI."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from src.data.pretrain_dataset import PackedPretrainByteDataset
from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 Stage-1 From-Scratch Chinese Pretraining")
    parser.add_argument("--config", default="configs/model_v2_small.yaml")
    parser.add_argument("--corpus", nargs="+", required=True, help="Paths to UTF-8 Chinese corpus text files")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--out-ckpt", default="checkpoints/pretrain_v2_small.pt")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)
    cfg = BioChainV2Config.from_dict(raw_cfg["model"])
    train_cfg = raw_cfg["training"]

    dm = DeviceManager()
    dataset = PackedPretrainByteDataset(args.corpus, seq_len=args.seq_len)
    if len(dataset) == 0:
        raise ValueError("Pretraining corpus produced zero packed byte chunks.")

    loader = DataLoader(dataset, batch_size=int(train_cfg["batch_size"]), shuffle=True, drop_last=True)
    model = BioChainV2Model(cfg, gradient_checkpointing=True).to(dm.info.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    model.train()
    data_iter = iter(loader)
    running_loss = torch.zeros((), device=dm.info.device)

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x, y = next(data_iter)
            x = x.to(dm.info.device, non_blocking=True)
            y = y.to(dm.info.device, non_blocking=True)
            with dm.autocast():
                loss = model.compute_loss(x, y) / float(grad_accum)
            loss.backward()
            running_loss = running_loss + loss.detach()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Sync metrics only every log_every steps (zero hot-path .item() sync!)
        if step % args.log_every == 0 or step == args.steps:
            avg_loss = float(running_loss.float().cpu()) / float(args.log_every if step % args.log_every == 0 else (step % args.log_every))
            bpb = avg_loss / math.log(2.0)
            running_loss.zero_()
            print(json.dumps({"stage": "M2_pretrain", "step": step, "loss": round(avg_loss, 4), "bpb": round(bpb, 4), "vram_mb": round(dm.peak_memory_mb(), 1)}))

    out_path = Path(args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.checkpoint_payload({"stage": "M2_pretrain", "steps": args.steps}), out_path)
    print(f"Saved verified M2 pretrain checkpoint to {out_path} (arch_hash={model.arch_hash[:12]})")


if __name__ == "__main__":
    main()
