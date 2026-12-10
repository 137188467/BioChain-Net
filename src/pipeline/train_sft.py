"""Stage 2 (M3): End-to-End Seq2JSON Supervised Training with Verified Arch Hash Lock."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
import yaml

from src.data.sft_dataset import Seq2JsonSFTDataset, check_blind_test_leakage, collate_sft_batch
from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model


@torch.no_grad()
def evaluate_sft_loss(
    model: BioChainV2Model,
    loader: DataLoader,
    dm: DeviceManager,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for x, y in loader:
        x = x.to(dm.info.device, non_blocking=True)
        y = y.to(dm.info.device, non_blocking=True)
        with dm.autocast():
            loss = model.compute_loss(x, y)
        total_loss += float(loss.float().cpu())
        n_batches += 1
    model.train()
    return round(total_loss / max(1, n_batches), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 Stage-2 End-to-End Seq2JSON Training")
    parser.add_argument("--config", default="configs/model_v2_small.yaml")
    parser.add_argument("--pretrain-ckpt", required=True, help="Verified M2 pretrained checkpoint")
    parser.add_argument("--train-jsonl", default="data/recipient_v2/train.jsonl")
    parser.add_argument("--val-jsonl", default="data/recipient_v2/val.jsonl")
    parser.add_argument("--blind-test-jsonl", default="data/recipient_v2/blind_test.jsonl")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--out-ckpt", default="checkpoints/sft_v2_small.pt")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)
    cfg = BioChainV2Config.from_dict(raw_cfg["model"])
    train_cfg = raw_cfg["training"]

    batch_size = args.batch_size or int(train_cfg["batch_size"])
    base_lr = args.lr or (float(train_cfg["learning_rate"]) * 0.8)

    # Hard anti-leakage gate prior to training
    train_texts: list[str] = []
    with Path(args.train_jsonl).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                train_texts.append(str(row.get("raw_text") or row.get("text") or ""))
    leaks = check_blind_test_leakage(train_texts, args.blind_test_jsonl)
    if leaks:
        raise RuntimeError(f"Blind-test leakage detected ({len(leaks)} overlaps)! First leak: {leaks[0]}")

    dm = DeviceManager()
    model = BioChainV2Model(cfg, gradient_checkpointing=not args.no_grad_ckpt).to(dm.info.device)
    payload = torch.load(args.pretrain_ckpt, map_location=dm.info.device, weights_only=False)
    model.load_verified_checkpoint(payload, strict=True)

    dataset = Seq2JsonSFTDataset(args.train_jsonl, max_byte_len=cfg.max_byte_len)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_sft_batch,
    )
    val_loader = None
    if args.val_jsonl and Path(args.val_jsonl).exists():
        val_ds = Seq2JsonSFTDataset(args.val_jsonl, max_byte_len=cfg.max_byte_len)
        if len(val_ds) > 0:
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_sft_batch)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(train_cfg["weight_decay"]),
        betas=(0.9, 0.95),
    )

    total_steps = max(1, len(loader) * args.epochs)
    warmup_steps = max(10, min(100, total_steps // 15))

    def _lr_for_step(s: int) -> float:
        if s <= warmup_steps:
            return base_lr * (s / float(warmup_steps))
        progress = (s - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    dm.reset_peak_memory()
    t0 = time.perf_counter()
    global_step = 0
    running_loss = torch.zeros((), device=dm.info.device)
    model.train()

    for epoch in range(1, args.epochs + 1):
        for x, y in loader:
            global_step += 1
            lr_now = _lr_for_step(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            x = x.to(dm.info.device, non_blocking=True)
            y = y.to(dm.info.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with dm.autocast():
                loss = model.compute_loss(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss = running_loss + loss.detach()

            if global_step % args.log_every == 0:
                avg = float(running_loss.float().cpu()) / float(args.log_every)
                running_loss.zero_()
                print(json.dumps({
                    "stage": "M3_sft",
                    "epoch": epoch,
                    "step": global_step,
                    "total_steps": total_steps,
                    "lr": round(lr_now, 6),
                    "loss": round(avg, 4),
                    "vram_mb": round(dm.peak_memory_mb(), 1),
                }))

        if val_loader is not None:
            vloss = evaluate_sft_loss(model, val_loader, dm)
            print(json.dumps({"stage": "M3_sft_val", "epoch": epoch, "val_loss": vloss}))

    elapsed = round(time.perf_counter() - t0, 1)
    out_path = Path(args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        model.checkpoint_payload({
            "stage": "M3_sft",
            "epochs": args.epochs,
            "steps": global_step,
            "elapsed_sec": elapsed,
        }),
        out_path,
    )
    print(f"Saved verified M3 SFT checkpoint to {out_path} (arch_hash={model.arch_hash[:12]}, elapsed={elapsed}s)")


if __name__ == "__main__":
    main()
