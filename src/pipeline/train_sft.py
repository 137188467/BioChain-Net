"""Stage 2 (M3): End-to-End Seq2JSON Supervised Training with Verified Arch Hash Lock."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.utils.data import DataLoader, Sampler
import yaml

from src.data.sft_dataset import Seq2JsonSFTDataset, check_blind_test_leakage, make_collate_sft_batch
from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model
from src.model.biochain_v4 import BioChainV4Config, BioChainV4Model
from src.model.byte_tokenizer import ByteTokenizer
from src.model.char_tokenizer import CharTokenizer


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Pool-shuffled length-bucketed batch sampler to eliminate ragged padding waste on GPU."""

    def __init__(self, lengths: list[int], batch_size: int, pool_factor: int = 48, seed: int = 42) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.pool_size = max(batch_size * 4, batch_size * pool_factor)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1009)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.pool_size):
            pool = indices[start : start + self.pool_size]
            pool.sort(key=lambda idx: self.lengths[idx])
            for b_start in range(0, len(pool), self.batch_size):
                batches.append(pool[b_start : b_start + self.batch_size])
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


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
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--out-ckpt", default="checkpoints/sft_v2_small.pt")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)
    model_raw = raw_cfg["model"]
    is_v4 = model_raw.get("tokenizer_mode") == "char_byte_fallback"
    cfg = BioChainV4Config.from_dict(model_raw) if is_v4 else BioChainV2Config.from_dict(model_raw)
    train_cfg = raw_cfg["training"]

    batch_size = args.batch_size or int(train_cfg["batch_size"])
    grad_accum = max(1, int(args.grad_accum))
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
    model_cls = BioChainV4Model if is_v4 else BioChainV2Model
    model = model_cls(cfg, gradient_checkpointing=not args.no_grad_ckpt).to(dm.info.device)
    payload = torch.load(args.pretrain_ckpt, map_location=dm.info.device, weights_only=False)
    model.load_verified_checkpoint(payload, strict=True)

    tokenizer = CharTokenizer() if is_v4 else ByteTokenizer()
    max_len = cfg.max_seq_len if is_v4 else cfg.max_byte_len
    collate_fn = make_collate_sft_batch(tokenizer.pad_id)

    dataset = Seq2JsonSFTDataset(args.train_jsonl, max_byte_len=max_len, tokenizer=tokenizer)
    seq_lengths = [len(ids) for ids, _ in dataset.examples]
    batch_sampler = LengthBucketBatchSampler(seq_lengths, batch_size=batch_size)
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
    )
    val_loader = None
    if args.val_jsonl and Path(args.val_jsonl).exists():
        val_ds = Seq2JsonSFTDataset(args.val_jsonl, max_byte_len=max_len, tokenizer=tokenizer)
        if len(val_ds) > 0:
            val_lengths = [len(ids) for ids, _ in val_ds.examples]
            val_sampler = LengthBucketBatchSampler(val_lengths, batch_size=batch_size, pool_factor=128)
            val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(train_cfg["weight_decay"]),
        betas=(0.9, 0.95),
    )

    steps_per_epoch = max(1, (len(loader) + grad_accum - 1) // grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(10, min(250, total_steps // 15))

    def _lr_for_step(s: int) -> float:
        if s <= warmup_steps:
            return base_lr * (s / float(warmup_steps))
        progress = (s - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    out_path = Path(args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dm.reset_peak_memory()
    t0 = time.perf_counter()
    global_step = 0
    micro_step = 0
    running_loss = torch.zeros((), device=dm.info.device)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        batch_sampler.set_epoch(epoch)
        for batch_idx, (x, y) in enumerate(loader, start=1):
            micro_step += 1
            x = x.to(dm.info.device, non_blocking=True)
            y = y.to(dm.info.device, non_blocking=True)
            with dm.autocast():
                loss = model.compute_loss(x, y) / float(grad_accum)
            loss.backward()
            running_loss = running_loss + loss.detach()

            is_step_end = (micro_step % grad_accum == 0) or (batch_idx == len(loader))
            if not is_step_end:
                continue

            global_step += 1
            lr_now = _lr_for_step(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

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
                }), flush=True)

        vloss = None
        if val_loader is not None:
            vloss = evaluate_sft_loss(model, val_loader, dm)
            print(json.dumps({"stage": "M3_sft_val", "epoch": epoch, "val_loss": vloss}), flush=True)

        # Persist epoch snapshot so multi-hour runs never lose intermediate progress
        epoch_ckpt = out_path.with_name(f"{out_path.stem}_ep{epoch}{out_path.suffix}")
        torch.save(
            model.checkpoint_payload({
                "stage": "M3_sft_epoch",
                "epoch": epoch,
                "epochs": args.epochs,
                "steps": global_step,
                "val_loss": vloss,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }),
            epoch_ckpt,
        )

    elapsed = round(time.perf_counter() - t0, 1)
    torch.save(
        model.checkpoint_payload({
            "stage": "M3_sft",
            "epochs": args.epochs,
            "steps": global_step,
            "elapsed_sec": elapsed,
        }),
        out_path,
    )
    print(f"Saved verified M3 SFT checkpoint to {out_path} (arch_hash={model.arch_hash[:12]}, elapsed={elapsed}s)", flush=True)


if __name__ == "__main__":
    main()
