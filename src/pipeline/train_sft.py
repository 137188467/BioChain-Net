"""Stage 2 (M3): End-to-End Seq2JSON Supervised Training with Verified Arch Hash Lock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from src.data.sft_dataset import Seq2JsonSFTDataset, check_blind_test_leakage, collate_sft_batch
from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 Stage-2 End-to-End Seq2JSON Training")
    parser.add_argument("--config", default="configs/model_v2_small.yaml")
    parser.add_argument("--pretrain-ckpt", required=True, help="Verified M2 pretrained checkpoint")
    parser.add_argument("--train-jsonl", default="data/recipient_v2/train.jsonl")
    parser.add_argument("--blind-test-jsonl", default="data/recipient_v2/blind_test.jsonl")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--out-ckpt", default="checkpoints/sft_v2_small.pt")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)
    cfg = BioChainV2Config.from_dict(raw_cfg["model"])
    train_cfg = raw_cfg["training"]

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
    model = BioChainV2Model(cfg, gradient_checkpointing=True).to(dm.info.device)
    payload = torch.load(args.pretrain_ckpt, map_location=dm.info.device, weights_only=False)
    model.load_verified_checkpoint(payload, strict=True)

    dataset = Seq2JsonSFTDataset(args.train_jsonl, max_byte_len=cfg.max_byte_len)
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        collate_fn=collate_sft_batch,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]) * 0.5,
        weight_decay=float(train_cfg["weight_decay"]),
    )

    global_step = 0
    running_loss = torch.zeros((), device=dm.info.device)
    model.train()
    for epoch in range(1, args.epochs + 1):
        for x, y in loader:
            global_step += 1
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
                print(json.dumps({"stage": "M3_sft", "epoch": epoch, "step": global_step, "loss": round(avg, 4)}))

    out_path = Path(args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.checkpoint_payload({"stage": "M3_sft", "epochs": args.epochs}), out_path)
    print(f"Saved verified M3 SFT checkpoint to {out_path} (arch_hash={model.arch_hash[:12]})")


if __name__ == "__main__":
    main()
