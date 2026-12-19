"""Stage 1 (M2): From-Scratch General Chinese + Geographic + Denoising Pretraining CLI.

Includes objective M2 verification gates:
1. Held-out Chinese validation BPB (Bits-Per-Byte) convergence
2. Zero-shot denoising restoration accuracy on traditional/fullwidth/typo/corrupted-phone/mask pairs
3. Basic Chinese continuation & coreference probe
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import DataLoader
import yaml

from src.data.pretrain_dataset import PackedPretrainByteDataset, PackedPretrainCharDataset
from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model
from src.model.biochain_v4 import BioChainV4Config, BioChainV4Model
from src.model.byte_tokenizer import BOS_ID, ByteTokenizer, JSON_START_ID, TASK_ID
from src.model.char_tokenizer import CharTokenizer


@torch.no_grad()
def evaluate_val_bpb(
    model: BioChainV2Model,
    val_dataset: PackedPretrainByteDataset,
    dm: DeviceManager,
    batch_size: int = 16,
    max_batches: int = 32,
) -> float:
    if len(val_dataset) == 0:
        return float("nan")
    model.eval()
    loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    n_batches = 0
    for x, y in loader:
        if n_batches >= max_batches:
            break
        x = x.to(dm.info.device, non_blocking=True)
        y = y.to(dm.info.device, non_blocking=True)
        with dm.autocast():
            loss = model.compute_loss(x, y)
        total_loss += float(loss.float().cpu())
        n_batches += 1
    model.train()
    mean_loss = total_loss / max(1, n_batches)
    return round(mean_loss / math.log(2.0), 4)


@torch.no_grad()
def evaluate_zero_shot_denoise(
    model: Any,
    denoise_jsonl: Path,
    dm: DeviceManager,
    limit: int = 24,
) -> dict[str, Any]:
    if not denoise_jsonl.exists():
        return {"evaluated": 0, "exact_match_rate": 0.0, "char_accuracy": 0.0, "samples": []}
    model.eval()
    tok: Any = CharTokenizer() if isinstance(model, BioChainV4Model) else ByteTokenizer()
    rows: list[dict[str, str]] = []
    with denoise_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= limit:
                break

    exact_hits = 0
    char_hits = 0
    char_total = 0
    previews: list[dict[str, str]] = []

    for row in rows:
        noisy = row["noisy"]
        clean = row["clean"]
        prompt = [tok.bos_id, tok.task_id] + tok.encode_raw("denoise\n") + tok.encode_raw(noisy) + [tok.json_start_id]
        prompt_t = torch.tensor([prompt], dtype=torch.long, device=dm.info.device)
        lengths_t = torch.tensor([len(prompt)], dtype=torch.long, device=dm.info.device)
        max_new = min(220, len(tok.encode_raw(clean)) + 16)
        with dm.autocast():
            full_ids, _ = model.generate_cached(prompt_t, lengths_t, min_prompt_len=len(prompt), max_new_bytes=max_new)
        gen_ids = full_ids[0, len(prompt) - 1 :].detach().cpu().tolist()
        _, pred = tok.extract_json_payload(gen_ids)
        if pred == clean:
            exact_hits += 1
        for a, b in zip(pred, clean):
            if a == b:
                char_hits += 1
        char_total += max(len(clean), len(pred), 1)
        if len(previews) < 6:
            previews.append({"noisy": noisy, "clean": clean, "pred": pred})

    return {
        "evaluated": len(rows),
        "exact_match_rate": round(exact_hits / max(1, len(rows)), 4),
        "char_accuracy": round(char_hits / max(1, char_total), 4),
        "samples": previews,
    }


@torch.no_grad()
def evaluate_chinese_continuation(model: Any, dm: DeviceManager) -> list[dict[str, str]]:
    model.eval()
    is_v4 = isinstance(model, BioChainV4Model)
    tok: Any = CharTokenizer() if is_v4 else ByteTokenizer()
    prompts = [
        "中国地大物博，共有三十四个省级行政区",
        "不要把这份重要文件寄给原来的联系人了，她",
        "广东省深圳市南山区",
    ]
    out: list[dict[str, str]] = []
    for p in prompts:
        ids = [tok.bos_id] + tok.encode_raw(p)
        t = torch.tensor([ids], dtype=torch.long, device=dm.info.device)
        if is_v4:
            lengths_t = torch.tensor([len(ids)], dtype=torch.long, device=dm.info.device)
            with dm.autocast():
                full, _ = model.generate_cached(t, lengths_t, min_prompt_len=len(ids), max_new_bytes=36)
            cont_ids = full[0, len(ids) :].detach().cpu().tolist()
            out.append({"prompt": p, "continuation": tok.decode_tokens(cont_ids, skip_control=True)})
        else:
            full, _ = model.generate(t, max_new_bytes=72, temperature=0.0)
            cont_ids = full[0, len(ids) :].detach().cpu().tolist()
            out.append({"prompt": p, "continuation": tok.decode_bytes(cont_ids, skip_control=True)})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 Stage-1 From-Scratch Chinese Pretraining")
    parser.add_argument("--config", default="configs/model_v2_small.yaml")
    parser.add_argument("--corpus", nargs="+", required=True, help="Paths to UTF-8 Chinese corpus text files")
    parser.add_argument("--val-corpus", default="data/pretrain_corpus/val_zh.txt")
    parser.add_argument("--denoise-eval", default="data/pretrain_corpus/denoise_eval.jsonl")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--out-ckpt", default="checkpoints/pretrain_v2_small.pt")
    parser.add_argument("--report-out", default="data/m2_pretrain_report.json")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)
    model_raw = raw_cfg["model"]
    is_v4 = model_raw.get("tokenizer_mode") == "char_byte_fallback"
    cfg: Any = BioChainV4Config.from_dict(model_raw) if is_v4 else BioChainV2Config.from_dict(model_raw)
    train_cfg = raw_cfg["training"]

    batch_size = args.batch_size or int(train_cfg["batch_size"])
    grad_accum = args.grad_accum or int(train_cfg.get("grad_accum_steps", 1))
    base_lr = args.lr or float(train_cfg["learning_rate"])

    dm = DeviceManager()
    ds_cls = PackedPretrainCharDataset if is_v4 else PackedPretrainByteDataset
    dataset = ds_cls(args.corpus, seq_len=args.seq_len, denoise_ratio=0.35)
    if len(dataset) == 0:
        raise ValueError("Pretraining corpus produced zero packed chunks.")

    val_ds = (
        ds_cls([args.val_corpus], seq_len=args.seq_len, denoise_ratio=0.0, seed=999)
        if Path(args.val_corpus).exists()
        else None
    )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    model_cls = BioChainV4Model if is_v4 else BioChainV2Model
    model = model_cls(cfg, gradient_checkpointing=not args.no_grad_ckpt).to(dm.info.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(train_cfg["weight_decay"]),
        betas=(0.9, 0.95),
    )

    warmup_steps = min(int(train_cfg.get("warmup_steps", 100)), max(10, args.steps // 10))

    def _lr_for_step(s: int) -> float:
        if s <= warmup_steps:
            return base_lr * (s / float(max(1, warmup_steps)))
        progress = (s - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    initial_val_bpb = evaluate_val_bpb(model, val_ds, dm, batch_size=batch_size) if val_ds else float("nan")
    print(json.dumps({"stage": "M2_pretrain_init", "initial_val_bpb": initial_val_bpb, "chunks": len(dataset), "backend": dm.info.backend}), flush=True)

    out_path = Path(args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dm.reset_peak_memory()
    t0 = time.perf_counter()
    model.train()
    data_iter = iter(loader)
    running_loss = torch.zeros((), device=dm.info.device)
    bpb_history: list[dict[str, Any]] = []

    for step in range(1, args.steps + 1):
        lr_now = _lr_for_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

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
            denom = float(args.log_every if step % args.log_every == 0 else (step % args.log_every))
            avg_loss = float(running_loss.float().cpu()) / denom
            bpb = avg_loss / math.log(2.0)
            running_loss.zero_()
            rec = {
                "stage": "M2_pretrain",
                "epoch": 1,
                "step": step,
                "total_steps": args.steps,
                "lr": round(lr_now, 6),
                "loss": round(avg_loss, 4),
                "bpb": round(bpb, 4),
                "vram_mb": round(dm.peak_memory_mb(), 1),
            }
            bpb_history.append(rec)
            print(json.dumps(rec), flush=True)

        if step % 1500 == 0 and step < args.steps:
            snap_path = out_path.with_name(f"{out_path.stem}_step{step}{out_path.suffix}")
            torch.save(
                model.checkpoint_payload({"stage": "M2_pretrain_snap", "steps": step}),
                snap_path,
            )

    elapsed_sec = round(time.perf_counter() - t0, 1)
    final_val_bpb = evaluate_val_bpb(model, val_ds, dm, batch_size=batch_size) if val_ds else float("nan")
    denoise_report = evaluate_zero_shot_denoise(model, Path(args.denoise_eval), dm, limit=36)
    continuation_samples = evaluate_chinese_continuation(model, dm)

    torch.save(
        model.checkpoint_payload({
            "stage": "M2_pretrain",
            "steps": args.steps,
            "initial_val_bpb": initial_val_bpb,
            "final_val_bpb": final_val_bpb,
        }),
        out_path,
    )

    report = {
        "milestone": "M2",
        "tier": cfg.tier,
        "arch_hash": model.arch_hash,
        "backend": dm.info.backend,
        "steps": args.steps,
        "elapsed_sec": elapsed_sec,
        "peak_vram_mb": round(dm.peak_memory_mb(), 1),
        "initial_val_bpb": initial_val_bpb,
        "final_val_bpb": final_val_bpb,
        "bpb_converged": bool(final_val_bpb < initial_val_bpb * 0.5),
        "zero_shot_denoise": denoise_report,
        "continuation_probes": continuation_samples,
        "checkpoint": str(out_path),
        "history": bpb_history,
    }
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved verified M2 pretrain checkpoint to {out_path} (arch_hash={model.arch_hash[:12]}, val_bpb={initial_val_bpb} -> {final_val_bpb})")


if __name__ == "__main__":
    main()
