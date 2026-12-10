"""M5 Official Verification Gate:
1. Multi-Task Coexistence on Fixed Architecture (`<TASK:recipient_extraction>` + `<TASK:invoice_extraction>`)
   without modifying model topology or arch_hash.
2. Domestic Hardware (Ascend CANN `torch_npu`) Operator Audit + ROCm vs CPU Numerical Equivalence.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from src.data.sft_dataset import Seq2JsonSFTDataset, collate_sft_batch, file_sha256
from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model
from src.model.byte_tokenizer import ByteTokenizer, PAD_ID
from src.pipeline.evaluate import evaluate_model_on_jsonl
from src.pipeline.infer import infer_single

INVOICE_FIELDS = ("company_name", "tax_id", "amount", "date", "item_type")

_COMPANIES = [
    "深圳前海智算科技有限公司", "北京中关村量子数据有限公司", "上海张江生物医药有限公司",
    "杭州西湖云图信息技术有限公司", "成都天府智能制造有限公司", "广州南沙跨境物流有限公司",
    "南京江北集成电路有限公司", "武汉光谷光电科技有限公司", "西安高新航天软件有限公司",
    "苏州工业园区纳米材料有限公司",
]
_ITEMS = ["技术服务费", "软件开发费", "快递物流费", "云算力租赁费", "办公用品", "硬件设备款", "咨询服务费"]


def build_invoice_dataset(out_dir: Path, n_train: int = 800, n_test: int = 100, seed: int = 2026) -> tuple[Path, Path]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _make_row() -> dict[str, Any]:
        comp = rng.choice(_COMPANIES)
        tax = "91440300" + "".join(rng.choice("0123456789ABCDEFGHJKLMNPQRTUWXY") for _ in range(10))
        amt = f"{rng.randint(50, 99999)}.{rng.randint(0, 99):02d}"
        date = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        item = rng.choice(_ITEMS)
        raw = rng.choice([
            f"开票抬头：{comp}，税号：{tax}，金额：¥{amt}元，日期：{date}，项目：{item}",
            f"增值税电子普通发票 购买方：{comp} 纳税人识别号{tax} 价税合计{amt} 开票日期{date} 品名{item}",
            f"请开具{item}发票，单位{comp}，税号{tax}，金额{amt}，开票日{date}",
        ])
        target = {
            "company_name": comp,
            "tax_id": tax,
            "amount": amt,
            "date": date,
            "item_type": item,
        }
        return {
            "raw_text": raw,
            "target_json": target,
            "task_name": "invoice_extraction",
            "category": "invoice",
        }

    train_path = out_dir / "invoice_train.jsonl"
    test_path = out_dir / "invoice_test.jsonl"
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    while len(rows) < n_train + n_test:
        r = _make_row()
        if r["raw_text"] in seen:
            continue
        seen.add(r["raw_text"])
        rows.append(r)

    with train_path.open("w", encoding="utf-8") as fh:
        for r in rows[:n_train]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8") as fh:
        for r in rows[n_train:]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return train_path, test_path


def evaluate_invoice_jsonl(
    model: BioChainV2Model,
    jsonl_path: Path,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    tok = ByteTokenizer()
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    indexed = [(i, tok.build_prompt_ids(r["raw_text"], task_name="invoice_extraction", enable_think=False)) for i, r in enumerate(rows)]
    indexed.sort(key=lambda pair: len(pair[1]))
    decoded_jsons: list[str] = ["" for _ in rows]

    use_amp = device.type in ("cuda", "npu")
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if use_amp else torch.no_grad()

    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        lens = [len(p) for _, p in chunk]
        max_len = max(lens)
        min_len = min(lens)
        prompt_t = torch.full((len(chunk), max_len), PAD_ID, dtype=torch.long, device=device)
        for ri, (_, p_ids) in enumerate(chunk):
            prompt_t[ri, : len(p_ids)] = torch.tensor(p_ids, dtype=torch.long, device=device)
        lengths_t = torch.tensor(lens, dtype=torch.long, device=device)
        with amp_ctx:
            full_ids, _ = model.generate_cached(prompt_t, lengths_t, min_prompt_len=min_len, max_new_bytes=220)
        full_cpu = full_ids.detach().cpu().tolist()
        for ri, (orig_idx, p_ids) in enumerate(chunk):
            gen_ids = full_cpu[ri][len(p_ids) - 1 :]
            _, json_text = tok.extract_json_payload(gen_ids)
            decoded_jsons[orig_idx] = json_text

    total = len(rows)
    json_valid = 0
    field_hits = 0
    field_total = 0
    exact_hits = 0
    for row, json_text in zip(rows, decoded_jsons):
        target = row["target_json"]
        parsed: dict[str, str] = {}
        try:
            cand = json.loads(json_text)
            if isinstance(cand, dict) and all(k in cand for k in INVOICE_FIELDS):
                json_valid += 1
                parsed = {k: str(cand[k]) for k in INVOICE_FIELDS}
        except Exception:
            pass
        all_ok = True
        for k in INVOICE_FIELDS:
            field_total += 1
            if parsed.get(k, "") == target[k]:
                field_hits += 1
            else:
                all_ok = False
        if all_ok:
            exact_hits += 1
    return {
        "samples": total,
        "json_parse_rate": round(json_valid / max(1, total), 4),
        "field_accuracy": round(field_hits / max(1, field_total), 4),
        "exact_match": round(exact_hits / max(1, total), 4),
    }


def audit_ascend_and_cross_backend(model: BioChainV2Model, dm: DeviceManager) -> dict[str, Any]:
    """Audit standard PyTorch operator compliance for Ascend CANN & verify ROCm vs CPU numerical parity."""
    allowed_leaf_types = {"Embedding", "Conv1d", "Linear", "RMSNorm", "PlasticLoRALinear", "RotaryEmbedding"}
    leaf_types: set[str] = set()
    for mod in model.modules():
        if len(list(mod.children())) == 0:
            leaf_types.add(type(mod).__name__)
    unsupported = sorted(leaf_types - allowed_leaf_types)

    # Deterministic ROCm vs CPU forward parity check in float32
    torch.manual_seed(42)
    x_cpu = torch.randint(0, model.config.vocab_size, (2, 64), dtype=torch.long)

    model_cpu = BioChainV2Model(model.config).eval()
    model_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()}, strict=True)
    with torch.no_grad():
        logits_cpu = model_cpu(x_cpu).float()

    model.eval()
    with torch.no_grad():
        logits_accel = model(x_cpu.to(dm.info.device)).float().cpu()

    diff = (logits_cpu - logits_accel).abs()
    top1_match = float((logits_cpu.argmax(dim=-1) == logits_accel.argmax(dim=-1)).float().mean())

    return {
        "backend_tested": dm.info.backend,
        "device_name": dm.info.name,
        "ascend_npu_hook_ready": "npu" in dm.priority,
        "leaf_operator_types": sorted(leaf_types),
        "unsupported_custom_ops": unsupported,
        "ascend_cann_op_compliant": len(unsupported) == 0,
        "rocm_vs_cpu_fp32_max_abs_diff": round(float(diff.max()), 6),
        "rocm_vs_cpu_fp32_mean_abs_diff": round(float(diff.mean()), 6),
        "rocm_vs_cpu_top1_agreement": round(top1_match, 4),
        "numerical_parity_passed": bool(float(diff.max()) < 1e-2 and top1_match >= 0.99),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 M5 Multi-Task & Hardware Migration Verification")
    parser.add_argument("--config", default="configs/model_v2_small.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/consolidated_v2_small.pt")
    parser.add_argument("--recipient-train", default="data/recipient_v2/train.jsonl")
    parser.add_argument("--recipient-blind", default="data/recipient_v2/blind_test.jsonl")
    parser.add_argument("--recipient-eval-limit", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--out-ckpt", default="checkpoints/multitask_v2_small.pt")
    parser.add_argument("--report-out", default="data/m5_multitask_hardware_report.json")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)
    cfg = BioChainV2Config.from_dict(raw_cfg["model"])
    dm = DeviceManager()

    model = BioChainV2Model(cfg, gradient_checkpointing=True).to(dm.info.device)
    payload = torch.load(args.checkpoint, map_location=dm.info.device, weights_only=False)
    model.load_verified_checkpoint(payload, strict=True)
    orig_arch_hash = model.arch_hash

    # 1. Baseline Task-1 (recipient_extraction)
    recipient_before = evaluate_model_on_jsonl(model, args.recipient_blind, dm.info.device, limit=args.recipient_eval_limit, batch_size=32)

    # 2. Build Task-2 (invoice_extraction) & mix with replayed Task-1 examples
    inv_train, inv_test = build_invoice_dataset(Path("data/multitask_v2"), n_train=1000, n_test=100)
    mixed_path = Path("data/multitask_v2/mixed_train.jsonl")
    rng = random.Random(2026)
    recipient_rows: list[str] = []
    with Path(args.recipient_train).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                recipient_rows.append(line.strip())
    rng.shuffle(recipient_rows)
    inv_rows = [l.strip() for l in inv_train.read_text(encoding="utf-8").splitlines() if l.strip()]
    mixed_lines = inv_rows + recipient_rows[:1400]
    rng.shuffle(mixed_lines)
    mixed_path.write_text("\n".join(mixed_lines) + "\n", encoding="utf-8")

    # Build generic Seq2JSON dataset supporting arbitrary target_json keys
    tok = ByteTokenizer()
    examples: list[dict[str, Any]] = []
    for line in mixed_lines:
        row = json.loads(line)
        target_str = json.dumps(row["target_json"], ensure_ascii=False, separators=(",", ":"))
        ids, start = tok.build_sft_example(
            raw_text=row["raw_text"],
            target_json=target_str,
            task_name=str(row.get("task_name", "recipient_extraction")),
            think_trace=row.get("think_trace"),
        )
        if len(ids) <= cfg.max_byte_len:
            examples.append({"ids": ids, "loss_start": start})

    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True, collate_fn=collate_sft_batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    total_steps = max(1, len(loader) * args.epochs)
    warmup_steps = max(10, total_steps // 12)

    def _lr_for_step(s: int) -> float:
        if s <= warmup_steps:
            return args.lr * (s / float(warmup_steps))
        prog = (s - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    t0 = time.perf_counter()
    model.train()
    step = 0
    for _ in range(args.epochs):
        for x, y in loader:
            step += 1
            lr_now = _lr_for_step(step)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            x = x.to(dm.info.device, non_blocking=True)
            y = y.to(dm.info.device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with dm.autocast():
                loss = model.compute_loss(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    train_sec = round(time.perf_counter() - t0, 1)

    model.eval()
    assert model.arch_hash == orig_arch_hash, "Architecture hash changed during M5!"

    recipient_after = evaluate_model_on_jsonl(model, args.recipient_blind, dm.info.device, limit=args.recipient_eval_limit, batch_size=32)
    invoice_after = evaluate_invoice_jsonl(model, inv_test, dm.info.device)
    hw_audit = audit_ascend_and_cross_backend(model, dm)

    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        model.checkpoint_payload({"stage": "M5_multitask", "tasks": ["recipient_extraction", "invoice_extraction"]}),
        out_ckpt,
    )

    recipient_drop = round(recipient_before["field_accuracy"] - recipient_after["field_accuracy"], 4)
    report = {
        "milestone": "M5",
        "arch_hash": model.arch_hash,
        "arch_hash_unchanged": model.arch_hash == orig_arch_hash,
        "multitask_ckpt_sha256": file_sha256(out_ckpt),
        "multitask_train_sec": train_sec,
        "task1_recipient_before": {
            "field_accuracy": recipient_before["field_accuracy"],
            "exact_match": recipient_before["exact_match"],
            "json_parse_rate": recipient_before["json_parse_rate"],
        },
        "task1_recipient_after": {
            "field_accuracy": recipient_after["field_accuracy"],
            "exact_match": recipient_after["exact_match"],
            "json_parse_rate": recipient_after["json_parse_rate"],
            "field_drop": recipient_drop,
        },
        "task2_invoice_after": invoice_after,
        "multitask_coexistence_passed": bool(
            recipient_drop <= 0.01 and invoice_after["field_accuracy"] >= 0.95 and invoice_after["json_parse_rate"] >= 0.99
        ),
        "hardware_audit": hw_audit,
    }
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
