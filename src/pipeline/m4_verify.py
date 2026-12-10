"""M4 Official Verification Gate: Awake Fast Plasticity + Sleep KL Consolidation + Poisoned-Label Auto-Rollback."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import torch
import yaml

from src.continual.awake_learner import AwakeLearner
from src.continual.replay_buffer import EpisodicReplayBuffer, ReplayRecord
from src.continual.sleep_consolidator import RegressionMetrics, SleepConsolidator
from src.data.sft_dataset import CANONICAL_FIELDS, file_sha256
from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model
from src.pipeline.evaluate import evaluate_model_on_jsonl
from src.pipeline.infer import infer_single


NOVEL_HARD_CASES: list[ReplayRecord] = [
    ReplayRecord(
        raw_text="【极速达新口令】把包裹甩给雄安新区容东片区容安街道金湖未来城3栋601的褚云澜，新隐私号70099887766分机号5566",
        target_json={
            "recipient_name": "褚云澜",
            "phone": "70099887766-5566",
            "province": "河北省",
            "city": "保定市",
            "district": "容城县",
            "street": "容安街道",
            "detail_address": "雄安新区容东片区金湖未来城3栋601",
        },
        category="novel_xiongan_colloquial",
    ),
    ReplayRecord(
        raw_text="【极速达新口令】把包裹甩给前海合作区妈湾街道听海大道5059号前海鸿荣源中心A座1802的闻人清，新隐私号70066554433分机号2211",
        target_json={
            "recipient_name": "闻人清",
            "phone": "70066554433-2211",
            "province": "广东省",
            "city": "深圳市",
            "district": "南山区",
            "street": "妈湾街道",
            "detail_address": "前海合作区听海大道5059号前海鸿荣源中心A座1802",
        },
        category="novel_qianhai_colloquial",
    ),
    ReplayRecord(
        raw_text="【极速达新口令】把包裹甩给临港新片区南汇新城镇海港大道1550号海洋科技园5栋302的宗政墨，新隐私号70033221100分机号8899",
        target_json={
            "recipient_name": "宗政墨",
            "phone": "70033221100-8899",
            "province": "上海市",
            "city": "上海市",
            "district": "浦东新区",
            "street": "南汇新城镇",
            "detail_address": "临港新片区海港大道1550号海洋科技园5栋302",
        },
        category="novel_lingang_colloquial",
    ),
    ReplayRecord(
        raw_text="【极速达新口令】把包裹甩给天府新区兴隆街道菁蓉南街88号科学城创新中心2栋905的公冶明，新隐私号70011223344分机号7744",
        target_json={
            "recipient_name": "公冶明",
            "phone": "70011223344-7744",
            "province": "四川省",
            "city": "成都市",
            "district": "双流区",
            "street": "兴隆街道",
            "detail_address": "天府新区菁蓉南街88号科学城创新中心2栋905",
        },
        category="novel_tianfu_colloquial",
    ),
]


def _eval_records(model: BioChainV2Model, records: list[ReplayRecord], device: torch.device) -> dict[str, float]:
    field_hits = 0
    field_total = 0
    exact_hits = 0
    for rec in records:
        out = infer_single(model, rec.raw_text, device, task_name=rec.task_name)
        pred = out["fields"]
        all_ok = True
        for k in CANONICAL_FIELDS:
            field_total += 1
            if pred.get(k, "") == rec.target_json.get(k, ""):
                field_hits += 1
            else:
                all_ok = False
        if all_ok:
            exact_hits += 1
    return {
        "field_accuracy": round(field_hits / max(1, field_total), 4),
        "exact_match": round(exact_hits / max(1, len(records)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 M4 Continual Learning Verification")
    parser.add_argument("--config", default="configs/model_v2_small.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/sft_v2_small.pt")
    parser.add_argument("--anchors", default="data/recipient_v2/train.jsonl")
    parser.add_argument("--blind-test", default="data/recipient_v2/blind_test.jsonl")
    parser.add_argument("--regression-limit", type=int, default=80)
    parser.add_argument("--awake-steps", type=int, default=40)
    parser.add_argument("--sleep-steps", type=int, default=25)
    parser.add_argument("--out-ckpt", default="checkpoints/consolidated_v2_small.pt")
    parser.add_argument("--report-out", default="data/m4_continual_report.json")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)
    cfg = BioChainV2Config.from_dict(raw_cfg["model"])
    train_cfg = raw_cfg["training"]

    dm = DeviceManager()
    model = BioChainV2Model(cfg).to(dm.info.device)
    payload = torch.load(args.checkpoint, map_location=dm.info.device, weights_only=False)
    model.load_verified_checkpoint(payload, strict=True)
    model.eval()

    # 1. Baseline before Awake
    novel_before = _eval_records(model, NOVEL_HARD_CASES, dm.info.device)

    replay_path = Path("data/replay_buffer/m4_episodic.jsonl")
    if replay_path.exists():
        replay_path.unlink()
    buffer = EpisodicReplayBuffer(replay_path, args.anchors)

    # 2. Awake-phase fast adaptation (Plastic LoRA only; slow weights strictly frozen)
    t_awake = time.perf_counter()
    awake = AwakeLearner(model, buffer, dm, lr=1.5e-3)
    awake_stats = awake.adapt_online(NOVEL_HARD_CASES, steps=args.awake_steps, record_to_buffer=True)
    awake_elapsed = round(time.perf_counter() - t_awake, 2)
    novel_after_awake = _eval_records(model, NOVEL_HARD_CASES, dm.info.device)

    # 3. Sleep-phase offline consolidation with KL anchoring & regression gate
    def _eval_regression(candidate: BioChainV2Model) -> RegressionMetrics:
        res = evaluate_model_on_jsonl(candidate, args.blind_test, dm.info.device, limit=args.regression_limit, batch_size=32)
        return RegressionMetrics(
            field_accuracy=res["field_accuracy"],
            exact_match=res["exact_match"],
            mask_fidelity=res["mask_fidelity"],
        )

    consolidator = SleepConsolidator(
        model=model,
        buffer=buffer,
        device_manager=dm,
        kl_weight=float(train_cfg.get("kl_anchor_weight", 0.5)),
        max_allowed_drop=float(train_cfg.get("regression_max_drop", 0.005)),
        lr=8e-5,
    )
    sleep_report = consolidator.consolidate(_eval_regression, steps=args.sleep_steps, batch_total=16, new_ratio=0.35)
    novel_after_sleep = _eval_records(model, NOVEL_HARD_CASES, dm.info.device)

    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.checkpoint_payload({"stage": "M4_consolidated", "promoted": sleep_report.promoted}), out_ckpt)

    # 4. Poisoned-label rollback gate test (deliberately inject wrong labels & corrupting LR -> must rollback!)
    poison_path = Path("data/replay_buffer/m4_poison_test.jsonl")
    if poison_path.exists():
        poison_path.unlink()
    poison_buf = EpisodicReplayBuffer(poison_path, anchor_path=None)
    for idx in range(4):
        poison_buf.append(
            ReplayRecord(
                raw_text=NOVEL_HARD_CASES[idx].raw_text,
                target_json={k: "错误污染标签INVALID" for k in CANONICAL_FIELDS},
                category="poisoned_label",
            )
        )
    pre_poison_snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    poison_consolidator = SleepConsolidator(
        model=model,
        buffer=poison_buf,
        device_manager=dm,
        kl_weight=0.0,
        max_allowed_drop=0.005,
        lr=8e-4,
    )
    poison_report = poison_consolidator.consolidate(_eval_regression, steps=25, batch_total=16, new_ratio=1.0)
    weights_exact_restored = all(
        torch.equal(v, pre_poison_snap[k]) for k, v in model.state_dict().items()
    )

    report: dict[str, Any] = {
        "milestone": "M4",
        "arch_hash": model.arch_hash,
        "base_ckpt_sha256": file_sha256(args.checkpoint),
        "consolidated_ckpt_sha256": file_sha256(out_ckpt),
        "novel_before_awake": novel_before,
        "awake_adaptation": {
            "elapsed_sec": awake_elapsed,
            "within_5min_gate": awake_elapsed < 300.0,
            **awake_stats,
            "novel_after_awake": novel_after_awake,
        },
        "sleep_consolidation": {
            **asdict(sleep_report),
            "novel_after_sleep": novel_after_sleep,
        },
        "poisoned_rollback_test": {
            **asdict(poison_report),
            "weights_exact_restored": weights_exact_restored,
            "rollback_gate_passed": bool(poison_report.rolled_back and not poison_report.promoted and weights_exact_restored),
        },
    }
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
