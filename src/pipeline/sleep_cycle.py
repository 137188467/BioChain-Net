"""Stage 3 (M4): Sleep Consolidation & Frozen Regression Rollback Gate CLI."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch
import yaml

from src.continual.replay_buffer import EpisodicReplayBuffer
from src.continual.sleep_consolidator import RegressionMetrics, SleepConsolidator
from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model
from src.pipeline.evaluate import evaluate_model_on_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 M4 Sleep Consolidation Cycle")
    parser.add_argument("--config", default="configs/model_v2_small.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--replay-buffer", default="data/replay_buffer/episodic.jsonl")
    parser.add_argument("--anchors", default="data/recipient_v2/train.jsonl")
    parser.add_argument("--regression-jsonl", default="data/recipient_v2/blind_test.jsonl")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--out-ckpt", default="checkpoints/consolidated_v2_small.pt")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)
    cfg = BioChainV2Config.from_dict(raw_cfg["model"])
    train_cfg = raw_cfg["training"]

    dm = DeviceManager()
    model = BioChainV2Model(cfg).to(dm.info.device)
    payload = torch.load(args.checkpoint, map_location=dm.info.device, weights_only=False)
    model.load_verified_checkpoint(payload, strict=True)

    buffer = EpisodicReplayBuffer(args.replay_buffer, args.anchors)
    consolidator = SleepConsolidator(
        model=model,
        buffer=buffer,
        device_manager=dm,
        kl_weight=float(train_cfg.get("kl_anchor_weight", 0.5)),
        max_allowed_drop=float(train_cfg.get("regression_max_drop", 0.005)),
    )

    def _eval_fn(candidate: BioChainV2Model) -> RegressionMetrics:
        res = evaluate_model_on_jsonl(candidate, args.regression_jsonl, dm.info.device)
        return RegressionMetrics(
            field_accuracy=res["field_accuracy"],
            exact_match=res["exact_match"],
            mask_fidelity=res["mask_fidelity"],
        )

    report = consolidator.consolidate(_eval_fn, steps=args.steps)
    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    if report.promoted:
        out_path = Path(args.out_ckpt)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.checkpoint_payload({"stage": "M4_consolidated"}), out_path)


if __name__ == "__main__":
    main()
