"""睡眠期离线整理、捷径发现与三级安全修剪入口 (`python -m src.pipeline.sleep_cycle`)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from src.pipeline.runtime import BioChainRuntime


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="BioChain-Net 睡眠期离线知识提炼与安全修剪")
    parser.add_argument(
        "--ckpt",
        type=str,
        default=str(root / "checkpoints" / "biochain_awake.pt"),
        help="输入的清醒期检查点路径",
    )
    parser.add_argument(
        "--val-data",
        type=str,
        default=str(root / "data" / "train_corpus" / "recipient_train.jsonl"),
        help="常规验证集 JSONL 路径",
    )
    parser.add_argument(
        "--edge-cases",
        type=str,
        default=str(root / "data" / "eval_edge_cases" / "recipient_edge_cases.jsonl"),
        help="反例与边界错题集 JSONL 路径",
    )
    parser.add_argument("--task", type=str, default="recipient_extraction", help="目标任务插件名称")
    parser.add_argument(
        "--out-ckpt",
        type=str,
        default=str(root / "checkpoints" / "biochain_consolidated.pt"),
        help="睡眠提炼后导出的检查点路径",
    )
    args = parser.parse_args()

    runtime = BioChainRuntime(default_task=args.task)
    val_samples = runtime.load_jsonl(args.val_data)
    edge_samples = runtime.load_jsonl(args.edge_cases)

    if Path(args.ckpt).exists():
        runtime.load_checkpoint(args.ckpt)
    else:
        runtime.train_online(val_samples, epochs=2, task=args.task)

    before_eval = runtime.evaluate_samples(edge_samples, task=args.task)
    report = runtime.run_sleep_consolidation(val_samples, edge_samples, task=args.task)
    after_eval = runtime.evaluate_samples(edge_samples, task=args.task)
    runtime.save_checkpoint(args.out_ckpt)

    output = {
        "before_sleep_edge_eval": before_eval,
        "pruning_report": asdict(report),
        "after_sleep_edge_eval": after_eval,
        "saved_checkpoint": args.out_ckpt,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
