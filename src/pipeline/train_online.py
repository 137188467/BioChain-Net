"""清醒期批量/在线训练入口 (`python -m src.pipeline.train_online`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pipeline.runtime import BioChainRuntime


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="BioChain-Net 清醒期在线赫布训练流水线")
    parser.add_argument(
        "--corpus",
        type=str,
        default=str(root / "data" / "train_corpus" / "recipient_train.jsonl"),
        help="训练语料 JSONL 路径",
    )
    parser.add_argument("--task", type=str, default="recipient_extraction", help="目标任务插件名称")
    parser.add_argument("--epochs", type=int, default=2, help="在线遍历轮数")
    parser.add_argument(
        "--save-ckpt",
        type=str,
        default=str(root / "checkpoints" / "biochain_awake.pt"),
        help="输出模型检查点路径",
    )
    args = parser.parse_args()

    runtime = BioChainRuntime(default_task=args.task)
    samples = runtime.load_jsonl(args.corpus)
    train_stats = runtime.train_online(samples, epochs=args.epochs, task=args.task)
    eval_stats = runtime.evaluate_samples(samples, task=args.task)
    runtime.save_checkpoint(args.save_ckpt)

    summary = {
        "hardware": runtime.dm.summary(),
        "train_stats": train_stats,
        "train_set_eval": eval_stats,
        "checkpoint": args.save_ckpt,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
