"""纯神经基线训练与评测：加载已保存训练集训练标注头+赫布权重，
在已保存测试集上如实评测，检查点与结果另存新文件（不覆盖旧资产）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.pipeline.runtime import BioChainRuntime

FIELDS = ("recipient_name", "phone", "province", "city", "district", "detail_address")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train_corpus/train_neural_8k.jsonl")
    ap.add_argument("--test", default="data/eval_10k/messy_recipient_10k.jsonl")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--ckpt", default="checkpoints/biochain_neural.pt")
    ap.add_argument("--out", default="data/eval_10k/results_neural.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rt = BioChainRuntime(default_task="recipient_extraction", force_backend=args.backend)
    train = rt.load_jsonl(args.train)
    t0 = time.perf_counter()
    stats = rt.train_online(train, epochs=args.epochs)
    train_s = time.perf_counter() - t0

    test = rt.load_jsonl(args.test)
    if args.limit:
        test = test[: args.limit]
    t1 = time.perf_counter()
    metrics = rt.evaluate_samples(test)
    eval_s = time.perf_counter() - t1

    rt.save_checkpoint(args.ckpt)
    summary = {
        "backend": rt.dm.summary()["backend"],
        "train_samples": len(train),
        "epochs": args.epochs,
        "train_seconds": round(train_s, 1),
        "head_train_steps": stats.get("head_train_steps"),
        "eval_seconds": round(eval_s, 1),
        "ms_per_sample": round(1000 * eval_s / max(1, len(test)), 2),
        **metrics,
    }
    Path(args.out).write_text(json.dumps({"summary": summary}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()