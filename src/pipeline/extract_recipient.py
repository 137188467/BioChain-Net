"""中文收件人信息结构化 JSON 推理接口 (`python -m src.pipeline.extract_recipient`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.pipeline.runtime import BioChainRuntime


def extract_recipient_json(
    text: str,
    checkpoint_path: Optional[str | Path] = None,
    runtime: Optional[BioChainRuntime] = None,
) -> Dict[str, Any]:
    """将口语化中文快递文本解析为研发设计文档契约规定的标准结构化 JSON 字典."""
    rt = runtime or BioChainRuntime(default_task="recipient_extraction")
    if runtime is None:
        root = Path(__file__).resolve().parents[2]
        ckpt = Path(checkpoint_path) if checkpoint_path else root / "checkpoints" / "biochain_consolidated.pt"
        fallback_ckpt = root / "checkpoints" / "biochain_awake.pt"
        default_corpus = root / "data" / "train_corpus" / "recipient_train.jsonl"

        if ckpt.exists():
            rt.load_checkpoint(ckpt)
        elif fallback_ckpt.exists():
            rt.load_checkpoint(fallback_ckpt)
        elif default_corpus.exists():
            rt.train_online(rt.load_jsonl(default_corpus), epochs=2)

    result = rt.extract_recipient(text)
    return result.to_contract_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net 中文收件人结构化脉冲推理")
    parser.add_argument(
        "--text",
        type=str,
        default="我是张伟13800138000，麻烦帮我寄个顺丰给广东省深圳市南山区高新南一道科技园B座1904室的蹇彧，电话13987654321",
        help="待解析的原始快递文本",
    )
    parser.add_argument("--ckpt", type=str, default=None, help="可选模型检查点路径")
    args = parser.parse_args()

    parsed = extract_recipient_json(args.text, checkpoint_path=args.ckpt)
    print(json.dumps(parsed, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
