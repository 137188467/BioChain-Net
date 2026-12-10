"""Persistent JSON-lines pure-neural inference worker for BioChain-Net V2.0 dashboard."""

from __future__ import annotations

import argparse
import json
import sys

from src.pipeline.infer import infer_single, load_model_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 Persistent Pure-Neural Worker")
    parser.add_argument("--config", default="configs/model_v2_base.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/sft_v2_base.pt")
    args = parser.parse_args()

    model, dm = load_model_from_config(args.config, args.checkpoint)
    print(
        json.dumps(
            {
                "ready": True,
                "backend": dm.info.backend,
                "device": dm.info.name,
                "arch_hash": model.arch_hash,
                "checkpoint": args.checkpoint,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            text = str(req.get("text") or "")
            task = str(req.get("task") or "recipient_extraction")
            think = bool(req.get("think") or False)
            res = infer_single(model, text, dm.info.device, task_name=task, enable_think=think, max_new_bytes=256)
            print(json.dumps({"ok": True, "result": res}, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
