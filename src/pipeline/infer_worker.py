"""Persistent JSON-lines pure-neural inference worker for BioChain-Net V2.0 dashboard."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from src.pipeline.infer import infer_single, load_model_from_config


def main() -> None:
    # Bridge speaks UTF-8 JSON lines; Windows locale (GBK) would mojibake stdin/stdout.
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 Persistent Pure-Neural Worker")
    parser.add_argument("--config", default="configs/model_v2_base.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/sft_v2_base.pt")
    args = parser.parse_args()

    model, dm = load_model_from_config(args.config, args.checkpoint, optimize_for_inference=True)
    ckpt_mtime = os.path.getmtime(args.checkpoint)
    # Warm up ROCm/CUDA kernels once at startup so the first user request is fast
    if dm.info.backend in ("rocm", "cuda", "npu"):
        infer_single(model, "收件人：测试，13800138000，北京市朝阳区", dm.info.device, max_new_bytes=16)
    print(
        json.dumps(
            {
                "ready": True,
                "backend": dm.info.backend,
                "device": dm.info.name,
                "dtype": str(next(model.parameters()).dtype),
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
            max_bytes = int(req.get("max_new_bytes") or 256)
            # In-process hot reload when the checkpoint file changes (e.g. retrain),
            # so the dashboard never serves stale weights; no respawn/orphan/GPU race.
            cur_mtime = os.path.getmtime(args.checkpoint)
            if cur_mtime != ckpt_mtime:
                model, dm = load_model_from_config(args.config, args.checkpoint, optimize_for_inference=True)
                ckpt_mtime = cur_mtime
            t_req = time.perf_counter()
            res = infer_single(model, text, dm.info.device, task_name=task, enable_think=think, max_new_bytes=max_bytes)
            res["latency_ms"] = round((time.perf_counter() - t_req) * 1000.0, 1)
            print(json.dumps({"ok": True, "result": res}, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
