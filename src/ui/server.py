"""识别结果可视化本地服务（标准库 http.server，无第三方 Web 框架依赖）。

启动：python -m src.ui.server [--port 8766] [--results data/eval_10k/results.json]
提供：仪表盘页面、评测结果 JSON、实时推理 API（POST /api/infer）。
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from src.pipeline.runtime import BioChainRuntime

ROOT = Path(__file__).resolve().parents[2]
UI_DIR = Path(__file__).resolve().parent

# 仪表盘固定端口（用户要求固定，不再变动）
DASHBOARD_PORT = 8766

_runtime: BioChainRuntime | None = None
_results_path: Path = ROOT / "data" / "eval_10k" / "results.json"


def get_runtime() -> BioChainRuntime:
    global _runtime
    if _runtime is None:
        rt = BioChainRuntime(default_task="recipient_extraction", force_backend="cpu")
        aug_c = ROOT / "checkpoints" / "biochain_aug_c.pt"
        aug = ROOT / "checkpoints" / "biochain_aug.pt"
        street_w6 = ROOT / "checkpoints" / "biochain_street_w6.pt"
        mlp_v3 = ROOT / "checkpoints" / "biochain_mlp_v3.pt"
        mlp_small = ROOT / "checkpoints" / "biochain_mlp_small.pt"
        neural_v2 = ROOT / "checkpoints" / "biochain_neural_v2.pt"
        neural = ROOT / "checkpoints" / "biochain_neural.pt"
        consolidated = ROOT / "checkpoints" / "biochain_consolidated.pt"
        awake = ROOT / "checkpoints" / "biochain_awake.pt"
        if aug_c.exists():
            rt.load_checkpoint(aug_c)
        elif aug.exists():
            rt.load_checkpoint(aug)
        elif street_w6.exists():
            rt.load_checkpoint(street_w6)
        elif mlp_v3.exists():
            rt.load_checkpoint(mlp_v3)
        elif mlp_small.exists():
            rt.load_checkpoint(mlp_small)
        elif neural_v2.exists():
            rt.load_checkpoint(neural_v2)
        elif neural.exists():
            rt.load_checkpoint(neural)
        elif consolidated.exists():
            rt.load_checkpoint(consolidated)
        elif awake.exists():
            rt.load_checkpoint(awake)
        else:
            corpus = ROOT / "data" / "train_corpus" / "recipient_train.jsonl"
            if corpus.exists():
                rt.train_online(rt.load_jsonl(corpus), epochs=2)
        _runtime = rt
    return _runtime


def network_snapshot(rt: BioChainRuntime) -> dict:
    """汇总神经网络与训练状态，供仪表盘展示."""
    dm_sum = rt.dm.summary()
    recip = rt.net.tasks.get("recipient_extraction")
    head_info = None
    if recip is not None and hasattr(recip, "head"):
        h = recip.head
        sd = h.state_dict()
        head_info = {
            "train_steps": h._opt_steps,
            "num_slots": h.num_slots,
            "feat_dim": h.feat_dim,
            "arch": sd.get("arch", "linear"),
            "num_params": int(sum(v.numel() for v in sd.values() if hasattr(v, "numel"))),
        }
    lex = rt.extractor.lexicon
    return {
        "backend": dm_sum,
        "vocab": rt.vocab.stats(),
        "synapses": {
            "active": rt.slow_memory.active_synapse_count(),
            "memory_mb": rt.slow_memory.tensor_memory_mb(),
            "top_k": rt.slow_memory.k,
            "block_size": dm_sum.get("block_size"),
        },
        "tagging_head": head_info,
        "lexicon": {
            "char_weights": len(lex.char_w),
            "phrase_weights": len(lex.phrase_w),
            "threshold": lex.threshold,
        },
        "training": getattr(rt, "last_train_stats", None),
        "architecture": {
            "layers": ["特征层（可学习词表先验）", "字符/微柱层（快慢双权重）", "概念/语法链层（槽位门控）"],
            "decoder": "可学习字符级槽位标注头（softmax 神经读出）",
        },
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            html = (UI_DIR / "dashboard.html").read_bytes()
            self._send(200, html, "text/html; charset=utf-8")
        elif path == "/results.json":
            if _results_path.exists():
                self._send(200, _results_path.read_bytes(), "application/json; charset=utf-8")
            else:
                self._send(404, json.dumps({"error": "results not found"}).encode(), "application/json")
        elif path == "/api/health":
            rt = get_runtime()
            self._send(200, json.dumps({"backend": rt.dm.summary()}, ensure_ascii=False).encode(), "application/json")
        elif path == "/api/network":
            rt = get_runtime()
            self._send(200, json.dumps(network_snapshot(rt), ensure_ascii=False).encode(), "application/json")
        elif path == "/api/training_progress":
            pf = ROOT / "data" / "training_progress.json"
            if pf.exists():
                self._send(200, pf.read_bytes(), "application/json; charset=utf-8")
            else:
                self._send(200, json.dumps({"running": False, "phase": "idle"}).encode(), "application/json")
        elif path == "/api/last_training":
            pf = ROOT / "data" / "last_training.json"
            if pf.exists():
                self._send(200, pf.read_bytes(), "application/json; charset=utf-8")
            else:
                self._send(404, json.dumps({"error": "no last training"}).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/infer":
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                text = str(payload.get("text", ""))
                rt = get_runtime()
                res = rt.extract_recipient(text)
                result = res.to_contract_dict()
                result["neural"] = {
                    "slot_confidences": res.slot_confidences,
                    "total_pulse_steps": res.total_pulse_steps,
                    "used_fallback_slow_path": res.used_fallback_slow_path,
                }
                self._send(200, json.dumps(result, ensure_ascii=False).encode(), "application/json; charset=utf-8")
            except Exception as e:
                self._send(500, json.dumps({"error": str(e)}, ensure_ascii=False).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")


def main() -> None:
    global _results_path
    parser = argparse.ArgumentParser(description="BioChain-Net 识别可视化服务")
    parser.add_argument("--port", type=int, default=DASHBOARD_PORT)
    parser.add_argument("--results", type=str, default=str(_results_path))
    args = parser.parse_args()
    _results_path = Path(args.results)
    get_runtime()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"BioChain-Net 识别仪表盘: http://127.0.0.1:{args.port}  (results={_results_path})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()