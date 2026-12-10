"""调用百炼免费额度大模型，批量生成收件人识别训练/测试数据。

读取 data/bailian_free_models.csv 中的大语言模型，通过 DashScope OpenAI 兼容接口
生成"不规范收件人文本 + 规范简体金标 JSON"样本，输出 JSONL，可直接用于
BioChain-Net 的 train_online / eval_messy 流水线。

鉴权：环境变量 DASHSCOPE_API_KEY（或 --api-key）。请勿把密钥写入代码或提交仓库。

用法示例：
  set DASHSCOPE_API_KEY=sk-xxxx
  python -m src.data_gen.llm_data_generator --count 200 --split train --out data/llm_gen/train.jsonl
  python -m src.data_gen.llm_data_generator --model qwen3.8-max --count 200 --split test --out data/llm_gen/test.jsonl
  python -m src.data_gen.llm_data_generator --dry-run        # 仅打印将使用的模型与提示词，不联网
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
FIELDS = ("recipient_name", "phone", "province", "city", "district", "street", "detail_address")

SYSTEM_PROMPT = (
    "你是中文快递收件人信息结构化提取的测试语料生成器。"
    "请生成真实、多样、口语化的不规范收件人寄件文本，并给出对应的规范简体金标字段。"
    "覆盖全国所有省级行政区（含自治区、特别行政区、台湾省），地址要真实合理（省市区+详细街道门牌）。"
    "噪声类型须多样：繁体/繁简混排、emoji表情、特殊符号、中英混排、全角字符、省份或区县缺失、"
    "错别字、无标点粘连口语、寄件人干扰、否定改寄（不要寄给X改寄给Y）。"
    "地址含乡级行政街道（如望京街道/某某镇/乡）时 street 填该街道规范简体名、detail_address 填街道以下详细路名门牌；"
    "无乡级街道时 street 置空、detail_address 含完整详细地址。约半数样本含乡级街道（street 非空）。"
    "金标一律用规范简体；缺失字段金标置空字符串；电话号码为11位且以1开头。"
    "严格只输出 JSON 数组，不要任何解释或 Markdown 代码块。"
)

USER_TEMPLATE = (
    "请生成 {n} 条样本，JSON 数组，每个元素字段如下：\n"
    '{{"text":"不规范原始文本","category":"噪声类别(standard/traditional/trad_simp_mix/emoji/special_symbols/'
    'english_mix/fullwidth/incomplete_province/incomplete_district/typo/glued_colloquial/sender_interference/negation_override)",'
    '"recipient_name":"规范简体姓名","phone":"11位手机号","province":"省级(规范简体)",'
    '"city":"地级市(直辖市填市名)","district":"区县(缺失则空串)","street":"乡级行政街道(望京街道/镇/乡,无则空串)","detail_address":"街道以下详细路名门牌(规范简体)"}}\n'
    "要求：地区尽量分散不重复；姓名含常见名与生僻名/复姓；text 必须真的体现该 category 的噪声；"
    "金标字段必须能从 text 推断或还原（错别字类金标为正确字）。只输出 JSON 数组。"
)


def load_config(path: Path) -> Dict[str, str]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def load_llm_models(csv_path: Path) -> List[str]:
    models: List[str] = []
    with csv_path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("model_type") == "大语言模型":
                models.append(row["model_code"])
    return models


def pick_default_model(models: List[str]) -> str:
    # 优先通用对话/生成大模型，排除 GUI/翻译/OCR/视觉/角色/意图等专用模型
    skip = ("gui-", "-mt-", "ocr", "-vl-", "character", "intent", "decision", "xiaomi-analysis")
    general = [m for m in models if not any(s in m for s in skip)]
    prefer = ("max", "plus", "deepseek", "glm", "kimi", "minimax")
    for kw in prefer:
        for m in general:
            if kw in m.lower():
                return m
    return general[0] if general else (models[0] if models else "qwen-plus")


def call_model(base_url: str, api_key: str, model: str, n: int,
               temperature: float, timeout: int, focus: str = "") -> str:
    user = USER_TEMPLATE.format(n=n)
    if focus:
        user += "\n" + focus
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def parse_samples(content: str) -> List[Dict[str, Any]]:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    arr = json.loads(text)
    out: List[Dict[str, Any]] = []
    for item in arr:
        if not isinstance(item, dict) or "text" not in item:
            continue
        rec = {"text": str(item["text"]), "category": str(item.get("category", "standard"))}
        for f in FIELDS:
            rec[f] = str(item.get(f, "")).strip()
        out.append(rec)
    return out


def generate(args: argparse.Namespace) -> None:
    csv_path = Path(args.models)
    llm_models = load_llm_models(csv_path) if csv_path.exists() else []
    model = args.model or pick_default_model(llm_models)
    cfg = load_config(Path(args.config))
    base_url = args.base_url or cfg.get("base_url") or DEFAULT_BASE_URL

    if args.dry_run:
        print(json.dumps({
            "model": model, "available_llm_models": llm_models,
            "base_url": base_url, "config": args.config, "batch_size": args.batch_size,
            "count": args.count, "split": args.split, "out": args.out,
            "system_prompt": SYSTEM_PROMPT, "user_prompt": USER_TEMPLATE.format(n=args.batch_size),
        }, ensure_ascii=False, indent=2))
        return

    api_key = args.api_key or os.environ.get("DASHSCOPE_API_KEY", "") or cfg.get("api_key", "")
    if not api_key:
        print("错误：未提供 API Key。请在 data/api_config.json 配置、设置 DASHSCOPE_API_KEY 或使用 --api-key。", file=sys.stderr)
        sys.exit(2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    collected: List[Dict[str, Any]] = []
    seen_texts = set()
    batches = (args.count + args.batch_size - 1) // args.batch_size
    failures = 0

    with out_path.open("w", encoding="utf-8") as fh:
        for b in range(batches):
            need = min(args.batch_size, args.count - len(collected))
            if need <= 0:
                break
            for attempt in range(args.retries):
                try:
                    content = call_model(base_url, api_key, model, need, args.temperature, args.timeout, args.focus)
                    samples = parse_samples(content)
                    added = 0
                    for s in samples:
                        if s["text"] in seen_texts:
                            continue
                        seen_texts.add(s["text"])
                        s["id"] = f"llm_{args.split}_{len(collected):06d}"
                        s["source_model"] = model
                        s["split"] = args.split
                        fh.write(json.dumps(s, ensure_ascii=False) + "\n")
                        collected.append(s)
                        added += 1
                        if len(collected) >= args.count:
                            break
                    print(f"  batch {b+1}/{batches}: +{added} (total {len(collected)}/{args.count})", flush=True)
                    break
                except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, KeyError, TimeoutError) as e:
                    failures += 1
                    err = e.read().decode()[:200] if isinstance(e, urllib.error.HTTPError) else str(e)
                    print(f"  batch {b+1} attempt {attempt+1} failed: {err}", file=sys.stderr, flush=True)
                    time.sleep(args.retry_delay * (attempt + 1))
            if len(collected) >= args.count:
                break
            time.sleep(args.interval)

    print(json.dumps({
        "model": model, "requested": args.count, "generated": len(collected),
        "failed_batches": failures, "split": args.split, "out": str(out_path),
    }, ensure_ascii=False, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="调用百炼免费额度模型生成收件人识别训练/测试数据")
    p.add_argument("--models", type=str, default="data/bailian_free_models.csv")
    p.add_argument("--model", type=str, default=None, help="指定模型 code（默认取 CSV 首个大语言模型）")
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--split", type=str, default="train", choices=["train", "test"])
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--base-url", type=str, default=None, help="覆盖 API 端点（默认取 api_config.json 的 base_url）")
    p.add_argument("--config", type=str, default="data/api_config.json", help="API 配置 JSON（含 api_key/base_url）")
    p.add_argument("--api-key", type=str, default=None)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--retry-delay", type=float, default=2.0)
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--focus", type=str, default="", help="追加聚焦指令（如重点错别字/直辖市）")
    args = p.parse_args()
    if args.out is None:
        args.out = f"data/llm_gen/{args.split}.jsonl"
    generate(args)


if __name__ == "__main__":
    main()