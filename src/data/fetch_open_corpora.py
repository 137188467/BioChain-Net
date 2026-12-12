"""Offline open-data fetcher for BioChain-Net V2.0 Stage-1 & Stage-2 data construction.

STRICT COMPLIANCE (CONSTRAINTS.md):
- Strictly offline corpus preparation tool under `src/data/`; NEVER imported by `src/model/` or `src/pipeline/infer.py`.
- Downloads ONLY open-license plain text and National Bureau of Statistics (NBS) 4th/5th-level division JSONs.
- NEVER downloads or loads any external pre-trained model weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import ssl
import urllib.request
from typing import Any

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BioChainNet-CorpusBuilder/2.0"

STREETS_URLS = [
    "https://unpkg.com/china-division@2.7.0/dist/streets.json",
    "https://cdn.jsdelivr.net/npm/china-division@2.7.0/dist/streets.json",
    "https://fastly.jsdelivr.net/gh/modood/Administrative-divisions-of-China@master/dist/streets.json",
    "https://raw.githubusercontent.com/modood/Administrative-divisions-of-China/master/dist/streets.json",
]

VILLAGES_URLS = [
    "https://unpkg.com/china-division@2.7.0/dist/villages.json",
    "https://cdn.jsdelivr.net/npm/china-division@2.7.0/dist/villages.json",
    "https://fastly.jsdelivr.net/gh/modood/Administrative-divisions-of-China@master/dist/villages.json",
    "https://raw.githubusercontent.com/modood/Administrative-divisions-of-China/master/dist/villages.json",
]

WIKI_ZH_URLS = [
    "https://hf-mirror.com/datasets/pleisto/wikipedia-cn-20230720-filtered/resolve/main/wikipedia-cn-20230720-filtered.json",
    "https://huggingface.co/datasets/pleisto/wikipedia-cn-20230720-filtered/resolve/main/wikipedia-cn-20230720-filtered.json",
]

DIALOGUE_ZH_URLS = [
    "https://hf-mirror.com/datasets/BelleGroup/train_0.5M_CN/resolve/main/Belle_open_source_0.5M.json",
    "https://huggingface.co/datasets/BelleGroup/train_0.5M_CN/resolve/main/Belle_open_source_0.5M.json",
    "https://hf-mirror.com/datasets/shibing624/alpaca-zh/resolve/main/alpaca_gpt4_data_zh.json",
    "https://huggingface.co/datasets/shibing624/alpaca-zh/resolve/main/alpaca_gpt4_data_zh.json",
]


def _ssl_ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    return ctx


def _download_bytes(urls: list[str], max_bytes: int | None = None, timeout: int = 45) -> tuple[bytes, str]:
    last_err: Exception | None = None
    for url in urls:
        try:
            headers = {"User-Agent": USER_AGENT}
            if max_bytes is not None:
                headers["Range"] = f"bytes=0-{max_bytes - 1}"
            req = urllib.request.Request(url, headers=headers)
            chunks: list[bytes] = []
            total = 0
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl_ctx()) as resp:
                while True:
                    need = 262144 if max_bytes is None else min(262144, max_bytes - total)
                    if need <= 0:
                        break
                    buf = resp.read(need)
                    if not buf:
                        break
                    chunks.append(buf)
                    total += len(buf)
                    if max_bytes is not None and total >= max_bytes:
                        break
            data = b"".join(chunks)
            if len(data) > 1024:
                return data, url
        except Exception as exc:
            last_err = exc
            print(f"[warn] failed {url}: {exc}", flush=True)
    raise RuntimeError(f"All mirror URLs failed; last error: {last_err}")


def fetch_streets(admin_dir: Path) -> dict[str, Any]:
    out_path = admin_dir / "streets.json"
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        streets = json.loads(out_path.read_text(encoding="utf-8"))
        src = "cached"
    else:
        raw, src = _download_bytes(STREETS_URLS, max_bytes=None, timeout=60)
        streets = json.loads(raw.decode("utf-8"))
        if not isinstance(streets, list) or len(streets) < 30000:
            raise ValueError(f"Unexpected streets.json count: {len(streets) if isinstance(streets, list) else type(streets)}")
        out_path.write_bytes(raw)
    hp_streets = [s["name"] for s in streets if s.get("areaCode") == "440112"]
    return {
        "path": str(out_path),
        "source": src,
        "count": len(streets),
        "huangpu_440112_count": len(hp_streets),
        "huangpu_has_lianhe": "联和街道" in hp_streets,
    }


def fetch_villages_sample(admin_dir: Path, sample_per_prov: int = 2000, seed: int = 2026) -> dict[str, Any]:
    out_path = admin_dir / "villages_sample.json"
    if out_path.exists() and out_path.stat().st_size > 500_000:
        sampled = json.loads(out_path.read_text(encoding="utf-8"))
        return {"path": str(out_path), "source": "cached", "count": len(sampled)}

    raw, src = _download_bytes(VILLAGES_URLS, max_bytes=None, timeout=120)
    villages = json.loads(raw.decode("utf-8"))
    by_prov: dict[str, list[dict[str, str]]] = {}
    for v in villages:
        pcode = str(v.get("provinceCode", ""))
        by_prov.setdefault(pcode, []).append(v)

    rng = random.Random(seed)
    sampled: list[dict[str, str]] = []
    for pcode in sorted(by_prov.keys()):
        pool = by_prov[pcode]
        k = min(sample_per_prov, len(pool))
        sampled.extend(rng.sample(pool, k))

    out_path.write_text(json.dumps(sampled, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return {
        "path": str(out_path),
        "source": src,
        "raw_total": len(villages),
        "count": len(sampled),
        "provinces_covered": len(by_prov),
    }


def _extract_json_objects_from_partial_array(raw_bytes: bytes) -> list[dict[str, Any]]:
    """Safely parse complete top-level JSON objects from a truncated UTF-8 JSON array or JSONL byte buffer."""
    text = raw_bytes.decode("utf-8", errors="ignore").lstrip()
    if not text:
        return []
    # Case 1: JSONL (each line is `{...}`)
    if text.startswith("{"):
        objs: list[dict[str, Any]] = []
        for line in text.splitlines():
            line = line.strip().rstrip(",")
            if line.startswith("{") and line.endswith("}"):
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        objs.append(obj)
                except Exception:
                    continue
        if objs:
            return objs

    # Case 2: JSON Array `[{"completion": ...}, {"completion": ...}, ...`
    decoder = json.JSONDecoder()
    idx = 0
    n = len(text)
    if text[0] == "[":
        idx = 1
    objs = []
    ws_re = re.compile(r"[\s,]+")
    while idx < n:
        m = ws_re.match(text, idx)
        if m:
            idx = m.end()
        if idx >= n or text[idx] == "]":
            break
        try:
            obj, next_idx = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = next_idx
        except json.JSONDecodeError:
            break
    return objs


def _clean_prose_paragraphs(text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in text.splitlines():
        s = raw_line.strip()
        if len(s) < 20:
            continue
        # Skip markdown headers, wiki category/reference stubs, tables
        if s.startswith(("#", "|", "*", "==", "{{", "[[", "参考资料", "外部链接", "参见")):
            continue
        # Ensure meaningful Chinese character density
        zh_chars = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
        if zh_chars < 15 or (zh_chars / max(1, len(s))) < 0.45:
            continue
        # Collapse excessive spaces
        s = re.sub(r"\s+", " ", s)
        if len(s) > 360:
            # Split long wiki paragraphs at Chinese full stops so chunks pack cleanly into seq_len=512
            parts = [p.strip() + "。" for p in s.split("。") if len(p.strip()) >= 18]
            lines.extend(parts)
        else:
            lines.append(s)
    return lines


def fetch_open_wiki_zh(out_dir: Path, max_download_mb: int = 95) -> dict[str, Any]:
    out_path = out_dir / "open_wiki_zh.txt"
    if out_path.exists() and out_path.stat().st_size > 35_000_000:
        content = out_path.read_bytes()
        return {"path": str(out_path), "source": "cached", "bytes": len(content)}

    raw, src = _download_bytes(WIKI_ZH_URLS, max_bytes=max_download_mb * 1024 * 1024, timeout=120)
    objs = _extract_json_objects_from_partial_array(raw)
    paragraphs: list[str] = []
    for obj in objs:
        body = str(obj.get("completion") or obj.get("text") or "")
        if body:
            paragraphs.extend(_clean_prose_paragraphs(body))

    if len(paragraphs) < 5000:
        raise RuntimeError(f"Too few wiki paragraphs extracted ({len(paragraphs)}) from {src}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(paragraphs) + "\n", encoding="utf-8")
    return {
        "path": str(out_path),
        "source": src,
        "articles_parsed": len(objs),
        "lines": len(paragraphs),
        "bytes": out_path.stat().st_size,
    }


def fetch_open_dialogue_zh(out_dir: Path, max_download_mb: int = 40) -> dict[str, Any]:
    out_path = out_dir / "open_dialogue_zh.txt"
    if out_path.exists() and out_path.stat().st_size > 12_000_000:
        content = out_path.read_bytes()
        return {"path": str(out_path), "source": "cached", "bytes": len(content)}

    raw, src = _download_bytes(DIALOGUE_ZH_URLS, max_bytes=max_download_mb * 1024 * 1024, timeout=120)
    objs = _extract_json_objects_from_partial_array(raw)
    lines: list[str] = []
    for obj in objs:
        inst = str(obj.get("instruction") or "").strip()
        inp = str(obj.get("input") or "").strip()
        out = str(obj.get("output") or "").strip()
        combined = " ".join(p for p in (inst, inp, out) if p)
        if not combined:
            continue
        # Filter out code blocks / math / non-Chinese prompts
        if "```" in combined or "def " in combined or "SELECT " in combined:
            continue
        for para in _clean_prose_paragraphs(combined):
            lines.append(para)

    if len(lines) < 3000:
        raise RuntimeError(f"Too few dialogue paragraphs extracted ({len(lines)}) from {src}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "path": str(out_path),
        "source": src,
        "records_parsed": len(objs),
        "lines": len(lines),
        "bytes": out_path.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch open NBS 4/5-level divisions and Chinese prose corpora")
    parser.add_argument("--admin-dir", default="data/admin")
    parser.add_argument("--pretrain-dir", default="data/pretrain_corpus_v2")
    parser.add_argument("--wiki-mb", type=int, default=95)
    parser.add_argument("--dialogue-mb", type=int, default=40)
    args = parser.parse_args()

    admin_dir = Path(args.admin_dir)
    pretrain_dir = Path(args.pretrain_dir)
    admin_dir.mkdir(parents=True, exist_ok=True)
    pretrain_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "streets": fetch_streets(admin_dir),
        "villages_sample": fetch_villages_sample(admin_dir),
        "open_wiki_zh": fetch_open_wiki_zh(pretrain_dir, max_download_mb=args.wiki_mb),
        "open_dialogue_zh": fetch_open_dialogue_zh(pretrain_dir, max_download_mb=args.dialogue_mb),
    }
    manifest_path = pretrain_dir / "open_sources_manifest.json"
    manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
