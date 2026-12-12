"""Scratch: targeted true-missing-province x multi-template x noise-gradient augmentation.

Reuses build_v2_datasets helpers; emits a NEW jsonl (never overwrites existing splits).
Addresses: model only learned missing-province inference for the single '寄给' template
with clean phone; other templates / noisy phones fall back to municipality province=city.
"""
from __future__ import annotations
import argparse
import json
import random
import re
from pathlib import Path

from src.data.build_v2_datasets import (
    DIRECT_MUNICIPALITIES,
    _HALF_TO_FULL,
    _SIMP_TO_TRAD_EXT,
    _make_detail,
    _make_open_street,
    _make_phone,
    _sample_diverse_name,
    load_admin_triples,
)
from src.data.sft_dataset import check_blind_test_leakage

KEY_CITIES = ["深圳市", "广州市", "杭州市", "成都市", "武汉市", "南京市", "西安市", "苏州市", "福州市", "海口市"]
NOISE_LEVELS = ["clean", "fullwidth_digits", "plus86", "double_dash", "emoji_in_phone", "traditional", "combo"]


def noisy_phone(raw: str, canon: str, level: str, rng: random.Random) -> str:
    p = raw
    if level in ("fullwidth_digits", "combo"):
        p = p.translate(_HALF_TO_FULL)
    if level in ("plus86", "combo"):
        p = "＋８６　" + p
    if level in ("double_dash", "combo") and re.fullmatch(r"1\d{10}", canon):
        p = f"{canon[:3]}--{canon[3:7]}--{canon[7:]}"
        if level == "combo":
            p = p.translate(_HALF_TO_FULL)
    if level in ("emoji_in_phone", "combo"):
        digits = [i for i, c in enumerate(p) if c.isdigit() or c in "０１２３４５６７８９"]
        if len(digits) >= 4:
            pos = rng.choice(digits[1:-1])
            p = p[:pos] + rng.choice(["✨", "📱", "★"]) + p[pos:]
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--admin-dir", default="data/admin")
    ap.add_argument("--blind-test", default="data/recipient_v2/blind_test.jsonl")
    ap.add_argument("--out", default="data/recipient_v2/train_missing_prov_aug.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    triples = [t for t in load_admin_triples(Path(a.admin_dir)) if t[0] not in DIRECT_MUNICIPALITIES]
    key_triples = [t for t in triples if t[1] in KEY_CITIES]

    rows = []
    seen = set()
    noise_count = {k: 0 for k in NOISE_LEVELS}
    while len(rows) < a.n:
        prov, city, dist = rng.choice(key_triples) if rng.random() < 0.35 else rng.choice(triples)
        name = _sample_diverse_name(rng, None)
        street = _make_open_street(rng) if rng.random() < 0.40 else ""
        detail = _make_detail(rng)
        raw_phone, canon = _make_phone(rng, rng.choice(["standard", "mobile_corrupted", "v700_ext", "mobile_ext"]))
        level = rng.choice(NOISE_LEVELS)
        phone = noisy_phone(raw_phone, canon, level, rng)
        addr = f"{city}{dist}{street}{detail}"
        raw = rng.choice([
            f"收件人：{name}，手机：{phone}，{addr}",
            f"收件人: {name} 电话: {phone} 地址: {addr}",
            f"{name} {phone} {addr}",
            f"{name}，{phone}，{addr}",
            f"寄给{name}，{phone}，{addr}",
            f"隐私号配送：{name} {phone} {addr}",
            f"【收货人】{name}【电话】{phone}【地址】{addr}",
            f"{addr}，{name}，{phone}",
            f"收货人：{name}联系电话：{phone}详细地址：{addr}",
            f"{name}\n{phone}\n{addr}",
            f"☎️收件人：{name}，手机{phone}，{addr}",
        ])
        if level == "traditional":
            raw = raw.translate(_SIMP_TO_TRAD_EXT)
        if prov in raw or raw in seen:
            continue
        seen.add(raw)
        noise_count[level] += 1
        rows.append({
            "raw_text": raw,
            "target_json": {
                "recipient_name": name, "phone": canon, "province": prov, "city": city,
                "district": dist, "street": street, "detail_address": detail,
            },
            "task_name": "recipient_extraction",
            "category": "missing_prov_aug",
            "missing_province_policy": "infer_from_geo_knowledge",
        })

    leaks = check_blind_test_leakage([r["raw_text"] for r in rows], a.blind_test)
    if leaks:
        raise SystemExit(f"leakage detected: {len(leaks)} first={leaks[0]}")
    Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    sz = sum(1 for r in rows if r["target_json"]["city"] == "深圳市")
    print(f"wrote {len(rows)} -> {a.out}; leaks=0; 深圳市={sz}")
    print("noise levels:", noise_count)


if __name__ == "__main__":
    main()