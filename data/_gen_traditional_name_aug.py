"""Common traditional-name fidelity augmentation with mixed phone/address contexts."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from src.data.build_v2_datasets import (
    _HK_MACAU_TW,
    _SIMP_TO_TRAD_EXT,
    _make_detail,
    _make_open_street,
    _make_phone,
    load_admin_triples,
)
from src.data.sft_dataset import canonicalize_target_dict, check_blind_test_leakage, file_sha256

_NAME_PAIRS = [
    ("黄志强", "黃志強"), ("黄志远", "黃志遠"), ("黄志明", "黃志明"),
    ("陈静", "陳靜"), ("刘洋", "劉洋"), ("张伟", "張偉"), ("赵敏", "趙敏"),
    ("孙悦", "孫悅"), ("马超", "馬超"), ("郭涛", "郭濤"), ("罗翔", "羅翔"),
    ("郑爽", "鄭爽"), ("梁朝伟", "梁朝偉"), ("谢霆锋", "謝霆鋒"), ("韩寒", "韓寒"),
    ("冯军", "馮軍"), ("邓紫棋", "鄧紫棋"), ("许嵩", "許嵩"), ("傅园慧", "傅園慧"),
    ("沈腾", "沈騰"), ("曾国藩", "曾國藩"), ("吕布", "呂布"), ("苏轼", "蘇軾"),
    ("卢本伟", "盧本偉"), ("蒋介石", "蔣介石"), ("贾玲", "賈玲"), ("薛凯", "薛凱"),
    ("叶问", "葉問"), ("阎维文", "閻維文"), ("余华", "余華"), ("潘玮柏", "潘瑋柏"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="data/recipient_v2_traditional_name")
    parser.add_argument("--blind-test", default="data/recipient_v2_preserve_fixed/blind_test.jsonl")
    parser.add_argument("--hard-cases", default="data/eval_edge_cases/user_hard_cases.jsonl")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    triples = load_admin_triples(Path("data/admin"))
    hard_texts = {
        json.loads(line)["text"]
        for line in Path(args.hard_cases).open(encoding="utf-8")
        if line.strip()
    }
    rows: list[dict] = []
    seen: set[str] = set()
    while len(rows) < args.n:
        _, traditional_name = rng.choice(_NAME_PAIRS)
        prov, city, dist = rng.choice(_HK_MACAU_TW if rng.random() < 0.25 else triples)
        street = _make_open_street(rng) if rng.random() < 0.30 else ""
        detail = _make_detail(rng)
        mode = rng.choice(["landline", "landline", "standard", "mobile_corrupted", "mobile_ext"])
        raw_phone, phone = _make_phone(rng, mode)
        if mode == "landline":
            parts = phone.split("-")
            if len(parts) == 3:
                raw_phone = f"{parts[0]} {parts[1]} 分机 {parts[2]}"
            else:
                raw_phone = f"{parts[0]} {parts[1]}"
        addr = f"{prov if prov == city else prov + city}{dist}{street}{detail}"
        raw = rng.choice([
            f"收件：{traditional_name} 固话 {raw_phone} {addr}",
            f"收件人：{traditional_name}，电话：{raw_phone}，地址：{addr}",
            f"{traditional_name} {raw_phone} {addr}",
            f"收货人：{traditional_name}\n联系电话：{raw_phone}\n详细地址：{addr}",
        ])
        target = {
            "recipient_name": traditional_name,
            "phone": phone,
            "province": prov,
            "city": city,
            "district": dist,
            "street": street,
            "detail_address": detail,
        }
        if rng.random() < 0.70:
            raw = raw.translate(_SIMP_TO_TRAD_EXT)
            target = {
                key: value.translate(_SIMP_TO_TRAD_EXT) if key not in ("recipient_name", "phone") else value
                for key, value in target.items()
            }
        if raw in seen or raw in hard_texts:
            continue
        seen.add(raw)
        rows.append({
            "raw_text": raw,
            "target_json": canonicalize_target_dict(target),
            "task_name": "recipient_extraction",
            "category": "traditional_name_fidelity_aug",
            "missing_province_policy": "infer_from_geo_knowledge",
        })
    leaks = check_blind_test_leakage([row["raw_text"] for row in rows], args.blind_test)
    if leaks:
        raise SystemExit(f"blind-test leakage: {leaks[:3]}")
    out = Path(args.out_dir)
    out.mkdir(exist_ok=False)
    path = out / "train_traditional_name_aug.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    manifest = {
        "seed": args.seed,
        "rows": len(rows),
        "name_pairs": len(_NAME_PAIRS),
        "hard_case_leaks": 0,
        "blind_test_leaks": 0,
        "sha256": file_sha256(path),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
