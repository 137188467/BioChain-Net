"""Rare-name byte-fidelity augmentation using train-side characters only."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from src.data.build_v2_datasets import (
    _BLIND_RARE_NAMES,
    _TRAIN_RARE_NAMES,
    _make_detail,
    _make_open_street,
    _make_phone,
    load_admin_triples,
)
from src.data.sft_dataset import canonicalize_target_dict, check_blind_test_leakage, file_sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/recipient_v2_name_fidelity/train_name_fidelity_aug.jsonl")
    parser.add_argument("--blind-test", default="data/recipient_v2_preserve_fixed/blind_test.jsonl")
    parser.add_argument("--hard-cases", default="data/eval_edge_cases/user_hard_cases.jsonl")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    blind_chars = {char for name in _BLIND_RARE_NAMES for char in name}
    train_chars = {char for name in _TRAIN_RARE_NAMES for char in name if char.isalpha()} - blind_chars
    safe_chars = sorted(train_chars)
    if not safe_chars:
        raise SystemExit("no train-side rare characters available")
    triples = [
        triple
        for triple in load_admin_triples(Path("data/admin"))
        if not triple[0].endswith("特别行政区") and triple[0] != "台湾省"
    ]
    hard_texts = {
        json.loads(line)["text"]
        for line in Path(args.hard_cases).open(encoding="utf-8")
        if line.strip()
    }
    blind_names = set(_BLIND_RARE_NAMES)
    rows: list[dict] = []
    seen: set[str] = set()
    while len(rows) < args.n:
        if rng.random() < 0.50:
            name = rng.choice(_TRAIN_RARE_NAMES)
        else:
            name = rng.choice("赵钱孙李周吴郑王陈张刘黄林徐郭马罗梁宋唐许韩冯") + "".join(
                rng.choice(safe_chars) for _ in range(rng.choice([1, 1, 2]))
            )
        if name in blind_names or any(char in blind_chars for char in name):
            continue
        prov, city, dist = rng.choice(triples)
        raw_phone, phone = _make_phone(rng, rng.choice(["standard", "standard", "mobile_corrupted"]))
        detail = _make_detail(rng)
        category = rng.choice(["incomplete_district", "standard", "free_format"])
        if category == "incomplete_district":
            target_dist = ""
            street = ""
            raw = f"帮我发{prov}{city}{detail}，收件人{name}，电话{raw_phone}"
        else:
            target_dist = dist
            street = _make_open_street(rng) if rng.random() < 0.40 else ""
            addr = f"{prov}{city}{dist}{street}{detail}"
            raw = rng.choice([
                f"收件人：{name}，电话：{raw_phone}，地址：{addr}",
                f"{name} {raw_phone} {addr}",
                f"【收货人】{name}【联系电话】{raw_phone}【详细地址】{addr}",
            ])
        if raw in seen or raw in hard_texts:
            continue
        seen.add(raw)
        rows.append({
            "raw_text": raw,
            "target_json": canonicalize_target_dict({
                "recipient_name": name,
                "phone": phone,
                "province": prov,
                "city": city,
                "district": target_dist,
                "street": street,
                "detail_address": detail,
            }),
            "task_name": "recipient_extraction",
            "category": "rare_name_fidelity_aug",
            "missing_province_policy": "infer_from_geo_knowledge",
        })
    leaks = check_blind_test_leakage([row["raw_text"] for row in rows], args.blind_test)
    if leaks:
        raise SystemExit(f"blind-test leakage: {leaks[:3]}")
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    manifest = {
        "seed": args.seed,
        "rows": len(rows),
        "train_side_characters": len(safe_chars),
        "blind_names_and_characters_excluded": True,
        "blind_test_leaks": 0,
        "hard_case_leaks": 0,
        "sha256": file_sha256(out),
    }
    (out.parent / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
