"""Taiwan-focused floor, room and postcode augmentation with regional controls."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from data._gen_commercial_aug import _local_phone
from src.data.build_v2_datasets import (
    _BUILDINGS,
    _ROADS,
    _SIMP_TO_TRAD_EXT,
    _make_phone,
    _sample_diverse_name,
    load_admin_triples,
)
from src.data.sft_dataset import canonicalize_target_dict, check_blind_test_leakage, file_sha256

_TAIWAN = [
    ("台北市", "信义区", "", "信义路五段", "台北101"),
    ("台北市", "大安区", "", "忠孝东路四段", "SOGO复兴馆"),
    ("新北市", "板桥区", "", "文化路一段", "新板特区"),
    ("台中市", "西屯区", "", "台湾大道三段", "中港金融中心"),
    ("高雄市", "左营区", "福山里", "博爱三路", "左营大厦"),
    ("高雄市", "前金区", "", "中正四路", "高雄商务中心"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--taiwan-n", type=int, default=2000)
    parser.add_argument("--control-n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="data/recipient_v2_floor_postcode")
    parser.add_argument("--blind-test", default="data/recipient_v2_preserve_fixed/blind_test.jsonl")
    parser.add_argument("--hard-cases", default="data/eval_edge_cases/user_hard_cases.jsonl")
    args = parser.parse_args()
    rng = random.Random(args.seed)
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
    rows: list[dict] = []
    seen: set[str] = set()
    total = args.taiwan_n + args.control_n
    while len(rows) < total:
        taiwan = len(rows) < args.taiwan_n
        name = _sample_diverse_name(rng, None)
        if taiwan:
            city, dist, street, road, building = rng.choice(_TAIWAN)
            prov = "台湾省"
            raw_phone, phone = _local_phone(rng, prov)
            postcode = rng.choice(["110", "110", str(rng.randint(100, 999))])
        else:
            prov, city, dist = rng.choice(triples)
            street = ""
            road = rng.choice(_ROADS)
            building = rng.choice(_BUILDINGS)
            raw_phone, phone = _make_phone(rng, "standard")
            postcode = f"{rng.randint(0, 999999):06d}"
        number = rng.randint(1, 999)
        floor = 89 if rng.random() < 0.15 else rng.randint(2, 99)
        room_style = rng.random()
        if room_style < 0.45:
            room = ""
        elif room_style < 0.80:
            room = f"{floor}{rng.randint(1, 20):02d}室"
        else:
            room = f"{rng.choice('ABCDEFK')}室"
        building_text = building if rng.random() < (0.55 if taiwan else 0.70) else ""
        detail = f"{road}{number}号{building_text}{floor}楼{room}"
        addr = f"{city}{dist}{street}{detail}"
        postal_style = rng.choice([
            " ({postcode})",
            "（{postcode}）",
            "，邮编：{postcode}",
            " 邮编 {postcode}",
        ])
        raw = rng.choice([
            "{name} {phone} {addr}{postal}",
            "收件人：{name}，电话：{phone}，地址：{addr}{postal}",
            "姓名：{name}手机：{phone}地址：{addr}{postal}",
            "收货人：{name}\n联系电话：{phone}\n详细地址：{addr}{postal}",
        ]).format(name=name, phone=raw_phone, addr=addr, postal=postal_style.format(postcode=postcode))
        target = {
            "recipient_name": name,
            "phone": phone,
            "province": prov,
            "city": city,
            "district": dist,
            "street": street,
            "detail_address": detail,
        }
        if rng.random() < 0.20:
            raw = raw.translate(_SIMP_TO_TRAD_EXT)
            target = {key: value.translate(_SIMP_TO_TRAD_EXT) if key != "phone" else value for key, value in target.items()}
        if raw in seen or raw in hard_texts:
            continue
        seen.add(raw)
        rows.append({
            "raw_text": raw,
            "target_json": canonicalize_target_dict(target),
            "task_name": "recipient_extraction",
            "category": "taiwan_floor_postcode_aug" if taiwan else "floor_postcode_control_aug",
            "missing_province_policy": "infer_from_geo_knowledge",
        })
    leaks = check_blind_test_leakage([row["raw_text"] for row in rows], args.blind_test)
    if leaks:
        raise SystemExit(f"blind-test leakage: {leaks[:3]}")
    out = Path(args.out_dir)
    out.mkdir(exist_ok=False)
    path = out / "train_floor_postcode_aug.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    manifest = {
        "seed": args.seed,
        "taiwan_rows": args.taiwan_n,
        "control_rows": args.control_n,
        "floor_89_included": True,
        "postcode_excluded_from_detail_address": True,
        "blind_test_leaks": 0,
        "hard_case_leaks": 0,
        "sha256": file_sha256(path),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
