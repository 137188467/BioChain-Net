"""Taiwan floor + bracket postcode FIDELITY augmentation (postcode preserved in gold).

Reverses the earlier floor_postcode_aug convention which taught the model to DROP
postcodes (detail_address excluded them). Here gold detail_address keeps the
postcode verbatim, covering the 'no building name + floor + (postcode)' gap
reported as user_hard_012. Emits NEW file only; excludes hard-case raw inputs.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from data._gen_commercial_aug import _local_phone
from src.data.build_v2_datasets import (
    _BUILDINGS,
    _ROADS,
    _make_phone,
    _sample_diverse_name,
    load_admin_triples,
)
from src.data.sft_dataset import canonicalize_target_dict, check_blind_test_leakage

_TAIWAN = [
    ("台北市", "信义区", "", "信义路五段", "台北101"),
    ("台北市", "大安区", "", "忠孝东路四段", "SOGO复兴馆"),
    ("台北市", "中山区", "", "南京东路二段", "松江商业大楼"),
    ("新北市", "板桥区", "", "文化路一段", "新板特区"),
    ("新北市", "中和区", "", "中正路", "中和环球中心"),
    ("台中市", "西屯区", "", "台湾大道三段", "中港金融中心"),
    ("台南市", "东区", "", "中华东路三段", "台南商务中心"),
    ("高雄市", "左营区", "福山里", "博爱三路", "左营大厦"),
    ("高雄市", "前金区", "", "中正四路", "高雄商务中心"),
]

_POSTAL_STYLES = [" ({pc})", "（{pc}）", "，邮编：{pc}", " 邮编 {pc}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--taiwan-n", type=int, default=800)
    ap.add_argument("--control-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=44)
    ap.add_argument("--out", default="data/recipient_v2_geo_exhaustive/train_tw_postcode_fidelity.jsonl")
    ap.add_argument("--blind-test", default="data/recipient_v2_preserve_fixed/blind_test.jsonl")
    ap.add_argument("--hard-cases", default="data/eval_edge_cases/user_hard_cases.jsonl")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    triples = [
        t for t in load_admin_triples(Path("data/admin"))
        if not t[0].endswith("特别行政区") and t[0] != "台湾省"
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
            postcode = rng.choice(["110", "110", "106", str(rng.randint(100, 999))])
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
        building_text = building if rng.random() < (0.35 if taiwan else 0.60) else ""
        postal = rng.choice(_POSTAL_STYLES).format(pc=postcode)
        detail = f"{road}{number}号{building_text}{floor}楼{room}{postal}"
        addr = f"{city}{dist}{street}{detail}"
        raw = rng.choice([
            "{name} {phone} {addr}",
            "收件人：{name}，电话：{phone}，地址：{addr}",
            "姓名：{name}手机：{phone}地址：{addr}",
            "收货人：{name}\n联系电话：{phone}\n详细地址：{addr}",
        ]).format(name=name, phone=raw_phone, addr=addr)
        target = {
            "recipient_name": name,
            "phone": phone,
            "province": prov,
            "city": city,
            "district": dist,
            "street": street,
            "detail_address": detail,
        }
        if raw in seen or raw in hard_texts:
            continue
        seen.add(raw)
        rows.append({
            "raw_text": raw,
            "target_json": canonicalize_target_dict(target),
            "task_name": "recipient_extraction",
            "category": "tw_postcode_fidelity" if taiwan else "postcode_fidelity_control",
            "missing_province_policy": "infer_from_geo_knowledge",
        })
    leaks = check_blind_test_leakage([row["raw_text"] for row in rows], args.blind_test)
    if leaks:
        raise SystemExit(f"blind-test leakage: {leaks[:3]}")
    out = Path(args.out)
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} -> {out}; leaks=0; hard_excluded={len(hard_texts)}")


if __name__ == "__main__":
    main()
