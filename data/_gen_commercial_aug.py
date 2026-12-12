"""Targeted HK/Macao/Taiwan local-phone and masked-room-suffix augmentation."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from src.data.build_v2_datasets import (
    _COMMON_NAMES,
    _HALF_TO_FULL,
    _ROADS,
    _SIMP_TO_TRAD_EXT,
    _sample_diverse_name,
    load_admin_triples,
)
from src.data.sft_dataset import canonicalize_target_dict, check_blind_test_leakage, file_sha256

_REGIONS = [
    ("香港特别行政区", "香港岛", "中西区", "中环", "皇后大道中", "中环中心", ""),
    ("香港特别行政区", "香港岛", "湾仔区", "湾仔", "轩尼诗道", "希慎广场", ""),
    ("香港特别行政区", "香港岛", "东区", "北角", "英皇道", "友邦广场", ""),
    ("香港特别行政区", "九龙", "油尖旺区", "旺角", "弥敦道", "始创中心", ""),
    ("香港特别行政区", "九龙", "旺角", "", "弥敦道", "始创中心", ""),
    ("香港特别行政区", "九龙", "九龙城区", "红磡", "漆咸道北", "都会海逸酒店", ""),
    ("香港特别行政区", "新界", "沙田区", "沙田", "沙田正街", "新城市广场", ""),
    ("澳门特别行政区", "澳门半岛", "花地玛堂区", "黑沙环", "黑沙环马路", "南晖大厦", ""),
    ("澳门特别行政区", "氹仔", "", "", "广东大马路", "百利宝花园", ""),
    ("澳门特别行政区", "氹仔", "嘉模堂区", "氹仔", "广东大马路", "百利宝花园", ""),
    ("台湾省", "台北市", "信义区", "", "信义路五段", "台北101", ""),
    ("台湾省", "高雄市", "左营区", "", "博爱三路", "左营大厦", "福山里"),
]


def _local_phone(rng: random.Random, province: str) -> tuple[str, str]:
    if province == "台湾省":
        canon = "09" + "".join(str(rng.randint(0, 9)) for _ in range(8))
        formats = [
            canon,
            f"{canon[:4]} {canon[4:7]} {canon[7:]}",
            f"+886 {canon[1:4]} {canon[4:7]} {canon[7:]}",
        ]
    else:
        canon = rng.choice("2356789" if province.startswith("香港") else "6") + "".join(
            str(rng.randint(0, 9)) for _ in range(7)
        )
        code = "852" if province.startswith("香港") else "853"
        formats = [
            canon,
            f"{canon[:4]} {canon[4:]}",
            f"{canon[:4]}-{canon[4:]}",
            f"+{code} {canon[:4]} {canon[4:]}",
            f"+{code}-{canon[:4]}-{canon[4:]}",
        ]
    raw = rng.choice(formats)
    if rng.random() < 0.22:
        raw = raw.translate(_HALF_TO_FULL).replace("+", "＋")
    return raw, canon


def _hk_row(rng: random.Random) -> dict:
    prov, alias, dist, area, road, building, street = rng.choice(_REGIONS)
    name = _sample_diverse_name(rng, None)
    raw_phone, phone = _local_phone(rng, prov)
    number = rng.randint(1, 999)
    floor = rng.randint(2, 88)
    style = rng.random()
    unit = ""
    if style < 0.45:
        room = ""
    elif style < 0.70:
        room = f"{floor}{rng.randint(1, 20):02d}室"
    elif style < 0.90:
        unit = f"{rng.randint(1, 8)}座"
        room = f"{rng.choice('ABCDEFK')}室"
    else:
        room = f"{rng.choice('ABCDEFK')}室"
    detail = f"{area}{road}{number}号{building}{unit}{floor}楼{room}"
    explicit = rng.random() < 0.35
    if explicit:
        city = prov if prov.endswith("特别行政区") else alias
        prefix = prov if prov.endswith("特别行政区") else f"{prov}{alias}"
    else:
        city = alias
        prefix = alias
        if alias in ("九龙", "氹仔") and rng.random() < 0.40:
            prefix = f"{'香港' if alias == '九龙' else '澳门'}{alias}"
    raw_addr = f"{prefix}{dist}{street}{detail}"
    templates = [
        "收货人：{name}联系电话：{phone}详细地址：{addr}",
        "收货人：{name}\n联系电话：{phone}\n详细地址：{addr}",
        "{name} {phone} {addr}",
        "姓名：{name}手机：{phone}地址：{addr}",
        "【收货人】{name}【电话】{phone}【地址】{addr}",
    ]
    raw = rng.choice(templates).format(name=name, phone=raw_phone, addr=raw_addr)
    target = {
        "recipient_name": name,
        "phone": phone,
        "province": prov,
        "city": city,
        "district": dist,
        "street": street,
        "detail_address": detail,
    }
    if rng.random() < 0.25:
        raw = raw.translate(_SIMP_TO_TRAD_EXT)
        target = {key: value.translate(_SIMP_TO_TRAD_EXT) if key != "phone" else value for key, value in target.items()}
    return {
        "raw_text": raw,
        "target_json": canonicalize_target_dict(target),
        "task_name": "recipient_extraction",
        "category": "hk_macau_tw_local_aug",
        "missing_province_policy": "infer_from_geo_knowledge",
    }


def _masked_row(rng: random.Random, triples: list[tuple[str, str, str]]) -> dict:
    prov, city, dist = rng.choice(triples)
    traditional = rng.random() < 0.30
    surname = rng.choice(_COMMON_NAMES)[0]
    raw_stars = "＊＊＊＊" if traditional or rng.random() < 0.35 else "****"
    name_star = "＊" if traditional else "*"
    prefix = rng.choice(["138", "139", "186"])
    tail = "".join(str(rng.randint(0, 9)) for _ in range(4))
    ext = "".join(str(rng.randint(0, 9)) for _ in range(4))
    phone = f"{prefix}****{tail}-{ext}"
    raw_phone = f"{prefix}-{raw_stars} {tail}转{ext}"
    if traditional or rng.random() < 0.35:
        raw_phone = raw_phone.translate(_HALF_TO_FULL)
    mode = rng.choices(["room", "room_digits", "building"], weights=[0.65, 0.20, 0.15], k=1)[0]
    road = rng.choice(_ROADS)
    room = f"{rng.randint(1, 20)}{rng.randint(1, 9):02d}" if mode == "room_digits" else ""
    suffix = "" if mode == "building" else "室"
    raw_detail = f"{road}{raw_stars}{room}{suffix}"
    detail = f"{road}****{room}{suffix}"
    emoji = "🙏" if mode == "room" or rng.random() < 0.30 else ""
    raw = f"★收件人：{surname}{name_star}，电话：{raw_phone}，地址：{prov}{city}{dist}{raw_detail}{emoji}"
    target = {
        "recipient_name": f"{surname}*",
        "phone": phone,
        "province": prov,
        "city": city,
        "district": dist,
        "street": "",
        "detail_address": detail,
    }
    if traditional:
        raw = raw.translate(_SIMP_TO_TRAD_EXT)
        target = {key: value.translate(_SIMP_TO_TRAD_EXT) if key != "phone" else value for key, value in target.items()}
    return {
        "raw_text": raw,
        "target_json": canonicalize_target_dict(target),
        "task_name": "recipient_extraction",
        "category": "masked_room_suffix_aug",
        "missing_province_policy": "infer_from_geo_knowledge",
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hk-n", type=int, default=4000)
    parser.add_argument("--mask-n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="data/recipient_v2_commercial")
    parser.add_argument("--blind-test", default="data/recipient_v2_preserve_fixed/blind_test.jsonl")
    parser.add_argument("--hard-cases", default="data/eval_edge_cases/user_hard_cases.jsonl")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=False)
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
    hk_rows: list[dict] = []
    mask_rows: list[dict] = []
    seen: set[str] = set()
    while len(hk_rows) < args.hk_n or len(mask_rows) < args.mask_n:
        row = _hk_row(rng) if len(hk_rows) < args.hk_n else _masked_row(rng, triples)
        if len(hk_rows) >= args.hk_n:
            row = _masked_row(rng, triples)
        if row["raw_text"] in seen or row["raw_text"] in hard_texts:
            continue
        seen.add(row["raw_text"])
        if row["category"] == "hk_macau_tw_local_aug":
            hk_rows.append(row)
        else:
            mask_rows.append(row)
    rows = hk_rows + mask_rows
    leaks = check_blind_test_leakage([row["raw_text"] for row in rows], args.blind_test)
    if leaks:
        raise SystemExit(f"blind-test leakage: {leaks[:3]}")
    _write(out / "train_hk_local_aug.jsonl", hk_rows)
    _write(out / "train_masked_room_aug.jsonl", mask_rows)
    manifest = {
        "seed": args.seed,
        "counts": {"hk_macau_tw_local_aug": len(hk_rows), "masked_room_suffix_aug": len(mask_rows)},
        "policies": {
            "hk_macau_phone": "local_number_without_international_prefix",
            "city_alias": "explicit_sar_keeps_sar; geographic_alias_keeps_alias",
            "masked_room_suffix": "preserve_stars_room_suffix_and_input_orthography",
        },
        "sha256": {
            name: file_sha256(out / name)
            for name in ("train_hk_local_aug.jsonl", "train_masked_room_aug.jsonl")
        },
        "blind_test_leaks": 0,
        "hard_case_leaks": 0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
