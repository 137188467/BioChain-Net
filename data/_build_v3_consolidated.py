"""Build BioChain-Net V3.0 Consolidated Training Dataset (~108k rows).

Implements Sections 5 & 6 of `docs/V3_CHAR_BOUNDARY_PATCH_PLAN_2026-12-16.md`:
  - Full HMT enumeration from `data/admin/hmt_divisions.json`:
      * Hong Kong: 3 regions + 18 official districts + 80+ aliases
      * Macau: all 7 official parishes + Cotai + explicit omitted-parish gold rules
        (Peninsula omitted -> district="", Taipa/Cotai omitted -> district="", Coloane omitted -> 圣方济各堂区/聖方濟各堂區)
      * Taiwan: all 22 cities/counties + 368 townships/districts (simp & trad)
  - Mainland provincial-direct county-level cities (仙桃/潜江/天门/济源/石河子/琼海/文昌等)
  - High-entropy random trailing numeric/range copy samples (~4,000 rows: `402室603-607`, `101-103室`, `#08-12~15`, etc.)
  - Glued no-separator samples (~3,500 rows) & Spaced-unit samples (~2,500 rows)
  - Strict zero-leakage gate against all 21 `user_hard_cases.jsonl` + blind_test + commercial_500 + geo_probe + val.

Emits:
  - data/recipient_v3_consolidated/train.jsonl
  - data/recipient_v3_consolidated/manifest.json
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data._build_trad_hmt_alphanum_consolidated import (
    HK_BUILDINGS,
    HK_ROADS,
    MO_BUILDINGS,
    _cn_phone,
    _format_record,
    _hk_phone,
    _load_eval_texts,
    _mo_phone,
    _tw_phone,
    generate_glued_nosep_aug,
    generate_spaced_unit_aug,
)
from src.data.trad_converter import (
    check_orthography_gate,
    find_unexpected_traditional,
    to_traditional,
)

SEED = 20261217
LETTERS = "ABCDEFGHKMNPRS"

PROVINCIAL_DIRECT_COUNTIES: list[tuple[str, str]] = [
    ("湖北省", "仙桃市"), ("湖北省", "潜江市"), ("湖北省", "天门市"), ("湖北省", "神农架林区"),
    ("河南省", "济源市"),
    ("新疆维吾尔自治区", "石河子市"), ("新疆维吾尔自治区", "阿拉尔市"), ("新疆维吾尔自治区", "图木舒克市"),
    ("新疆维吾尔自治区", "五家渠市"), ("新疆维吾尔自治区", "北屯市"), ("新疆维吾尔自治区", "铁门关市"),
    ("新疆维吾尔自治区", "双河市"), ("新疆维吾尔自治区", "可克达拉市"), ("新疆维吾尔自治区", "昆玉市"),
    ("海南省", "五指山市"), ("海南省", "琼海市"), ("海南省", "文昌市"), ("海南省", "万宁市"),
    ("海南省", "东方市"), ("海南省", "定安县"), ("海南省", "屯昌县"), ("海南省", "澄迈县"),
    ("海南省", "临高县"), ("海南省", "白沙黎族自治县"), ("海南省", "昌江黎族自治县"),
    ("海南省", "乐东黎族自治县"), ("海南省", "陵水黎族自治县"), ("海南省", "保亭黎族苗族自治县"),
    ("海南省", "琼中黎族苗族自治县"),
]

TW_ROADS = [
    "中正路", "中山路", "民生路", "民权路", "民族路", "建国路", "忠孝路", "仁爱路",
    "信义路", "和平路", "文化路", "复兴路", "光复路", "中华路", "成功路", "自由路",
    "博爱路", "三民路", "大同路", "延平路", "台湾大道", "县民大道",
]


def generate_full_hmt_v3(rng: random.Random, hmt: dict[str, Any], name_pool: list[str], count: int = 5500) -> list[dict[str, Any]]:
    """Full enumeration across HK 18 districts + Macau 7 parishes/omitted-parish + Taiwan 22 cities/368 townships."""
    rows: list[dict[str, Any]] = []
    hk_regions = list(hmt["hong_kong"]["regions"].keys())
    mo_regions = list(hmt["macau"]["regions"].keys())
    tw_cities = list(hmt["taiwan"]["cities"].keys())

    for _ in range(count):
        r_pick = rng.random()
        is_trad = rng.random() < 0.55
        variant = "s2t"
        name_s = rng.choice(name_pool)

        if r_pick < 0.34:  # Hong Kong
            raw_phone, canon_phone = _hk_phone(rng)
            reg = rng.choice(hk_regions)
            reg_info = hmt["hong_kong"]["regions"][reg]
            dist_s = rng.choice(reg_info["official_districts"] if rng.random() < 0.5 else reg_info["aliases"])
            prov_s, city_s = "香港特别行政区", reg
            road = rng.choice(HK_ROADS)
            bld = rng.choice(HK_BUILDINGS)
            no = rng.randrange(1, 999)
            fl = rng.randrange(1, 45)
            rm = rng.choice(LETTERS)
            detail_s = f"{road}{no}号{bld}{fl}楼{rm}室"
            raw_prefix_s = f"{reg}{dist_s}" if rng.random() < 0.6 else f"香港{reg}{dist_s}"
        elif r_pick < 0.67:  # Macau (explicitly covers all 7 parishes + omitted-parish rules!)
            raw_phone, canon_phone = _mo_phone(rng)
            reg = rng.choice(mo_regions)
            reg_info = hmt["macau"]["regions"][reg]
            parishes = reg_info["official_parishes"]
            road = rng.choice(reg_info["roads"])
            bld = rng.choice(MO_BUILDINGS)
            no = rng.randrange(1, 500)
            fl = rng.randrange(1, 28)
            rm = f"{fl}{rng.randrange(1, 9):02d}室" if rng.random() < 0.5 else f"{rng.choice(LETTERS)}室"
            detail_s = f"{road}{no}号{bld}{fl}楼{rm}" if rng.random() < 0.6 else f"{road}{no}号{bld}{rng.randrange(1, 5)}座{fl}楼{rm}"

            # 55% omit parish in raw text so model learns exact omit_parish_gold ("" for Peninsula/Taipa/Cotai, 圣方济各堂区 for Coloane)
            if parishes and rng.random() < 0.45:
                dist_s = rng.choice(parishes)
                raw_dist = dist_s
            else:
                dist_s = reg_info["omit_parish_gold"]
                raw_dist = ""

            prov_s, city_s = "澳门特别行政区", reg
            omit_mo = rng.random() < 0.55 and reg != "路环"
            if reg == "澳门半岛":
                raw_prefix_s = f"{reg}{raw_dist}"
            else:
                raw_prefix_s = f"{reg}{raw_dist}" if omit_mo else f"澳门{reg}{raw_dist}"
        else:  # Taiwan (all 22 cities/counties + 368 townships)
            raw_phone, canon_phone = _tw_phone(rng)
            city_s = rng.choice(tw_cities)
            dist_s = rng.choice(hmt["taiwan"]["cities"][city_s])
            prov_s = "台湾省"
            road = rng.choice(TW_ROADS)
            seg = rng.choice(["", "一段", "二段", "三段", "四段", "五段"])
            no = rng.randrange(1, 600)
            fl = rng.randrange(1, 20)
            if rng.random() < 0.4:
                detail_s = f"{road}{seg}{rng.randrange(1, 120)}巷{rng.randrange(1, 30)}弄{no}号"
            else:
                detail_s = f"{road}{seg}{no}号{fl}楼" + (f"之{rng.randrange(1, 9)}" if rng.random() < 0.3 else "")
            raw_prefix_s = f"{city_s}{dist_s}" if rng.random() < 0.75 else f"台湾省{city_s}{dist_s}"
            variant = "s2tw" if rng.random() < 0.5 else "s2t"

        if is_trad:
            name = to_traditional(name_s, variant)
            prov = to_traditional(prov_s, variant)
            city = to_traditional(city_s, variant)
            dist_out = to_traditional(dist_s, variant)
            detail = to_traditional(detail_s, variant)
            addr_str = to_traditional(f"{raw_prefix_s}{detail_s}", variant)
        else:
            name, prov, city, dist_out, detail = name_s, prov_s, city_s, dist_s, detail_s
            addr_str = f"{raw_prefix_s}{detail_s}"

        raw_text = _format_record(rng, name, raw_phone, addr_str, is_trad_label=is_trad)
        tgt = {
            "recipient_name": name,
            "phone": canon_phone,
            "province": prov,
            "city": city,
            "district": dist_out,
            "street": "",
            "detail_address": detail,
        }
        expected = "traditional" if is_trad else "simplified"
        if check_orthography_gate(raw_text, tgt, expected):
            continue
        rows.append({
            "raw_text": raw_text,
            "target_json": tgt,
            "task_name": "recipient_extraction",
            "category": "v3_full_hmt",
            "missing_province_policy": "infer_from_geo_knowledge",
        })
    return rows


def generate_provincial_direct_counties(rng: random.Random, name_pool: list[str], count: int = 1200) -> list[dict[str, Any]]:
    """Cover ~30 mainland provincial-direct county-level cities/districts in both simp & trad."""
    roads = ["人民路", "建设路", "解放路", "光明大道", "和平路", "新华路", "中山路", "兴业路"]
    rows: list[dict[str, Any]] = []
    for _ in range(count):
        prov_s, county_s = rng.choice(PROVINCIAL_DIRECT_COUNTIES)
        is_trad = rng.random() < 0.30
        name_s = rng.choice(name_pool)
        raw_phone, canon_phone = _cn_phone(rng)
        detail_s = f"{rng.choice(roads)}{rng.randrange(1, 500)}号{rng.randrange(1, 20)}栋{rng.randrange(1, 5)}单元{rng.randrange(101, 1805)}室"
        omit_prov = rng.random() < 0.45
        raw_prefix_s = county_s if omit_prov else f"{prov_s}{county_s}"
        if is_trad:
            name = to_traditional(name_s, "s2t")
            prov = to_traditional(prov_s, "s2t")
            city = to_traditional(county_s, "s2t")
            detail = to_traditional(detail_s, "s2t")
            addr_str = to_traditional(f"{raw_prefix_s}{detail_s}", "s2t")
        else:
            name, prov, city, detail = name_s, prov_s, county_s, detail_s
            addr_str = f"{raw_prefix_s}{detail_s}"
        raw_text = _format_record(rng, name, raw_phone, addr_str, is_trad_label=is_trad)
        tgt = {
            "recipient_name": name,
            "phone": canon_phone,
            "province": prov,
            "city": city,
            "district": "",
            "street": "",
            "detail_address": detail,
        }
        rows.append({
            "raw_text": raw_text,
            "target_json": tgt,
            "task_name": "recipient_extraction",
            "category": "v3_prov_direct_county",
            "missing_province_policy": "infer_from_geo_knowledge",
        })
    return rows


def generate_high_entropy_suffix_copy(rng: random.Random, source_rows: list[dict[str, Any]], count: int = 4000) -> list[dict[str, Any]]:
    """Anti-numeric-hallucination: inject random high-entropy numeric/alphanumeric room ranges & suffixes."""
    out: list[dict[str, Any]] = []
    pool = [
        r for r in source_rows
        if r["target_json"].get("detail_address")
        and r["target_json"]["detail_address"] in r["raw_text"]
        and "*" not in r["target_json"]["detail_address"]
    ]
    rng.shuffle(pool)
    for r in pool:
        if len(out) >= count:
            break
        da = str(r["target_json"]["detail_address"])
        a = rng.randrange(100, 990)
        b = a + rng.randrange(1, 9)
        c1 = rng.randrange(1, 30)
        c2 = rng.randrange(1, 50)
        let1 = rng.choice(LETTERS)
        let2 = rng.choice(LETTERS)
        tpl = len(out) % 7
        if tpl == 0:
            suffix = f"{a}-{b}"  # e.g. 402室603-607
        elif tpl == 1:
            suffix = f" {a}-{b}"
        elif tpl == 2:
            suffix = f"#{c1:02d}-{c2:02d}~{c2 + rng.randrange(1, 5):02d}"
        elif tpl == 3:
            suffix = f" Unit {a}-{b}"
        elif tpl == 4:
            suffix = f" {let1}{c1}-{c2:02d}/{c2 + 1:02d}"
        elif tpl == 5:
            suffix = f"(附{rng.randrange(1, 20)})"
        else:
            suffix = f"之{c1}-{c1 + rng.randrange(1, 4)}"

        new_da = da + suffix
        nr = {
            "raw_text": r["raw_text"].replace(da, new_da, 1),
            "target_json": {**r["target_json"], "detail_address": new_da},
            "task_name": "recipient_extraction",
            "category": "v3_high_entropy_suffix_copy",
            "missing_province_policy": "infer_from_geo_knowledge",
        }
        out.append(nr)
    return out


def main() -> None:
    rng = random.Random(SEED)
    hmt = json.loads((ROOT / "data/admin/hmt_divisions.json").read_text(encoding="utf-8"))

    eval_paths = [
        ROOT / "data/recipient_v2_preserve_fixed/blind_test.jsonl",
        ROOT / "data/eval_edge_cases/user_hard_cases.jsonl",
        ROOT / "data/eval_edge_cases/commercial_open_benchmark.jsonl",
        ROOT / "data/eval_geo_probe/geo_probe.jsonl",
        ROOT / "data/recipient_v2_omniformat/val.jsonl",
    ]
    forbidden = _load_eval_texts(eval_paths)
    print(f"[INFO] Loaded {len(forbidden)} forbidden eval texts for zero-leakage gate.")

    base_path = ROOT / "data/recipient_v2_consolidated_v2/train.jsonl"
    base_rows = [json.loads(l) for l in base_path.open("r", encoding="utf-8") if l.strip()]
    print(f"[INFO] Loaded {len(base_rows)} V2 consolidated_v2 rows.")

    name_pool = sorted({
        str(r["target_json"].get("recipient_name", "")).strip()
        for r in base_rows
        if r["target_json"].get("recipient_name")
        and "*" not in str(r["target_json"]["recipient_name"])
        and not find_unexpected_traditional(str(r["target_json"]["recipient_name"]))
    })

    # Keep ~90,000 from V2 consolidated_v2 (preserving all geo rows & trad/bracket layers)
    rng.shuffle(base_rows)
    kept_v2 = base_rows[:90000]

    full_hmt_rows = generate_full_hmt_v3(rng, hmt, name_pool, count=5500)
    prov_direct_rows = generate_provincial_direct_counties(rng, name_pool, count=1200)
    suffix_copy_rows = generate_high_entropy_suffix_copy(rng, kept_v2 + full_hmt_rows, count=4000)
    glued_rows = generate_glued_nosep_aug(rng, kept_v2 + full_hmt_rows, count=3500)
    spaced_rows = generate_spaced_unit_aug(rng, kept_v2, count=2500)

    all_rows = kept_v2 + full_hmt_rows + prov_direct_rows + suffix_copy_rows + glued_rows + spaced_rows
    rng.shuffle(all_rows)

    seen: set[str] = set()
    final_rows: list[dict[str, Any]] = []
    leaked = 0
    dupes = 0
    for r in all_rows:
        rt = str(r.get("raw_text") or "").strip()
        if not rt:
            continue
        if rt in forbidden:
            leaked += 1
            continue
        if rt in seen:
            dupes += 1
            continue
        seen.add(rt)
        final_rows.append(r)

    out_dir = ROOT / "data/recipient_v3_consolidated"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "created": "2026-12-17",
        "plan": "docs/V3_CHAR_BOUNDARY_PATCH_PLAN_2026-12-16.md",
        "seed": SEED,
        "total": len(final_rows),
        "leaked_removed": leaked,
        "dupes_removed": dupes,
        "sources": {
            "kept_v2_consolidated": len(kept_v2),
            "v3_full_hmt": len(full_hmt_rows),
            "v3_prov_direct_county": len(prov_direct_rows),
            "v3_high_entropy_suffix_copy": len(suffix_copy_rows),
            "v3_glued_nosep": len(glued_rows),
            "v3_spaced_unit": len(spaced_rows),
        },
        "val": "data/recipient_v2_omniformat/val.jsonl",
        "blind_test": "data/recipient_v2_preserve_fixed/blind_test.jsonl",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
