"""Scratch: HK/Macau alias + local-phone augmentation (round 3).

Targets known omniformat regressions:
  - user_hard_004 hk_8digit: "香港九龙旺角..." prefixed-alias split -> city=九龙, district=旺角
  - user_hard_006 macau_plus853: "澳门氹仔..." +853 spaced phone -> strip, city=氹仔, district=""
Gold labels follow the existing omniformat contract (alias city / official district forms).
Permanent hard cases' exact raw_texts are excluded by construction + exact-overlap checks.
Emits NEW file only: data/recipient_v2_hk_macau_alias/train_hk_macau_aug.jsonl
"""
from __future__ import annotations
import json
import random
from pathlib import Path

from src.data.build_v2_datasets import _make_phone, _sample_diverse_name
from src.data.sft_dataset import check_blind_test_leakage

SEED = 77

HK_ALIAS = {
    "九龙": ["旺角", "油麻地", "尖沙咀", "佐敦", "太子", "深水埗", "红磡", "土瓜湾", "观塘", "牛头角", "黄大仙", "彩虹", "九龙塘", "何文田", "荔枝角"],
    "香港岛": ["中环", "湾仔", "铜锣湾", "北角", "筲箕湾", "柴湾", "香港仔", "上环", "西环", "鲗鱼涌", "天后", "炮台山"],
    "新界": ["沙田", "荃湾", "屯门", "元朗", "大埔", "粉岭", "上水", "将军澳", "葵涌", "青衣", "马鞍山", "天水围"],
}
HK_OFFICIAL = {
    "九龙": ["油尖旺区", "深水埗区", "九龙城区", "黄大仙区", "观塘区"],
    "香港岛": ["中西区", "湾仔区", "东区", "南区"],
    "新界": ["沙田区", "荃湾区", "屯门区", "元朗区", "大埔区", "北区", "西贡区", "葵青区", "离岛区"],
}
HK_ROADS = ["弥敦道", "广东道", "亚皆老街", "上海街", "钵兰街", "花园街", "西洋菜南街", "皇后大道东", "轩尼诗道", "德辅道中", "骆克道", "英皇道", "青山公路", "沙田正街", "荃湾街市街", "屯门乡事会路"]
HK_BUILDINGS = ["美丽都大厦", "重庆大厦", "海富中心", "永安广场", "新世纪广场", "朗豪坊办公大楼", "泓富广场", "创纪之城", "太古城中心", "时代广场", "合和中心", "信德中心", "新城市广场", "屯门中央广场"]

MO_ALIAS = {
    "氹仔": ["广东大马路", "南京街", "成都街", "布拉干萨街", "孙逸仙博士大马路", "海洋花园大马路", "埃武拉街"],
    "澳门半岛": ["黑沙环马路", "俾利喇街", "高士德大马路", "新马路", "荷兰园大马路", "慕拉士大马路", "提督马路", "青洲大马路"],
    "路环": ["路环市区", "黑沙马路", "竹湾马路", "九澳高顶马路"],
}
MO_DISTRICT = {"氹仔": "", "澳门半岛": "花地玛堂区", "路环": "圣方济各堂区"}
MO_BUILDINGS = ["百利宝花园", "南晖大厦", "泉亮花园", "海洋花园", "濠庭都会", "金峰南岸", "雍景湾", "新城市花园", "华宝花园", "帝景轩"]
LETTERS = "ABCDEFKMNPRS"


def hk_phone(rng: random.Random) -> tuple[str, str]:
    canon = rng.choice("235679") + "".join(rng.choice("0123456789") for _ in range(7))
    style = rng.random()
    if style < 0.45:
        return canon, canon  # 连续 8 位（user_hard_004 形态）
    if style < 0.7:
        return f"+852 {canon[:4]} {canon[4:]}", canon
    if style < 0.85:
        return f"＋８５２ {canon[:4]} {canon[4:]}".translate(str.maketrans("0123456789", "０１２３４５６７８９")) if rng.random() < 0.5 else f"＋８５２ {canon}", canon
    return f"{canon[:4]}-{canon[4:]}", canon


def mo_phone(rng: random.Random) -> tuple[str, str]:
    canon = "6" + "".join(rng.choice("0123456789") for _ in range(7))
    style = rng.random()
    if style < 0.4:
        return f"+853 {canon[:4]} {canon[4:]}", canon  # user_hard_006 形态
    if style < 0.6:
        return canon, canon
    if style < 0.8:
        return f"＋８５３　{canon}".translate(str.maketrans("0123456789", "０１２３４５６７８９")), canon
    return f"+853-{canon[:4]}-{canon[4:]}", canon


def hk_addr(rng: random.Random) -> tuple[str, str, str, str]:
    region = rng.choice(list(HK_ALIAS))
    if rng.random() < 0.6:
        area = rng.choice(HK_ALIAS[region])
        dist = area
    else:
        dist = rng.choice(HK_OFFICIAL[region])
        area = dist
    road = rng.choice(HK_ROADS)
    no = rng.randrange(1, 1200)
    bld = rng.choice(HK_BUILDINGS)
    room_style = rng.random()
    if room_style < 0.4:
        fl = rng.randrange(2, 40)
        room = f"{bld}{fl}楼{fl}{rng.randrange(1,9):02d}室"
    elif room_style < 0.7:
        room = f"{bld}{rng.choice('ABCD')}座{rng.randrange(2,30)}楼{rng.choice(LETTERS)}室"
    elif room_style < 0.85:
        room = f"{bld}{rng.randrange(3,60)}楼"
    else:
        room = bld
    detail = f"{road}{no}号{room}"
    raw_region = f"香港{region}{area}"
    return raw_region, "香港特别行政区", region, dist, detail


def mo_addr(rng: random.Random) -> tuple[str, str, str, str]:
    zone = rng.choice(list(MO_ALIAS))
    road = rng.choice(MO_ALIAS[zone])
    no = rng.randrange(1, 900)
    bld = rng.choice(MO_BUILDINGS)
    style = rng.random()
    if style < 0.35:
        room = f"{bld}{rng.randrange(1,6)}座{rng.randrange(2,20)}楼{rng.choice(LETTERS)}室"
    elif style < 0.6:
        room = f"{bld}{rng.randrange(2,50)}楼"
    elif style < 0.8:
        room = f"{bld}{rng.randrange(2,30)}楼{rng.choice(LETTERS)}室"
    else:
        room = bld
    detail = f"{road}{no}号{room}"
    raw_region = f"澳门{zone}"
    return raw_region, "澳门特别行政区", zone, MO_DISTRICT[zone], detail


def wrap(rng: random.Random, name: str, phone: str, region: str, detail: str) -> str:
    style = rng.random()
    if style < 0.3:
        return f"{name} {phone} {region}{detail}"  # user_hard_004 形态
    if style < 0.5:
        return f"姓名：{name}手机：{phone}地址：{region}{detail}"  # user_hard_006 形态
    if style < 0.65:
        return f"收件人：{name}，电话：{phone}，地址：{region}{detail}"
    if style < 0.8:
        return f"收货人：{name}联系电话：{phone}详细地址：{region}{detail}"
    if style < 0.9:
        return f"{name}\n{phone}\n{region}\n{detail}"
    return f"【收件人】{name}【手机】{phone}【地址】{region}{detail}"


def main() -> None:
    rng = random.Random(SEED)
    rows: list[dict] = []
    seen: set[str] = set()
    target_hk, target_mo = 1400, 900
    hk_rows = mo_rows = 0
    while hk_rows < target_hk or mo_rows < target_mo:
        want_hk = hk_rows < target_hk and (mo_rows >= target_mo or rng.random() < 0.6)
        name = _sample_diverse_name(rng, None)
        if want_hk:
            region, prov, city, dist, detail = hk_addr(rng)
            phone_raw, canon = hk_phone(rng)
            hk_rows += 1
        else:
            region, prov, city, dist, detail = mo_addr(rng)
            phone_raw, canon = mo_phone(rng)
            mo_rows += 1
        raw = wrap(rng, name, phone_raw, region, detail)
        if raw in seen:
            continue
        seen.add(raw)
        rows.append({
            "raw_text": raw,
            "target_json": {
                "recipient_name": name, "phone": canon, "province": prov, "city": city,
                "district": dist, "street": "", "detail_address": detail,
            },
            "task_name": "recipient_extraction",
            "category": "hk_alias_local_phone" if want_hk else "mo_alias_local_phone",
            "missing_province_policy": "infer_from_geo_knowledge",
        })

    leaks = check_blind_test_leakage([r["raw_text"] for r in rows], "data/recipient_v2_preserve_fixed/blind_test.jsonl")
    if leaks:
        raise SystemExit(f"blind leakage: {len(leaks)}")
    for extra in ["data/eval_edge_cases/user_hard_cases.jsonl", "data/eval_edge_cases/commercial_open_benchmark.jsonl", "data/eval_geo_probe/geo_probe.jsonl"]:
        with open(extra, encoding="utf-8") as fh:
            texts = {str(json.loads(l).get("raw_text") or json.loads(l).get("text") or "") for l in fh if l.strip()}
        hit = [r["raw_text"] for r in rows if r["raw_text"] in texts]
        if hit:
            raise SystemExit(f"leakage in {extra}: {hit[0][:60]}")

    out = Path("data/recipient_v2_hk_macau_alias/train_hk_macau_aug.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} (hk={hk_rows}, mo={mo_rows}) -> {out}")


if __name__ == "__main__":
    main()
