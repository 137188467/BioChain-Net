"""Build BioChain-Net V2.0 Consolidated Dataset V2 (Trad/HMT + Mixed-Script + Alphanum/Brackets + Spaced-Unit).

Implements Phases 2-5 of `docs/V2_TRAD_HMT_ALPHANUM_PLAN_2026-12-16.md`:
  - Phase 2: 2x2 Region x Orthography (Mainland ~70% simp / ~25% true trad / ~5% mixed;
             Geo-exhaustive traditional mirror; HK/Macau 55% trad / 35% simp / 10% mixed with omitted-prefix & multiline & 0-prefix +852)
  - Phase 3: Mixed-script orthography (4 real mixed patterns, char-by-char fidelity)
  - Phase 4: Alphanumeric / slash / valid bracket contrastive pairs (KEEP valid vs DROP notes vs composite)
  - Plus Spaced-unit door/building number augmentation (both simp & trad)
  - Phase 5: Consolidation (~105k rows), bidirectional orthography gate, and zero-leakage gate across all eval sets.

Emits:
  - data/recipient_v2_consolidated_v2/train.jsonl
  - data/recipient_v2_consolidated_v2/manifest.json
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

from src.data.sft_dataset import CANONICAL_FIELDS
from src.data.trad_converter import (
    check_orthography_gate,
    find_unexpected_traditional,
    find_unconverted_simplified,
    to_traditional,
)

SEED = 20261216

HK_ALIAS: dict[str, list[str]] = {
    "九龙": ["旺角", "油麻地", "尖沙咀", "佐敦", "太子", "深水埗", "红磡", "土瓜湾", "观塘", "牛头角", "黄大仙", "彩虹", "九龙塘", "何文田", "荔枝角"],
    "香港岛": ["中环", "湾仔", "铜锣湾", "北角", "筲箕湾", "柴湾", "香港仔", "上环", "西环", "鲗鱼涌", "天后", "炮台山"],
    "新界": ["沙田", "荃湾", "屯门", "元朗", "大埔", "粉岭", "上水", "将军澳", "葵涌", "青衣", "马鞍山", "天水围"],
}
HK_OFFICIAL: dict[str, list[str]] = {
    "九龙": ["油尖旺区", "深水埗区", "九龙城区", "黄大仙区", "观塘区"],
    "香港岛": ["中西区", "湾仔区", "东区", "南区"],
    "新界": ["沙田区", "荃湾区", "屯门区", "元朗区", "大埔区", "北区", "西贡区", "葵青区", "离岛区"],
}
HK_ROADS = [
    "弥敦道", "广东道", "亚皆老街", "上海街", "钵兰街", "花园街", "西洋菜南街",
    "皇后大道中", "皇后大道东", "轩尼诗道", "德辅道中", "骆克道", "英皇道",
    "青山公路", "沙田正街", "荃湾街市街", "屯门乡事会路", "干诺道中", "告士打道",
]
HK_VILLAGES = [
    "火炭村", "大围村", "排头村", "曾大屋村", "上禾輋村", "下禾輋村",
    "元朗旧墟村", "厦村", "屏山村", "锦田村", "大埔头村", "林村",
    "西贡墟村", "井栏树村", "南边围村", "粉岭围村", "上水乡", "屯门新村",
]
HK_BUILDINGS = [
    "美丽都大厦", "重庆大厦", "海富中心", "永安广场", "新世纪广场", "朗豪坊办公大楼",
    "泓富广场", "创纪之城", "太古城中心", "时代广场", "合和中心", "信德中心",
    "新城市广场", "屯门中央广场", "示例大厦", "环球大厦", "中环中心", "兴发工业大厦",
    "金丰工业大厦", "鸿图商业大厦", "德丰大厦", "置地广场",
]

MO_REGIONS: dict[str, tuple[str, list[str]]] = {
    "氹仔": ("", ["广东大马路", "南京街", "成都街", "布拉干萨街", "孙逸仙博士大马路", "海洋花园大马路", "埃武拉街"]),
    "澳门半岛": ("花地玛堂区", ["黑沙环马路", "俾利喇街", "高士德大马路", "新马路", "荷兰园大马路", "慕拉士大马路", "提督马路"]),
    "路环": ("圣方济各堂区", ["路环市区", "黑沙马路", "竹湾马路", "九澳高顶马路"]),
}
MO_BUILDINGS = ["百利宝花园", "南晖大厦", "泉亮花园", "海洋花园", "濠庭都会", "金峰南岸", "雍景湾", "新城市花园", "华宝花园", "帝景轩"]

TW_LOCS: list[tuple[str, str, list[str]]] = [
    ("台北市", "信义区", ["信义路五段", "松仁路", "忠孝东路五段", "光复南路"]),
    ("台北市", "大安区", ["敦化南路二段", "复兴南路一段", "仁爱路四段", "和平东路二段"]),
    ("新北市", "板桥区", ["文化路一段", "中山路一段", "县民大道二段", "民生路三段"]),
    ("新北市", "莺歌区", ["中正一路", "建国路", "文化路", "莺桃路"]),
    ("桃园市", "中坜区", ["中正路", "元化路", "延平路", "环北路"]),
    ("桃园市", "芦竹区", ["南崁路", "中正路", "忠孝西路", "奉化路"]),
    ("桃园市", "龟山区", ["复兴一路", "文化二路", "万寿路二段", "自强南路"]),
    ("高雄市", "左营区", ["博爱三路", "自由二路", "崇德路", "明诚二路"]),
    ("高雄市", "盐埕区", ["五福四路", "大勇路", "七贤三路", "建国四路"]),
    ("台中市", "西屯区", ["台湾大道三段", "市政路", "逢甲路", "文心路三段"]),
]

MAINLAND_COMM_LOCS: list[tuple[str, str, str, str]] = [
    ("广东省", "深圳市", "南山区", "高新南一道"),
    ("广东省", "广州市", "天河区", "体育西路"),
    ("广东省", "广州市", "黄埔区", "开泰大道"),
    ("北京市", "北京市", "朝阳区", "建国路"),
    ("上海市", "上海市", "浦东新区", "张杨路"),
    ("浙江省", "杭州市", "西湖区", "文三路"),
    ("浙江省", "温州市", "鹿城区", "人民东路"),
    ("江苏省", "苏州市", "工业园区", "星湖街"),
    ("四川省", "成都市", "武侯区", "天府大道北段"),
    ("辽宁省", "沈阳市", "沈河区", "青年大街"),
    ("新疆维吾尔自治区", "乌鲁木齐市", "天山区", "解放南路"),
    ("福建省", "厦门市", "思明区", "鹭江道"),
    ("湖北省", "武汉市", "洪山区", "光谷大道"),
]

DELIVERY_NOTES_SIMP = [
    "(放门口)", "（放门口）", "（勿放快递柜）", "(不要放驿站)", "（到前致电）",
    "(放保安室)", "（工作日派送）", "(周末不收)", "（放前台）", "(送前联系)",
]
DELIVERY_NOTES_TRAD = [
    "(放門口)", "（放門口）", "（勿放快遞櫃）", "(不要放自提點)", "（到前致電）",
    "(放保安室)", "（工作日派送）", "(週末不收)", "（放前台）", "(送前聯繫)",
]

LETTERS = "ABCDEFGHKMNPRS"


def _hk_phone(rng: random.Random) -> tuple[str, str]:
    # Include 0-leading 8-digit test/placeholder numbers (~15%) alongside real [2,3,5,6,7,8,9] prefixes
    if rng.random() < 0.15:
        canon = "0" + "".join(rng.choice("0123456789") for _ in range(7))
    else:
        canon = rng.choice("2356789") + "".join(rng.choice("0123456789") for _ in range(7))
    style = rng.random()
    if style < 0.35:
        return f"+852 {canon[:4]} {canon[4:]}", canon
    if style < 0.65:
        return canon, canon
    if style < 0.85:
        return f"{canon[:4]}-{canon[4:]}", canon
    return f"+852-{canon[:4]}-{canon[4:]}", canon


def _mo_phone(rng: random.Random) -> tuple[str, str]:
    canon = rng.choice(["6", "28"])
    canon = canon + "".join(rng.choice("0123456789") for _ in range(8 - len(canon)))
    style = rng.random()
    if style < 0.45:
        return f"+853 {canon[:4]} {canon[4:]}", canon
    if style < 0.75:
        return canon, canon
    return f"+853-{canon[:4]}-{canon[4:]}", canon


def _tw_phone(rng: random.Random) -> tuple[str, str]:
    canon = "09" + "".join(rng.choice("0123456789") for _ in range(8))
    style = rng.random()
    if style < 0.5:
        return canon, canon
    if style < 0.8:
        return f"{canon[:4]}-{canon[4:7]}-{canon[7:]}", canon
    return f"+886 {canon[1:4]} {canon[4:7]} {canon[7:]}", canon


def _cn_phone(rng: random.Random) -> tuple[str, str]:
    canon = "1" + rng.choice("356789") + "".join(rng.choice("0123456789") for _ in range(9))
    style = rng.random()
    if style < 0.6:
        return canon, canon
    if style < 0.85:
        return f"{canon[:3]}-{canon[3:7]}-{canon[7:]}", canon
    return f"{canon[:3]} {canon[3:7]} {canon[7:]}", canon


def _format_record(
    rng: random.Random,
    name: str,
    raw_phone: str,
    addr_str: str,
    is_trad_label: bool,
) -> str:
    style = rng.random()
    if is_trad_label:
        if style < 0.35:
            return f"收件人：{name}\n電話：{raw_phone}\n地址：{addr_str}"
        if style < 0.55:
            return f"收件人: {name}\n聯絡電話: {raw_phone}\n詳細地址: {addr_str}"
        if style < 0.78:
            return f"{name} {raw_phone} {addr_str}"
        return f"收件人：{name}，電話：{raw_phone}，地址：{addr_str}"
    else:
        if style < 0.30:
            return f"收件人：{name}\n电话：{raw_phone}\n地址：{addr_str}"
        if style < 0.50:
            return f"收件人: {name}\n手机: {raw_phone}\n地址: {addr_str}"
        if style < 0.80:
            return f"{name} {raw_phone} {addr_str}"
        return f"收件人：{name}，电话：{raw_phone}，地址：{addr_str}"


def _convert_row_full_trad(row: dict[str, Any], variant: str = "s2t") -> dict[str, Any]:
    """Convert both raw_text and all non-phone target_json fields to full traditional Chinese."""
    new_raw = to_traditional(row["raw_text"], variant)
    tgt = dict(row["target_json"])
    for k in CANONICAL_FIELDS:
        if k != "phone" and tgt.get(k):
            tgt[k] = to_traditional(str(tgt[k]), variant)
    return {
        "raw_text": new_raw,
        "target_json": tgt,
        "task_name": row.get("task_name", "recipient_extraction"),
        "category": row.get("category", "general") + "_trad",
        "missing_province_policy": "infer_from_geo_knowledge",
    }


def _mix_chars(text: str, rng: random.Random, prob: float) -> str:
    out: list[str] = []
    for ch in text:
        t_ch = to_traditional(ch, "s2t")
        if t_ch != ch and rng.random() < prob:
            out.append(t_ch)
        else:
            out.append(ch)
    return "".join(out)


def generate_hk_macau_tw_dual_script(rng: random.Random, name_pool: list[str], count: int = 4500) -> list[dict[str, Any]]:
    """Phase 2: HK/Macau/TW 55% pure trad + 35% pure simp + 10% mixed, with omitted-prefix & multiline."""
    rows: list[dict[str, Any]] = []
    for _ in range(count):
        region_pick = rng.random()
        script_pick = rng.random()
        script = "trad" if script_pick < 0.55 else ("simp" if script_pick < 0.90 else "mixed")
        variant = "s2hk" if rng.random() < 0.35 else "s2t"

        name_s = rng.choice(name_pool)

        if region_pick < 0.58:  # HK
            raw_phone, canon_phone = _hk_phone(rng)
            reg = rng.choice(list(HK_ALIAS.keys()))
            if rng.random() < 0.55:
                dist = rng.choice(HK_ALIAS[reg])
            else:
                dist = rng.choice(HK_OFFICIAL[reg])
            road = rng.choice(HK_ROADS)
            no = rng.randrange(1, 999)
            bld = rng.choice(HK_BUILDINGS)
            fl = rng.randrange(1, 45)
            rm = rng.choice(LETTERS)
            rstyle = rng.random()
            if rstyle < 0.35:
                detail_s = f"{road}{no}号{bld}{fl}楼{rm}室"
            elif rstyle < 0.65:
                detail_s = f"{road}{no}号{bld}{fl}楼{fl}{rng.randrange(1, 9):02d}室"
            elif rstyle < 0.85:
                detail_s = f"{road}{no}号{bld}{rng.choice('ABCD')}座{fl}楼{rm}室"
            else:
                detail_s = f"{road}{no}号{bld}{fl}楼"

            # 60% omit leading "香港" (e.g. 香港岛中环... / 九龙旺角... / 新界沙田区...)
            omit_prefix = rng.random() < 0.60
            prov_s = "香港特别行政区"
            city_s = reg
            dist_s = dist
            raw_prefix_s = f"{reg}{dist}" if omit_prefix else f"香港{reg}{dist}"
            street_s = ""
        elif region_pick < 0.78:  # Macau
            raw_phone, canon_phone = _mo_phone(rng)
            reg = rng.choice(list(MO_REGIONS.keys()))
            dist_s, roads = MO_REGIONS[reg]
            road = rng.choice(roads)
            no = rng.randrange(1, 600)
            bld = rng.choice(MO_BUILDINGS)
            fl = rng.randrange(1, 30)
            rm = rng.choice(LETTERS)
            detail_s = f"{road}{no}号{bld}{rng.randrange(1, 6)}座{fl}楼{rm}室"
            omit_prefix = rng.random() < 0.45
            prov_s = "澳门特别行政区"
            city_s = reg
            raw_prefix_s = f"{reg}{dist_s}" if omit_prefix else f"澳门{reg}{dist_s}"
            street_s = ""
        else:  # Taiwan
            raw_phone, canon_phone = _tw_phone(rng)
            city_s, dist_s, roads = rng.choice(TW_LOCS)
            road = rng.choice(roads)
            no = rng.randrange(1, 500)
            fl = rng.randrange(1, 25)
            detail_s = f"{road}{no}号{fl}楼" if rng.random() < 0.6 else f"{road}{rng.randrange(1, 150)}巷{rng.randrange(1, 30)}弄{no}号"
            prov_s = "台湾省"
            omit_prefix = rng.random() < 0.75
            raw_prefix_s = f"{city_s}{dist_s}" if omit_prefix else f"台湾省{city_s}{dist_s}"
            street_s = ""
            variant = "s2tw" if rng.random() < 0.5 else "s2t"

        if script == "trad":
            name = to_traditional(name_s, variant)
            prov = to_traditional(prov_s, variant)
            city = to_traditional(city_s, variant)
            dist_out = to_traditional(dist_s, variant)
            detail = to_traditional(detail_s, variant)
            addr_str = to_traditional(f"{raw_prefix_s}{detail_s}", variant)
            raw_text = _format_record(rng, name, raw_phone, addr_str, is_trad_label=True)
            cat = "hmt_pure_trad"
        elif script == "simp":
            name, prov, city, dist_out, detail = name_s, prov_s, city_s, dist_s, detail_s
            addr_str = f"{raw_prefix_s}{detail_s}"
            raw_text = _format_record(rng, name, raw_phone, addr_str, is_trad_label=False)
            cat = "hmt_pure_simp"
        else:
            # Mixed: e.g. trad name/labels or partial detail
            name = to_traditional(name_s, variant) if rng.random() < 0.5 else name_s
            p_trad = rng.random() < 0.5
            prov = to_traditional(prov_s, variant) if p_trad else prov_s
            city = to_traditional(city_s, variant) if p_trad else city_s
            dist_out = to_traditional(dist_s, variant) if p_trad else dist_s
            detail = _mix_chars(detail_s, rng, 0.45)
            raw_prefix = to_traditional(raw_prefix_s, variant) if p_trad else raw_prefix_s
            addr_str = f"{raw_prefix}{detail}"
            raw_text = _format_record(rng, name, raw_phone, addr_str, is_trad_label=(rng.random() < 0.5))
            cat = "hmt_mixed_script"

        tgt = {
            "recipient_name": name,
            "phone": canon_phone,
            "province": prov,
            "city": city,
            "district": dist_out,
            "street": street_s,
            "detail_address": detail,
        }
        if script == "trad" and check_orthography_gate(raw_text, tgt, "traditional"):
            continue
        if script == "simp" and check_orthography_gate(raw_text, tgt, "simplified"):
            continue
        rows.append({
            "raw_text": raw_text,
            "target_json": tgt,
            "task_name": "recipient_extraction",
            "category": cat,
            "missing_province_policy": "infer_from_geo_knowledge",
        })
    return rows


def generate_mixed_script_aug(rng: random.Random, source_rows: list[dict[str, Any]], count: int = 3800) -> list[dict[str, Any]]:
    """Phase 3: 4 real mixed-script patterns with exact char-by-char copy fidelity."""
    out: list[dict[str, Any]] = []
    candidates = [
        r for r in source_rows
        if r["target_json"].get("detail_address")
        and r["target_json"].get("recipient_name")
        and not find_unexpected_traditional(r["raw_text"])
        and r["target_json"]["detail_address"] in r["raw_text"]
        and r["target_json"]["recipient_name"] in r["raw_text"]
    ]
    rng.shuffle(candidates)
    for r in candidates:
        if len(out) >= count:
            break
        t = dict(r["target_json"])
        mode = len(out) % 4
        name_s = t["recipient_name"]
        prov_s = t["province"]
        city_s = t["city"]
        dist_s = t["district"]
        street_s = t["street"]
        detail_s = t["detail_address"]
        phone = t["phone"]

        if mode == 0:
            # Traditional labels + simplified address (or reverse)
            if rng.random() < 0.5:
                addr = f"{prov_s}{'' if city_s == prov_s else city_s}{dist_s}{street_s}{detail_s}"
                raw = _format_record(rng, name_s, phone, addr, is_trad_label=True)
                tgt = t
            else:
                name_t = to_traditional(name_s, "s2t")
                prov_t = to_traditional(prov_s, "s2t")
                city_t = to_traditional(city_s, "s2t")
                dist_t = to_traditional(dist_s, "s2t")
                street_t = to_traditional(street_s, "s2t")
                detail_t = to_traditional(detail_s, "s2t")
                addr = f"{prov_t}{'' if city_t == prov_t else city_t}{dist_t}{street_t}{detail_t}"
                raw = _format_record(rng, name_t, phone, addr, is_trad_label=False)
                tgt = {**t, "recipient_name": name_t, "province": prov_t, "city": city_t, "district": dist_t, "street": street_t, "detail_address": detail_t}
        elif mode == 1:
            # Traditional name + simplified address (or reverse)
            if rng.random() < 0.5:
                name_t = to_traditional(name_s, "s2t")
                addr = f"{prov_s}{'' if city_s == prov_s else city_s}{dist_s}{street_s}{detail_s}"
                raw = _format_record(rng, name_t, phone, addr, is_trad_label=False)
                tgt = {**t, "recipient_name": name_t}
            else:
                prov_t = to_traditional(prov_s, "s2t")
                city_t = to_traditional(city_s, "s2t")
                dist_t = to_traditional(dist_s, "s2t")
                street_t = to_traditional(street_s, "s2t")
                detail_t = to_traditional(detail_s, "s2t")
                addr = f"{prov_t}{'' if city_t == prov_t else city_t}{dist_t}{street_t}{detail_t}"
                raw = _format_record(rng, name_s, phone, addr, is_trad_label=True)
                tgt = {**t, "province": prov_t, "city": city_t, "district": dist_t, "street": street_t, "detail_address": detail_t}
        elif mode == 2:
            # Cross-level mixed script (prov/city trad + dist/detail simp, or reverse)
            if rng.random() < 0.5:
                prov_t = to_traditional(prov_s, "s2t")
                city_t = to_traditional(city_s, "s2t")
                addr = f"{prov_t}{'' if city_t == prov_t else city_t}{dist_s}{street_s}{detail_s}"
                raw = _format_record(rng, name_s, phone, addr, is_trad_label=False)
                tgt = {**t, "province": prov_t, "city": city_t}
            else:
                dist_t = to_traditional(dist_s, "s2t")
                detail_t = to_traditional(detail_s, "s2t")
                addr = f"{prov_s}{'' if city_s == prov_s else city_s}{dist_t}{street_s}{detail_t}"
                raw = _format_record(rng, name_s, phone, addr, is_trad_label=False)
                tgt = {**t, "district": dist_t, "detail_address": detail_t}
        else:
            # Intra-field 30%-60% char-level mixing in detail_address
            mixed_detail = _mix_chars(detail_s, rng, rng.uniform(0.30, 0.60))
            if mixed_detail == detail_s:
                continue
            addr = f"{prov_s}{'' if city_s == prov_s else city_s}{dist_s}{street_s}{mixed_detail}"
            raw = _format_record(rng, name_s, phone, addr, is_trad_label=(rng.random() < 0.5))
            tgt = {**t, "detail_address": mixed_detail}

        out.append({
            "raw_text": raw,
            "target_json": tgt,
            "task_name": "recipient_extraction",
            "category": f"mixed_script_m{mode}",
            "missing_province_policy": "infer_from_geo_knowledge",
        })
    return out


def generate_alphanum_bracket_contrastive(rng: random.Random, name_pool: list[str], count: int = 4500) -> list[dict[str, Any]]:
    """Phase 4: Positive (KEEP valid brackets/floors), Negative (DROP notes), and Composite pairs."""
    rows: list[dict[str, Any]] = []
    for i in range(count):
        is_hk = rng.random() < 0.62
        is_trad = rng.random() < (0.45 if is_hk else 0.25)
        name_s = rng.choice(name_pool)

        if is_hk:
            raw_phone, canon_phone = _hk_phone(rng)
            reg = rng.choice(list(HK_ALIAS.keys()))
            dist_s = rng.choice(HK_OFFICIAL[reg] if rng.random() < 0.55 else HK_ALIAS[reg])
            prov_s = "香港特别行政区"
            city_s = reg
            omit_prefix = rng.random() < 0.65
            raw_prefix_s = f"{reg}{dist_s}" if omit_prefix else f"香港{reg}{dist_s}"

            tpl = rng.randrange(7)
            no = rng.randrange(1, 300)
            rm = rng.choice(LETTERS)
            fl = rng.randrange(1, 35)
            if tpl == 0:
                village = rng.choice(HK_VILLAGES)
                sp = " " if rng.random() < 0.7 else ""
                gf = rng.choice(["(G/F)", "(1/F)", "(2/F)", "(UG/F)", "(LG/F)"])
                detail_s = f"{village}{no}号地下{sp}{gf}"
            elif tpl == 1:
                road = rng.choice(HK_ROADS)
                bld = rng.choice(HK_BUILDINGS)
                floor_tok = rng.choice([f"{fl}/F", "G/F", "UG/F", "LG/F", "M/F"])
                detail_s = f"{road}{no}号{bld} {floor_tok} Flat {rm}" if rng.random() < 0.5 else f"{road}{no}号{bld}{fl}楼 ({floor_tok}) {rm}室"
            elif tpl == 2:
                road = rng.choice(HK_ROADS)
                bld = rng.choice(HK_BUILDINGS)
                detail_s = f"{road}{no}号{bld} Unit {fl}0{rng.randrange(1, 9)}-{fl}0{rng.randrange(2, 9)}"
            elif tpl == 3:
                road = rng.choice(HK_ROADS)
                bld = rng.choice(HK_BUILDINGS)
                detail_s = f"{road}{no}号{bld} Shop G{rng.randrange(1, 40)}"
            elif tpl == 4:
                road = rng.choice(HK_ROADS)
                bld = rng.choice(HK_BUILDINGS)
                wing = rng.choice(["后座", "前座", "东翼", "西翼"])
                detail_s = f"{road}{no}号{bld}{wing}{fl}楼{rm}室"
            elif tpl == 5:
                village = rng.choice(HK_VILLAGES)
                detail_s = f"{village}{no}号{rng.choice(['地下', '一楼', '二楼'])}"
            else:
                road = rng.choice(HK_ROADS)
                bld = rng.choice(HK_BUILDINGS)
                detail_s = f"{road}{no}号{bld} Flat {rm}, {fl}/F"
        else:
            raw_phone, canon_phone = _cn_phone(rng)
            prov_s, city_s, dist_s, road = rng.choice(MAINLAND_COMM_LOCS)
            omit_prefix = rng.random() < 0.25 and prov_s != city_s
            raw_prefix_s = f"{city_s}{dist_s}" if omit_prefix else f"{prov_s}{'' if city_s == prov_s else city_s}{dist_s}"
            no = rng.randrange(1, 400)
            bld_no = rng.randrange(1, 25)
            unit_no = rng.randrange(1, 6)
            rm_no = f"{rng.randrange(1, 28):02d}{rng.randrange(1, 9):02d}"
            tpl = rng.randrange(4)
            if tpl == 0:
                detail_s = f"{road}{no}号B{rng.randrange(1, 3)}层{rng.choice(LETTERS)}-{rng.randrange(101, 499)}"
            elif tpl == 1:
                detail_s = f"{road}{no}号{bld_no}栋{unit_no}单元#{rng.randrange(1, 20):02d}-{rng.randrange(1, 30):02d}"
            elif tpl == 2:
                phase = rng.choice(["(一期)", "(二期)", "(三期)", "(东区)", "(西区)", "(南塔)", "(北座)"])
                detail_s = f"{road}{no}号{bld_no}号楼{phase}{rm_no}室"
            else:
                phase = rng.choice(["(东区)", "(西区)", "(南区)", "(二期)"])
                detail_s = f"{road}{no}号{rng.choice('ABC')}{rng.randrange(1, 5)}座{phase}{rng.randrange(101, 999)}{rng.choice('AB')}"

        if is_trad:
            name = to_traditional(name_s, "s2t")
            prov = to_traditional(prov_s, "s2t")
            city = to_traditional(city_s, "s2t")
            dist_out = to_traditional(dist_s, "s2t")
            detail = to_traditional(detail_s, "s2t")
            raw_prefix = to_traditional(raw_prefix_s, "s2t")
            note = rng.choice(DELIVERY_NOTES_TRAD)
        else:
            name, prov, city, dist_out, detail, raw_prefix = name_s, prov_s, city_s, dist_s, detail_s, raw_prefix_s
            note = rng.choice(DELIVERY_NOTES_SIMP)

        # Contrastive split: 50% pure positive (keep valid bracket), 25% negative (note only -> drop), 25% composite (keep valid + drop note)
        c_kind = i % 4
        if c_kind in (0, 1):
            addr_raw = f"{raw_prefix}{detail}"
            cat = "alphanum_bracket_pos"
        elif c_kind == 2:
            # Strip any valid paren from detail for pure negative contrast if present, then append delivery note
            clean_no_paren = re.sub(r"\s*\([^)]*\)", "", detail).strip()
            detail = clean_no_paren
            addr_raw = f"{raw_prefix}{detail}{note}"
            cat = "alphanum_bracket_neg_note"
        else:
            addr_raw = f"{raw_prefix}{detail}{note}"
            cat = "alphanum_bracket_composite"

        raw_text = _format_record(rng, name, raw_phone, addr_raw, is_trad_label=is_trad)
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
            "category": cat,
            "missing_province_policy": "infer_from_geo_knowledge",
        })
    return rows


def generate_spaced_unit_aug(rng: random.Random, source_rows: list[dict[str, Any]], count: int = 2500) -> list[dict[str, Any]]:
    """Spaced door/building/unit number augmentation in both simplified & traditional."""
    unit_pat = re.compile(r"(\d+)(号楼|號樓|号院|號院|号|號|栋|棟|幢|座|单元|單元|室|层|層|楼|樓|弄|巷)")
    road_pat = re.compile(r"([路街巷弄村镇鎮道])(\d+)")
    out: list[dict[str, Any]] = []
    pool = list(source_rows)
    rng.shuffle(pool)
    for r in pool:
        if len(out) >= count:
            break
        da = r["target_json"].get("detail_address", "")
        if da and da in r["raw_text"] and unit_pat.search(da):
            spaced = unit_pat.sub(lambda m: f" {m.group(1)} {m.group(2)} ", da)
            spaced = road_pat.sub(lambda m: f"{m.group(1)} {m.group(2)}", spaced)
            spaced = re.sub(r" {2,}", " ", spaced).strip()
            if spaced != da:
                nr = dict(r)
                nr["raw_text"] = r["raw_text"].replace(da, spaced, 1)
                nr["category"] = "spaced_unit_aug"
                out.append(nr)
    return out


def generate_glued_nosep_aug(rng: random.Random, source_rows: list[dict[str, Any]], count: int = 3000) -> list[dict[str, Any]]:
    """No-separator glued augmentation ({name}{phone}{addr}, {addr}{name}{phone}, {phone}{name}{addr}, etc.)
    covering mainland + HMT, simplified + traditional, with & without leading province."""
    out: list[dict[str, Any]] = []
    pool = [
        r for r in source_rows
        if r["target_json"].get("recipient_name")
        and r["target_json"].get("phone")
        and r["target_json"].get("detail_address")
        and "*" not in str(r["target_json"].get("phone", ""))
        and "*" not in str(r["target_json"].get("recipient_name", ""))
    ]
    rng.shuffle(pool)
    for r in pool:
        if len(out) >= count:
            break
        t = dict(r["target_json"])
        name = str(t["recipient_name"])
        phone = str(t["phone"])
        prov = str(t["province"])
        city = str(t["city"])
        dist = str(t["district"])
        street = str(t["street"])
        detail = str(t["detail_address"])

        # Reconstruct natural address string (sometimes omitting province when city is unambiguous)
        omit_prov = (rng.random() < 0.35) and bool(city) and (city != prov)
        if omit_prov:
            addr = f"{city}{dist}{street}{detail}"
        else:
            addr = f"{prov}{'' if city == prov else city}{dist}{street}{detail}"

        mode = len(out) % 5
        if mode in (0, 1):
            raw = f"{name}{phone}{addr}"
        elif mode == 2:
            raw = f"{addr}{name}{phone}"
        elif mode == 3:
            raw = f"{phone}{name}{addr}"
        else:
            raw = f"{name} {phone}{addr}" if rng.random() < 0.5 else f"{name}{phone} {addr}"

        out.append({
            "raw_text": raw,
            "target_json": t,
            "task_name": "recipient_extraction",
            "category": "glued_nosep_aug",
            "missing_province_policy": "infer_from_geo_knowledge",
        })
    return out


def _load_eval_texts(paths: list[Path]) -> set[str]:
    texts: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                t = str(row.get("raw_text") or row.get("text") or "").strip()
                if t:
                    texts.add(t)
    return texts


def main() -> None:
    rng = random.Random(SEED)

    eval_paths = [
        ROOT / "data/recipient_v2_preserve_fixed/blind_test.jsonl",
        ROOT / "data/eval_edge_cases/user_hard_cases.jsonl",
        ROOT / "data/eval_edge_cases/commercial_open_benchmark.jsonl",
        ROOT / "data/eval_geo_probe/geo_probe.jsonl",
        ROOT / "data/recipient_v2_omniformat/val.jsonl",
    ]
    forbidden_texts = _load_eval_texts(eval_paths)
    print(f"[INFO] Loaded {len(forbidden_texts)} forbidden eval texts for zero-leakage gate.")

    base_path = ROOT / "data/recipient_v2_consolidated/train.jsonl"
    base_rows = [json.loads(line) for line in base_path.open("r", encoding="utf-8") if line.strip()]
    print(f"[INFO] Loaded {len(base_rows)} base consolidated rows.")

    # Separate mandatory geo layers from general omniformat rows
    geo_cats = {
        "geo_county_city_boundary",
        "geo_province_infer",
        "geo_province_fidelity",
        "geo_short_abbrev",
    }
    geo_rows = [r for r in base_rows if r.get("category") in geo_cats]
    non_geo_rows = [r for r in base_rows if r.get("category") not in geo_cats]

    # Phase 2A: Convert ~18,000 mainland simplified rows into true full traditional (so mainland is ~70% simp / ~25% trad / ~5% mixed)
    rng.shuffle(non_geo_rows)
    kept_base: list[dict[str, Any]] = []
    trad_converted_count = 0
    target_trad_convert = 18000
    for r in non_geo_rows:
        prov = str(r["target_json"].get("province", ""))
        is_mainland = not any(k in prov for k in ("香港", "澳门", "澳門", "台湾", "台灣"))
        if (
            trad_converted_count < target_trad_convert
            and is_mainland
            and not find_unexpected_traditional(r["raw_text"])
        ):
            tr = _convert_row_full_trad(r, "s2t")
            if not check_orthography_gate(tr["raw_text"], tr["target_json"], "traditional"):
                kept_base.append(tr)
                trad_converted_count += 1
                continue
        kept_base.append(r)

    # Keep total base around 84,000 (all geo_rows + ~78,000 non_geo_rows) so final consolidated stays ~105k
    if len(kept_base) > 78000:
        kept_base = kept_base[:78000]

    # Phase 2B: Geo-exhaustive traditional mirror (~2,500 rows)
    geo_trad_mirrors: list[dict[str, Any]] = []
    geo_pool = list(geo_rows)
    rng.shuffle(geo_pool)
    for r in geo_pool:
        if len(geo_trad_mirrors) >= 2500:
            break
        tr = _convert_row_full_trad(r, "s2t")
        if not check_orthography_gate(tr["raw_text"], tr["target_json"], "traditional"):
            geo_trad_mirrors.append(tr)

    name_pool = sorted({
        str(r["target_json"].get("recipient_name", "")).strip()
        for r in base_rows
        if r["target_json"].get("recipient_name")
        and "*" not in str(r["target_json"]["recipient_name"])
        and not find_unexpected_traditional(str(r["target_json"]["recipient_name"]))
    })
    if not name_pool:
        name_pool = ["陈小明", "王美丽", "李志强", "张伟", "林志玲", "周杰伦", "赵敏", "欧阳娜娜"]

    # Phase 2C: HK/Macau/TW dual-script (4,500 rows)
    hmt_rows = generate_hk_macau_tw_dual_script(rng, name_pool, count=4500)

    # Phase 3: Mixed-script (3,800 rows)
    mixed_rows = generate_mixed_script_aug(rng, non_geo_rows, count=3800)

    # Phase 4: Alphanumeric / slash / valid bracket contrastive pairs (4,500 rows)
    alphanum_rows = generate_alphanum_bracket_contrastive(rng, name_pool, count=4500)

    # Spaced-unit augmentation (2,500 rows, covering both simp & trad from kept_base)
    spaced_rows = generate_spaced_unit_aug(rng, kept_base, count=2500)

    # Glued no-separator augmentation (3,000 rows, covering mainland + HMT, simp + trad)
    glued_rows = generate_glued_nosep_aug(rng, kept_base + hmt_rows, count=3000)

    all_rows = geo_rows + kept_base + geo_trad_mirrors + hmt_rows + mixed_rows + alphanum_rows + spaced_rows + glued_rows
    rng.shuffle(all_rows)

    # Deduplicate + Zero-leakage filter
    seen: set[str] = set()
    final_rows: list[dict[str, Any]] = []
    leaked_removed = 0
    dupes_removed = 0
    for r in all_rows:
        rt = str(r.get("raw_text") or "").strip()
        if not rt:
            continue
        if rt in forbidden_texts:
            leaked_removed += 1
            continue
        if rt in seen:
            dupes_removed += 1
            continue
        seen.add(rt)
        final_rows.append(r)

    out_dir = ROOT / "data/recipient_v2_consolidated_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "train.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Quick distribution audit
    trad_cnt = sum(1 for r in final_rows if find_unexpected_traditional(r["raw_text"]))
    gf_cnt = sum(1 for r in final_rows if "G/F" in r["raw_text"] or "/F" in r["raw_text"])
    manifest = {
        "created": "2026-12-16",
        "plan": "docs/V2_TRAD_HMT_ALPHANUM_PLAN_2026-12-16.md",
        "seed": SEED,
        "total": len(final_rows),
        "leaked_removed": leaked_removed,
        "dupes_removed": dupes_removed,
        "sources": {
            "geo_rows_simp": len(geo_rows),
            "base_mixed_pool": len(kept_base),
            "mainland_trad_converted": trad_converted_count,
            "geo_trad_mirrors": len(geo_trad_mirrors),
            "hmt_dual_script": len(hmt_rows),
            "mixed_script": len(mixed_rows),
            "alphanum_bracket_contrastive": len(alphanum_rows),
            "spaced_unit_aug": len(spaced_rows),
        },
        "audit": {
            "rows_with_traditional": trad_cnt,
            "traditional_ratio": round(trad_cnt / max(1, len(final_rows)), 4),
            "rows_with_slash_floor": gf_cnt,
        },
        "val": "data/recipient_v2_omniformat/val.jsonl",
        "blind_test": "data/recipient_v2_preserve_fixed/blind_test.jsonl",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
