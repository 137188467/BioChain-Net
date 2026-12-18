"""Clean legacy HK labels in v3_consolidated and build comprehensive HK augmentation dataset.

Strictly follows CONSTRAINTS.md:
- Dominant input script preservation (Simp -> Simp, Trad -> Trad; pure EN -> Simp).
- Hong Kong 3-region city (香港岛/九龙/新界) + statutory 18 districts (district).
- Sub-areas (旺角/红磡/葵芳/将军澳/西营盘/上水/东涌/鸭脷洲/九龙湾/赤柱/大角咀/启德 etc.)
  kept at the start of detail_address.
- >= 70% replay + mandatory geo_exhaustive layer + hard anti-leakage check against
  blind_test, user_hard_cases, and hk_real_probe.
"""

from __future__ import annotations

import json
import random
import string
from collections import Counter
from pathlib import Path
from typing import Any

from src.data.sft_dataset import check_blind_test_leakage
from src.data.trad_converter import to_traditional

ROOT = Path(__file__).resolve().parents[2]

# Statutory 18 districts of Hong Kong: (simp_region, simp_18_district)
STATUTORY_18: dict[str, tuple[str, str]] = {
    # 香港岛 (4)
    "中西区": ("香港岛", "中西区"),
    "湾仔区": ("香港岛", "湾仔区"),
    "东区": ("香港岛", "东区"),
    "南区": ("香港岛", "南区"),
    # 九龙 (5)
    "油尖旺区": ("九龙", "油尖旺区"),
    "深水埗区": ("九龙", "深水埗区"),
    "九龙城区": ("九龙", "九龙城区"),
    "黄大仙区": ("九龙", "黄大仙区"),
    "观塘区": ("九龙", "观塘区"),
    # 新界 (9)
    "葵青区": ("新界", "葵青区"),
    "荃湾区": ("新界", "荃湾区"),
    "屯门区": ("新界", "屯门区"),
    "元朗区": ("新界", "元朗区"),
    "北区": ("新界", "北区"),
    "大埔区": ("新界", "大埔区"),
    "沙田区": ("新界", "沙田区"),
    "西贡区": ("新界", "西贡区"),
    "离岛区": ("新界", "离岛区"),
}

# Comprehensive sub-area -> (simp_region, simp_18_district)
SUBAREA_TO_18: dict[str, tuple[str, str]] = {
    # 中西区
    "中环": ("香港岛", "中西区"),
    "上环": ("香港岛", "中西区"),
    "西环": ("香港岛", "中西区"),
    "西营盘": ("香港岛", "中西区"),
    "坚尼地城": ("香港岛", "中西区"),
    "金钟": ("香港岛", "中西区"),
    "半山区": ("香港岛", "中西区"),
    "山顶": ("香港岛", "中西区"),
    "石塘咀": ("香港岛", "中西区"),
    # 湾仔区
    "湾仔": ("香港岛", "湾仔区"),
    "铜锣湾": ("香港岛", "湾仔区"),
    "跑马地": ("香港岛", "湾仔区"),
    "大坑": ("香港岛", "湾仔区"),
    "天后": ("香港岛", "湾仔区"),
    # 东区
    "北角": ("香港岛", "东区"),
    "炮台山": ("香港岛", "东区"),
    "鲗鱼涌": ("香港岛", "东区"),
    "太古": ("香港岛", "东区"),
    "西湾河": ("香港岛", "东区"),
    "筲箕湾": ("香港岛", "东区"),
    "柴湾": ("香港岛", "东区"),
    "小西湾": ("香港岛", "东区"),
    "杏花邨": ("香港岛", "东区"),
    # 南区
    "香港仔": ("香港岛", "南区"),
    "鸭脷洲": ("香港岛", "南区"),
    "黄竹坑": ("香港岛", "南区"),
    "浅水湾": ("香港岛", "南区"),
    "赤柱": ("香港岛", "南区"),
    "薄扶林": ("香港岛", "南区"),
    "深水湾": ("香港岛", "南区"),
    # 油尖旺区
    "旺角": ("九龙", "油尖旺区"),
    "油麻地": ("九龙", "油尖旺区"),
    "尖沙咀": ("九龙", "油尖旺区"),
    "佐敦": ("九龙", "油尖旺区"),
    "太子": ("九龙", "油尖旺区"),
    "大角咀": ("九龙", "油尖旺区"),
    # 深水埗区
    "深水埗": ("九龙", "深水埗区"),
    "长沙湾": ("九龙", "深水埗区"),
    "荔枝角": ("九龙", "深水埗区"),
    "美孚": ("九龙", "深水埗区"),
    "石硖尾": ("九龙", "深水埗区"),
    "南昌": ("九龙", "深水埗区"),
    # 九龙城区
    "九龙城": ("九龙", "九龙城区"),
    "红磡": ("九龙", "九龙城区"),
    "土瓜湾": ("九龙", "九龙城区"),
    "何文田": ("九龙", "九龙城区"),
    "九龙塘": ("九龙", "九龙城区"),
    "启德": ("九龙", "九龙城区"),
    "马头围": ("九龙", "九龙城区"),
    "黄埔": ("九龙", "九龙城区"),
    # 黄大仙区
    "黄大仙": ("九龙", "黄大仙区"),
    "彩虹": ("九龙", "黄大仙区"),
    "钻石山": ("九龙", "黄大仙区"),
    "慈云山": ("九龙", "黄大仙区"),
    "新蒲岗": ("九龙", "黄大仙区"),
    "牛池湾": ("九龙", "黄大仙区"),
    "乐富": ("九龙", "黄大仙区"),
    # 观塘区
    "观塘": ("九龙", "观塘区"),
    "九龙湾": ("九龙", "观塘区"),
    "牛头角": ("九龙", "观塘区"),
    "蓝田": ("九龙", "观塘区"),
    "油塘": ("九龙", "观塘区"),
    "秀茂坪": ("九龙", "观塘区"),
    "顺利": ("九龙", "观塘区"),
    # 葵青区
    "葵涌": ("新界", "葵青区"),
    "葵芳": ("新界", "葵青区"),
    "青衣": ("新界", "葵青区"),
    "葵兴": ("新界", "葵青区"),
    # 荃湾区
    "荃湾": ("新界", "荃湾区"),
    "深井": ("新界", "荃湾区"),
    "马湾": ("新界", "荃湾区"),
    # 屯门区
    "屯门": ("新界", "屯门区"),
    "黄金海岸": ("新界", "屯门区"),
    # 元朗区
    "元朗": ("新界", "元朗区"),
    "天水围": ("新界", "元朗区"),
    "锦田": ("新界", "元朗区"),
    "屏山": ("新界", "元朗区"),
    "洪水桥": ("新界", "元朗区"),
    # 北区
    "上水": ("新界", "北区"),
    "粉岭": ("新界", "北区"),
    "打鼓岭": ("新界", "北区"),
    "沙头角": ("新界", "北区"),
    # 大埔区
    "大埔": ("新界", "大埔区"),
    "太和": ("新界", "大埔区"),
    "大埔墟": ("新界", "大埔区"),
    # 沙田区
    "沙田": ("新界", "沙田区"),
    "马鞍山": ("新界", "沙田区"),
    "大围": ("新界", "沙田区"),
    "火炭": ("新界", "沙田区"),
    "石门": ("新界", "沙田区"),
    # 西贡区
    "西贡": ("新界", "西贡区"),
    "将军澳": ("新界", "西贡区"),
    "宝琳": ("新界", "西贡区"),
    "坑口": ("新界", "西贡区"),
    "调景岭": ("新界", "西贡区"),
    "康城": ("新界", "西贡区"),
    "清水湾": ("新界", "西贡区"),
    # 离岛区
    "东涌": ("新界", "离岛区"),
    "大屿山": ("新界", "离岛区"),
    "长洲": ("新界", "离岛区"),
    "南丫岛": ("新界", "离岛区"),
    "愉景湾": ("新界", "离岛区"),
    "梅窝": ("新界", "离岛区"),
    "坪洲": ("新界", "离岛区"),
}

# Build Traditional lookup table for cleaning legacy samples
TRAD_TO_SIMP_SPECIAL: dict[str, str] = {
    "鰂魚涌": "鲗鱼涌",
    "炮臺山": "炮台山",
    "啓德": "启德",
    "啟德": "启德",
    "鴨脷洲": "鸭脷洲",
    "淺水灣": "浅水湾",
    "黃竹坑": "黄竹坑",
    "紅磡": "红磡",
    "土瓜灣": "土瓜湾",
    "九龍塘": "九龙塘",
    "九龍城": "九龙城",
    "九龍灣": "九龙湾",
    "馬頭圍": "马头围",
    "黃大仙": "黄大仙",
    "鑽石山": "钻石山",
    "慈雲山": "慈云山",
    "新蒲崗": "新蒲岗",
    "牛池灣": "牛池湾",
    "觀塘": "观塘",
    "牛頭角": "牛头角",
    "藍田": "蓝田",
    "長沙灣": "长沙湾",
    "石硤尾": "石硖尾",
    "灣仔": "湾仔",
    "銅鑼灣": "铜锣湾",
    "跑馬地": "跑马地",
    "上環": "上环",
    "中環": "中环",
    "西環": "西环",
    "西營盤": "西营盘",
    "堅尼地城": "坚尼地城",
    "金鐘": "金钟",
    "半山區": "半山区",
    "山頂": "山顶",
    "西灣河": "西湾河",
    "筲箕灣": "筲箕湾",
    "柴灣": "柴湾",
    "小西灣": "小西湾",
    "荃灣": "荃湾",
    "屯門": "屯门",
    "天水圍": "天水围",
    "錦田": "锦田",
    "粉嶺": "粉岭",
    "打鼓嶺": "打鼓岭",
    "馬鞍山": "马鞍山",
    "大圍": "大围",
    "西貢": "西贡",
    "將軍澳": "将军澳",
    "寶琳": "宝琳",
    "調景嶺": "调景岭",
    "東涌": "东涌",
    "大嶼山": "大屿山",
    "長洲": "长洲",
    "南丫島": "南丫岛",
    "愉景灣": "愉景湾",
    "梅窩": "梅窝",
}

ALL_HK_LOOKUP: dict[str, tuple[str, str, bool]] = {}
for k, (r, d) in STATUTORY_18.items():
    ALL_HK_LOOKUP[k] = (r, d, True)
    ALL_HK_LOOKUP[to_traditional(k, "s2t")] = (r, d, True)
for k, (r, d) in SUBAREA_TO_18.items():
    ALL_HK_LOOKUP[k] = (r, d, False)
    ALL_HK_LOOKUP[to_traditional(k, "s2t")] = (r, d, False)
for tk, sk in TRAD_TO_SIMP_SPECIAL.items():
    if sk in SUBAREA_TO_18:
        r, d = SUBAREA_TO_18[sk]
        ALL_HK_LOOKUP[tk] = (r, d, False)

REGION_EN: dict[str, str] = {
    "香港岛": "Hong Kong Island",
    "九龙": "Kowloon",
    "新界": "New Territories",
}


def _to_script(text: str, is_trad: bool) -> str:
    if not is_trad:
        return text
    out = to_traditional(text, "s2t")
    # Ensure HK-specific traditional characters
    out = out.replace("啟", "啟").replace("启", "啟").replace("鲗", "鰂").replace("涌", "涌")
    return out


def clean_hk_record(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a legacy HK training record to the locked 3-region + 18-district standard."""
    tj = dict(row["target_json"])
    prov = tj.get("province", "")
    if "香港" not in prov:
        return row

    is_trad = "特別" in prov or "區" in tj.get("district", "") or "號" in tj.get("detail_address", "") or "樓" in tj.get("detail_address", "")
    dist_raw = tj.get("district", "").strip()
    detail = tj.get("detail_address", "")
    raw_text = row.get("raw_text", "")

    info = ALL_HK_LOOKUP.get(dist_raw)
    if info is None:
        # Try scanning raw_text for any known district/subarea
        for key, val in ALL_HK_LOOKUP.items():
            if key and key in raw_text:
                info = val
                break

    if info is not None:
        simp_region, simp_18, is_statutory = info
        tj["province"] = _to_script("香港特别行政区", is_trad)
        tj["city"] = _to_script(simp_region, is_trad)
        tj["district"] = _to_script(simp_18, is_trad)
        # If old district was a sub-area (not statutory 18) and appeared in raw_text,
        # keep it at the start of detail_address unless already present
        if not is_statutory and dist_raw and dist_raw in raw_text:
            dist_in_script = _to_script(TRAD_TO_SIMP_SPECIAL.get(dist_raw, dist_raw), is_trad) if is_trad else TRAD_TO_SIMP_SPECIAL.get(dist_raw, dist_raw)
            # Avoid duplicating if district name without 区 equals subarea (e.g. 沙田 vs 沙田区, 观塘 vs 观塘区)
            if not detail.startswith(dist_raw) and not detail.startswith(dist_in_script):
                if dist_raw + "区" != tj["district"] and dist_raw + "區" != tj["district"]:
                    tj["detail_address"] = dist_raw + detail
    else:
        # Fallback: ensure city is valid if possible
        if tj.get("city") in ("香港特别行政区", "香港特別行政區", "香港"):
            tj["city"] = _to_script("九龙", is_trad)

    new_row = dict(row)
    new_row["target_json"] = tj
    return new_row


# ---------------------------------------------------------------------------
# Comprehensive HK Augmentation Generator (10 real-world failure modes)
# ---------------------------------------------------------------------------

_HK_SURNAMES = list("陈林黄张李王吴刘蔡周郑何郭罗梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤")
_HK_GIVEN = list("家豪志明俊杰伟强文辉建国子轩浩然宇轩思聪嘉诚天佑文博明轩展鹏宇航泽宇振宇浩宇美玲淑芬丽华秀英雅静嘉欣诗琪欣怡思敏芷若婉婷雪儿静雯心怡敏仪佩珊嘉敏咏琪凯琳慧敏宝仪定欣裕玲诗曼天华智霖润发德华天乐子华")
_EN_SURNAMES = ["Chan", "Wong", "Lee", "Cheung", "Lau", "Lam", "Ng", "Ho", "Kwok", "Leung", "Cheng", "Tse", "Tam", "Chow", "Ma", "Tang", "Yip", "Chu", "Fong", "Wu", "Lo", "Yeung", "Tsang", "Chiu", "Yuen", "So", "To", "Ko", "Poon", "Siu"]

_HK_ROADS = [
    "弥敦道", "皇后大道中", "皇后大道东", "轩尼诗道", "告士打道", "德辅道中", "德辅道西",
    "英皇道", "干诺道中", "亚皆老街", "上海街", "西洋菜南街", "广东道", "海防道", "加连威老道",
    "太子道西", "界限街", "窝打老道", "龙翔道", "观塘道", "伟业街", "开源道", "宏照道",
    "长沙湾道", "荔枝角道", "青山道", "青山公路", "兴芳路", "葵涌道", "打砖坪街", "和宜合道",
    "沙田正街", "大埔公路", "大涌桥路", "马鞍山路", "宝琳北路", "唐俊街", "欣景路", "环保大道",
    "龙琛路", "新丰路", "智昌路", "达东路", "美东街", "赤柱大街", "香港仔大道", "鸭脷洲大街",
    "协调道", "海庭道", "沐元街", "启祥道", "福荣街", "元州街", "元朗大马路", "屯门乡事会路",
    "示例街", "测试路", "海滨道", "鸿图道", "巧明街", "常悦道", "九龙城道", "马头围道",
]

_HK_ESTATES_ZH = [
    "太古城", "海怡半岛", "淘大花园", "美孚新邨", "杏花邨", "丽港城", "汇景花园", "黄埔花园",
    "新都城中心", "东港城", "将军澳中心", "日出康城", "沙田第一城", "新城市广场", "新都会广场",
    "旺角中心", "始创中心", "朗豪坊", "时代广场", "崇光百货", "太古广场", "合和中心", "中环中心",
    "置地广场", "信德中心", "上水广场", "东荟城名店倉", "黄大仙中心北馆", "奥海城", "德福广场",
    "创纪之城", "如心广场", "愉景新城", "屯门市广场", "形点", "赤柱广场", "维港峰", "华基工业大厦",
    "永安广场", "嘉湖山庄", "映湾园", "蓝湾半岛", "康怡花园", "君临天下", "凯旋门", "擎天半岛",
    "测试大厦", "宏基大厦", "金钟廊", "新世纪广场", "荷里活广场", "又一城", "海港城", "圆方",
]

_HK_EN_MALLS = [
    "IFC", "K11", "K11 MUSEA", "APM", "ELEMENTS", "YOHO MALL", "MOKO", "T.O.P", "iSQUARE",
    "MegaBox", "Festival Walk", "Harbour City", "Pacific Place", "Times Square", "Hysan Place",
    "V City", "Citywalk", "Metroplaza", "Langham Place", "THE ONE", "SOGO", "MIKIKI", "D2 Place",
    # Synthetic unseen-style uppercase/mixed English landmarks for open-vocab copy generalization
    "SKYLINE", "NEXUS", "VERVE", "AURA", "ORBIT", "NOVA", "PEAKONE", "STARBOX", "SUNBAY",
    "METROHUB", "CLOUD9", "LINKONE", "CoreZone", "ParkOne", "SeaView", "BayWalk", "EastPoint",
]

_NOTES_STRIP = [
    "工作日收", "周末勿派", "放保安室", "放前台", "派前电联", "下午送货", "请轻放", "本人签收",
]

_SUBAREA_LIST = list(SUBAREA_TO_18.items())
_STATUTORY_LIST = list(STATUTORY_18.items())


def _hk_phone(rng: random.Random) -> tuple[str, str]:
    """Return (raw_phone, canonical_8digit_phone)."""
    first = rng.choice(["5", "6", "9", "2", "3", "7"])
    if rng.random() < 0.03:
        canon = "00000000"
    else:
        canon = first + "".join(rng.choices("0123456789", k=7))
    fmt = rng.choices(
        ["plain", "dash", "space", "plus852_space", "plus852_dash", "852_noplus", "plus852_plain"],
        weights=[24, 18, 14, 16, 12, 12, 4],
        k=1,
    )[0]
    if fmt == "plain":
        raw = canon
    elif fmt == "dash":
        raw = f"{canon[:4]}-{canon[4:]}"
    elif fmt == "space":
        raw = f"{canon[:4]} {canon[4:]}"
    elif fmt == "plus852_space":
        raw = f"+852 {canon[:4]} {canon[4:]}"
    elif fmt == "plus852_dash":
        raw = f"+852-{canon}"
    elif fmt == "852_noplus":
        raw = f"852{canon}"
    else:
        raw = f"+852{canon}"
    return raw, canon


def _sample_hk_name(rng: random.Random, is_trad: bool) -> tuple[str, str]:
    """Return (zh_name, en_surname)."""
    sur = rng.choice(_HK_SURNAMES)
    en_sur = rng.choice(_EN_SURNAMES)
    style = rng.choices(["full3", "full2", "title"], weights=[55, 20, 25], k=1)[0]
    if style == "full3":
        name = sur + rng.choice(_HK_GIVEN) + rng.choice(_HK_GIVEN)
    elif style == "full2":
        name = sur + rng.choice(_HK_GIVEN)
    else:
        name = sur + rng.choice(["先生", "小姐", "生", "女士", "太"])
    return _to_script(name, is_trad), en_sur


def _sample_unit(rng: random.Random, is_trad: bool, rich_alphanum: bool = False) -> str:
    fl = rng.randint(1, 38)
    unit_letter = rng.choice("ABCDEFGHJKLMNPRST")
    shop_letter = rng.choice("FGNLSABM")
    room_num = f"{fl}{rng.randint(1, 25):02d}"
    if rich_alphanum:
        choice = rng.choices(["shop_alpha", "en_floor", "gf_shop", "alpha_room", "std_room"], weights=[28, 22, 18, 18, 14], k=1)[0]
    else:
        choice = rng.choices(["std_room", "shop_alpha", "en_floor", "gf_shop", "alpha_room"], weights=[45, 18, 14, 12, 11], k=1)[0]

    if choice == "shop_alpha":
        s = f"{fl}楼{shop_letter}{rng.randint(10, 499)}号铺" if rng.random() < 0.6 else f"{fl}楼{shop_letter}{rng.randint(10, 499)}铺"
    elif choice == "en_floor":
        s = f"{fl}/F {room_num}" if rng.random() < 0.65 else f"{fl}/F {unit_letter}室"
    elif choice == "gf_shop":
        s = f"地下{shop_letter}{rng.randint(1, 99)}号铺" if rng.random() < 0.7 else f"地下 (G/F)"
    elif choice == "alpha_room":
        s = f"{fl}楼{shop_letter}{rng.randint(101, 999)}室"
    else:
        s = f"{fl}楼{unit_letter}室" if rng.random() < 0.55 else f"{fl}楼{room_num}室"
    return _to_script(s, is_trad)


def _sample_road_num(rng: random.Random, is_trad: bool, allow_range: bool = True) -> str:
    road = _to_script(rng.choice(_HK_ROADS), is_trad)
    n1 = rng.randint(1, 380)
    if allow_range and rng.random() < 0.28:
        n2 = n1 + rng.choice([2, 4, 6, 8, 10])
        num_str = f"{n1}-{n2}号"
    else:
        num_str = f"{n1}号"
    return road + _to_script(num_str, is_trad)


def _random_en_landmark(rng: random.Random) -> str:
    """Generate high-entropy unpredictable English landmark tokens (ALLCAPS, CamelCase, Alphanum)
    so V3's 4-byte ASCII patch decoder learns pure open-vocab byte-copying rather than memorizing a closed list.
    """
    consonants = "bcdfghjklmnpqrstvwxyz"
    vowels = "aeiou"

    def _syl() -> str:
        return rng.choice(consonants) + rng.choice(vowels) + (rng.choice(consonants) if rng.random() < 0.6 else "")

    style = rng.choices(["allcaps", "camelcase", "titlecase", "alphanum", "fixed_real"], weights=[32, 30, 15, 13, 10], k=1)[0]
    if style == "fixed_real":
        return rng.choice(_HK_EN_MALLS)
    if style == "allcaps":
        n = rng.randint(4, 9)
        if rng.random() < 0.5:
            return "".join(rng.choices(string.ascii_uppercase, k=n))
        return (_syl() + _syl() + _syl())[:n].upper()
    if style == "camelcase":
        p1 = (_syl() + (rng.choice(consonants) if rng.random() < 0.5 else "")).capitalize()
        p2 = (_syl() + (rng.choice(consonants) if rng.random() < 0.5 else "")).capitalize()
        return p1 + p2
    if style == "titlecase":
        return (_syl() + _syl() + _syl())[: rng.randint(5, 9)].capitalize()
    # alphanum e.g. K11, D2 Place, T8 Hub, M20
    return rng.choice(string.ascii_uppercase) + str(rng.randint(1, 99)) + rng.choice(["", " Plaza", " Hub", " Tower", " Walk"])


def _sample_building(rng: random.Random, is_trad: bool, use_en_mall: bool = False) -> str:
    if use_en_mall or rng.random() < 0.30:
        mall = _random_en_landmark(rng)
        phase = rng.choice(["", " 1期", " 2期", " 二期"])
        return mall + _to_script(phase, is_trad).rstrip()
    bldg = _to_script(rng.choice(_HK_ESTATES_ZH), is_trad)
    phase = rng.choice(["", "1期", "2期", "一期", "二期", "A座", "B座"])
    return bldg + _to_script(phase, is_trad)


def generate_hk_aug_samples(seed: int = 20261217) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    samples: list[dict[str, Any]] = []

    def _add(raw_text: str, name: str, phone: str, simp_region: str, simp_18: str, detail: str, is_trad: bool, cat: str) -> None:
        samples.append({
            "raw_text": raw_text,
            "target_json": {
                "recipient_name": name,
                "phone": phone,
                "province": _to_script("香港特别行政区", is_trad),
                "city": _to_script(simp_region, is_trad),
                "district": _to_script(simp_18, is_trad),
                "street": "",
                "detail_address": detail,
            },
            "task_name": "recipient_extraction",
            "category": cat,
            "missing_province_policy": "infer_from_geo_knowledge",
        })

    # 1. No-prefix HK sub-area inference (2500)
    for _ in range(2500):
        is_trad = rng.random() < 0.72
        sub_s, (reg_s, d18_s) = rng.choice(_SUBAREA_LIST)
        sub = _to_script(sub_s, is_trad)
        name, _ = _sample_hk_name(rng, is_trad)
        raw_p, canon_p = _hk_phone(rng)
        road_num = _sample_road_num(rng, is_trad)
        bldg = _sample_building(rng, is_trad)
        unit = _sample_unit(rng, is_trad, rich_alphanum=True)
        detail = f"{sub}{road_num}{bldg}{unit}"
        tpl = rng.choice([
            f"{name} {raw_p} {sub}{road_num}{bldg} {unit}",
            f"{name}，{raw_p}，{sub}{road_num}{bldg}{unit}",
            f"{raw_p}，{sub}{road_num}{bldg}，{unit}；{name}",
            f"{sub}{road_num}{bldg}{unit}\n{name}收 {raw_p}",
            f"收件人：{name}，电话：{raw_p}，地址：{sub}{road_num}{bldg}{unit}",
        ])
        if is_trad:
            tpl = tpl.replace("电话：", "電話：")
        _add(tpl, name, canon_p, reg_s, d18_s, detail, is_trad, "hk_v3_no_prefix_subarea")

    # 2. Cantonese colloquial templates (1500)
    for _ in range(1500):
        is_trad = rng.random() < 0.85
        sub_s, (reg_s, d18_s) = rng.choice(_SUBAREA_LIST)
        sub = _to_script(sub_s, is_trad)
        reg = _to_script(reg_s, is_trad)
        d18 = _to_script(d18_s, is_trad)
        name, _ = _sample_hk_name(rng, is_trad)
        raw_p, canon_p = _hk_phone(rng)
        road_num = _sample_road_num(rng, is_trad)
        bldg = _sample_building(rng, is_trad)
        unit = _sample_unit(rng, is_trad)
        include_prefix = rng.random() < 0.5
        if include_prefix:
            addr_in = f"{reg}{d18}{sub}{road_num}{bldg}{unit}"
        else:
            addr_in = f"{sub}{road_num}{bldg}{unit}"
        detail = f"{sub}{road_num}{bldg}{unit}"
        tpl = rng.choice([
            f"幫我寄俾{name}，電話系 {raw_p}，地址係{addr_in}，唔該！",
            f"唔該寄俾{name} {raw_p} 地址係{addr_in} 謝謝",
            f"唔該幫我寄俾{name}，電話係{raw_p}，{addr_in}，唔該晒！",
            f"麻煩寄去{addr_in}，{name}收，電話{raw_p}，唔該",
            f"寄俾{name} {raw_p} 地址系{addr_in} 多謝",
        ])
        if not is_trad:
            tpl = tpl.replace("幫", "帮").replace("電話", "电话").replace("係", "系").replace("唔該", "唔该").replace("謝謝", "谢谢").replace("麻煩", "麻烦").replace("多謝", "多谢")
        _add(tpl, name, canon_p, reg_s, d18_s, detail, is_trad, "hk_v3_cantonese")

    # 3. Reverse-order EN-ZH mixed & ZH reverse + zip 999077 (1800)
    for _ in range(1200):
        is_trad = rng.random() < 0.80
        sub_s, (reg_s, d18_s) = rng.choice(_SUBAREA_LIST)
        sub = _to_script(sub_s, is_trad)
        d18 = _to_script(d18_s, is_trad)
        name, en_sur = _sample_hk_name(rng, is_trad)
        raw_p, canon_p = _hk_phone(rng)
        estate = _to_script(rng.choice(_HK_ESTATES_ZH), is_trad)
        fl = rng.randint(1, 35)
        blk = rng.randint(1, 12)
        flat = rng.choice("ABCDEFGH")
        en_reg = REGION_EN[reg_s]
        sal = rng.choice(["Mr.", "Miss", "Ms.", "Mrs."])
        name_part = rng.choice([
            f"收件: {sal} {en_sur} ({name})",
            f"{name} ({sal} {en_sur})",
            f"To: {name} ({sal} {en_sur})",
        ])
        with_dist = rng.random() < 0.5
        if with_dist:
            raw_text = f"{name_part}, Tel: {raw_p}, Flat {flat}, {fl}/F, Block {blk}, {estate}, {sub}, {d18}, {en_reg}"
        else:
            raw_text = f"{name_part}, Tel: {raw_p}, Flat {flat}, {fl}/F, Block {blk}, {estate}, {sub}, {en_reg}"
        detail = f"{sub}{estate}Block {blk} {fl}/F Flat {flat}"
        _add(raw_text, name, canon_p, reg_s, d18_s, detail, is_trad, "hk_v3_en_zh_reverse")

    for _ in range(600):
        is_trad = rng.random() < 0.40
        sub_s, (reg_s, d18_s) = rng.choice(_SUBAREA_LIST)
        sub = _to_script(sub_s, is_trad)
        reg = _to_script(reg_s, is_trad)
        name, _ = _sample_hk_name(rng, is_trad)
        raw_p, canon_p = _hk_phone(rng)
        road_num = _sample_road_num(rng, is_trad, allow_range=False)
        bldg = _to_script(rng.choice(_HK_ESTATES_ZH), is_trad)
        unit = _to_script(f"{rng.randint(1, 30)}楼{rng.choice('ABCDEFGH')}室", is_trad)
        zip_str = rng.choice([" 邮编999077", " 郵編999077", " 邮编:999077", ""])
        if is_trad:
            zip_str = zip_str.replace("邮编", "郵編")
        sep = rng.choice(["\t", "  ", " "])
        raw_text = f"{name}{sep}{raw_p}{sep}{unit} {bldg} {road_num} {sub} {reg}{zip_str}"
        detail = f"{sub}{road_num}{bldg}{unit}"
        _add(raw_text, name, canon_p, reg_s, d18_s, detail, is_trad, "hk_v3_zh_reverse_zip")

    # 4. Sender + Recipient dual-contact anti-bleed (1500)
    for _ in range(1500):
        is_trad = rng.random() < 0.75
        sub_s, (reg_s, d18_s) = rng.choice(_SUBAREA_LIST)
        sub = _to_script(sub_s, is_trad)
        reg = _to_script(reg_s, is_trad)
        d18 = _to_script(d18_s, is_trad)
        sender, _ = _sample_hk_name(rng, is_trad)
        s_raw_p, _ = _hk_phone(rng)
        name, _ = _sample_hk_name(rng, is_trad)
        raw_p, canon_p = _hk_phone(rng)
        road_num = _sample_road_num(rng, is_trad)
        use_en = rng.random() < 0.55
        bldg = _sample_building(rng, is_trad, use_en_mall=use_en)
        unit = _sample_unit(rng, is_trad, rich_alphanum=True)
        note = _to_script(rng.choice(_NOTES_STRIP), is_trad)
        note_wrap = rng.choice([f"（{note}）", f"({note})", ""])
        sep_bu = " " if (bldg and bldg[-1].isascii() and bldg[-1].isalnum()) else ""
        detail = f"{sub}{road_num}{bldg}{sep_bu}{unit}"
        addr_full = f"{reg}{d18}{sub}{road_num}{bldg}{sep_bu}{unit}"
        tpl = rng.choice([
            f"發貨：{sender} {s_raw_p}。收件：{name}，電話：{raw_p}，地址：{addr_full}{note_wrap}",
            f"{sender} {s_raw_p}。收件：{name}，電話：{raw_p}，地址：{addr_full}{note_wrap}",
            f"寄件：{sender} {s_raw_p}；收件人：{name}，電話：{raw_p}，地址：{addr_full}{note_wrap}",
            f"發件人：{sender}（{s_raw_p}） 收件人：{name} {raw_p} {addr_full}{note_wrap}",
        ])
        if not is_trad:
            tpl = tpl.replace("發貨", "发货").replace("發件", "发件").replace("電話", "电话")
        _add(tpl, name, canon_p, reg_s, d18_s, detail, is_trad, "hk_v3_dual_contact")

    # 5. High-entropy alphanumeric shop/floor/range & open-vocab random English mall copy (4000)
    for _ in range(4000):
        is_trad = rng.random() < 0.75
        sub_s, (reg_s, d18_s) = rng.choice(_SUBAREA_LIST)
        sub = _to_script(sub_s, is_trad)
        reg = _to_script(reg_s, is_trad)
        d18 = _to_script(d18_s, is_trad)
        name, _ = _sample_hk_name(rng, is_trad)
        raw_p, canon_p = _hk_phone(rng)
        road_num = _sample_road_num(rng, is_trad, allow_range=True)
        bldg = _sample_building(rng, is_trad, use_en_mall=True)
        unit = _sample_unit(rng, is_trad, rich_alphanum=True)
        sep_bu = " " if (bldg and bldg[-1].isascii() and bldg[-1].isalnum()) else ""
        detail = f"{sub}{road_num}{bldg}{sep_bu}{unit}"
        include_prefix = rng.random() < 0.55
        prefix = f"{reg}{d18}" if include_prefix else ""
        tpl = rng.choice([
            f"{prefix}{sub}{road_num}{bldg} {unit}\n{name}收 {raw_p}",
            f"{prefix}{sub}{road_num}{bldg}{sep_bu}{unit}\n{name}收 {raw_p}",
            f"{name} {raw_p} {prefix}{sub}{road_num}{bldg} {unit}",
            f"{name}/{raw_p}/{prefix}{sub}{road_num}{bldg}{sep_bu}{unit}",
            f"{name}{canon_p}{prefix}{sub}{road_num}{bldg}{sep_bu}{unit}",
        ])
        _add(tpl, name, canon_p, reg_s, d18_s, detail, is_trad, "hk_v3_alphanum_mall")

    # 6. SF Locker / pickup point code preservation (1000)
    for _ in range(1000):
        is_trad = rng.random() < 0.75
        sub_s, (reg_s, d18_s) = rng.choice(_SUBAREA_LIST)
        sub = _to_script(sub_s, is_trad)
        reg = _to_script(reg_s, is_trad)
        name, _ = _sample_hk_name(rng, is_trad)
        raw_p, canon_p = _hk_phone(rng)
        road_num = _sample_road_num(rng, is_trad, allow_range=False)
        bldg = _to_script(rng.choice(_HK_ESTATES_ZH), is_trad)
        fl = rng.randint(1, 6)
        code = f"H852{rng.choice(string.ascii_uppercase)}{rng.randint(100, 999)}{rng.choice(string.ascii_uppercase)}"
        locker_part = _to_script(f"{fl}楼顺丰智能柜 (柜机编号: {code})", is_trad)
        if rng.random() < 0.3:
            code2 = f"852{''.join(rng.choices(string.ascii_uppercase, k=2))}{rng.randint(100, 999)}"
            locker_part = _to_script(f"地下顺丰站 (点码: {code2})", is_trad)
        hk_prefix = _to_script("香港", is_trad) if rng.random() < 0.7 else ""
        detail = f"{sub}{road_num}{bldg}{locker_part}"
        raw_text = f"{name}，{raw_p}，{hk_prefix}{reg}{sub}{road_num}{bldg}{locker_part}"
        _add(raw_text, name, canon_p, reg_s, d18_s, detail, is_trad, "hk_v3_sf_locker")

    # 7. Pipe KV, Slash, Multiline, Phone-first, Glued (1800)
    for _ in range(900):
        is_trad = rng.random() < 0.75
        sub_s, (reg_s, d18_s) = rng.choice(_SUBAREA_LIST)
        sub = _to_script(sub_s, is_trad)
        reg = _to_script(reg_s, is_trad)
        d18 = _to_script(d18_s, is_trad)
        name, _ = _sample_hk_name(rng, is_trad)
        raw_p, canon_p = _hk_phone(rng)
        road_num = _sample_road_num(rng, is_trad, allow_range=False)
        bldg = _sample_building(rng, is_trad)
        unit = _sample_unit(rng, is_trad)
        detail = f"{road_num}{bldg}{unit}"
        k_rec = "收件人"
        k_tel = _to_script("电话", is_trad)
        k_reg = _to_script("地区", is_trad)
        k_dist = _to_script("行政区", is_trad)
        k_st = "街道"
        k_det = _to_script("详细", is_trad)
        raw_text = f"{k_rec}：{name} | {k_tel}：{raw_p} | {k_reg}：{reg} | {k_dist}：{d18} | {k_st}：{road_num} | {k_det}：{bldg}{unit}"
        _add(raw_text, name, canon_p, reg_s, d18_s, detail, is_trad, "hk_v3_pipe_kv")

    for _ in range(900):
        is_trad = rng.random() < 0.75
        sub_s, (reg_s, d18_s) = rng.choice(_SUBAREA_LIST)
        sub = _to_script(sub_s, is_trad)
        reg = _to_script(reg_s, is_trad)
        d18 = _to_script(d18_s, is_trad)
        d18_short = d18[:-1] if d18.endswith(("区", "區")) else d18
        name, _ = _sample_hk_name(rng, is_trad)
        raw_p, canon_p = _hk_phone(rng)
        road_num = _sample_road_num(rng, is_trad)
        bldg = _sample_building(rng, is_trad)
        unit = _sample_unit(rng, is_trad, rich_alphanum=True)
        # Comma subarea + glued short district (e.g. 新界西貢，將軍澳... or 九龍黃大仙...)
        if rng.random() < 0.5:
            raw_text = f"{name}，{raw_p}，{reg}{d18_short}，{sub}{road_num}，{bldg}{unit}"
            detail = f"{sub}{road_num}{bldg}{unit}"
        else:
            raw_text = f"{name}{canon_p}{reg}{d18_short}{road_num}{bldg}{unit}"
            detail = f"{road_num}{bldg}{unit}"
        _add(raw_text, name, canon_p, reg_s, d18_s, detail, is_trad, "hk_v3_comma_glued")

    return samples


def main() -> None:
    src_path = ROOT / "data" / "recipient_v3_consolidated" / "train.jsonl"
    geo_path = ROOT / "data" / "recipient_v2_geo_exhaustive" / "train_geo_aug_r2.jsonl"
    out_dir = ROOT / "data" / "recipient_v3_hk_fix"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "train.jsonl"

    assert geo_path.exists(), f"Mandatory geo_exhaustive layer missing: {geo_path}"

    rng = random.Random(20261217)

    # 1. Load & clean existing v3_consolidated
    hk_cleaned: list[dict[str, Any]] = []
    non_hk_rows: list[dict[str, Any]] = []
    with src_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if "香港" in row.get("target_json", {}).get("province", ""):
                hk_cleaned.append(clean_hk_record(row))
            else:
                non_hk_rows.append(row)

    # Verify 0 non-18-district or bad-city remaining in hk_cleaned
    all_18 = set(STATUTORY_18.keys()) | {to_traditional(k, "s2t") for k in STATUTORY_18}
    valid_cities = {"香港岛", "九龙", "新界", "香港島", "九龍"}
    bad_c = sum(1 for r in hk_cleaned if r["target_json"]["city"] not in valid_cities)
    bad_d = sum(1 for r in hk_cleaned if r["target_json"]["district"] not in all_18)
    print(f"Cleaned legacy HK rows: {len(hk_cleaned)} (remaining bad_city={bad_c}, bad_dist={bad_d})")

    # 2. Load mandatory geo_exhaustive layer
    geo_rows: list[dict[str, Any]] = []
    with geo_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                geo_rows.append(json.loads(line))
    print(f"Loaded geo_exhaustive rows: {len(geo_rows)}")

    # 3. Keep 100% of non_hk_rows (full replay, zero dilution -> replay ratio ~88%)
    replay_non_hk = list(non_hk_rows)

    # 4. Generate new comprehensive HK augmentation samples
    hk_aug = generate_hk_aug_samples(seed=20261218)
    print(f"Generated new HK aug rows: {len(hk_aug)}")

    combined = geo_rows + hk_cleaned + replay_non_hk + hk_aug
    # Deduplicate by raw_text
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for r in combined:
        t = str(r.get("raw_text") or r.get("text") or "")
        if t and t not in seen:
            seen.add(t)
            deduped.append(r)

    # Anti-leakage check against blind_test, hk_real_probe, and user_hard_cases
    eval_guards = [
        ROOT / "data" / "recipient_v2_preserve_fixed" / "blind_test.jsonl",
        ROOT / "data" / "eval_edge_cases" / "hk_real_probe.jsonl",
        ROOT / "data" / "eval_edge_cases" / "user_hard_cases.jsonl",
    ]
    leaked_indices: set[int] = set()
    cand_texts = [str(r.get("raw_text") or r.get("text") or "") for r in deduped]
    for gpath in eval_guards:
        leaks = check_blind_test_leakage(cand_texts, gpath, ngram_jaccard_threshold=0.75)
        if leaks:
            print(f"Filtered {len(leaks)} overlaps against {gpath.name}")
            for lk in leaks:
                leaked_indices.add(lk["index"])

    final_rows = [r for i, r in enumerate(deduped) if i not in leaked_indices]
    rng.shuffle(final_rows)

    with out_path.open("w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    replay_count = len(geo_rows) + len(hk_cleaned) + len(replay_non_hk)
    replay_ratio = replay_count / max(1, len(final_rows))
    cats = Counter(r.get("category", "unknown") for r in final_rows)
    manifest = {
        "created": "2026-12-17",
        "total": len(final_rows),
        "replay_ratio": round(replay_ratio, 4),
        "geo_exhaustive_rows": len(geo_rows),
        "hk_cleaned_legacy_rows": len(hk_cleaned),
        "non_hk_replay_rows": len(replay_non_hk),
        "hk_new_aug_rows": len(hk_aug),
        "leaked_removed": len(leaked_indices),
        "top_categories": cats.most_common(15),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(final_rows)} rows to {out_path} (replay_ratio={replay_ratio:.2%})")


if __name__ == "__main__":
    main()
