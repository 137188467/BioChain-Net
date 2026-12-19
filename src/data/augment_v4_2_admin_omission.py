"""Build V4.2 cross-region admin-omission augmentation pack on top of data/recipient_v4/train.jsonl.

Targets the systematic gaps discovered by analyzing omitted administrative suffixes/levels
across Mainland China, Hong Kong, Macau, and Taiwan in BOTH Simplified and Traditional Chinese:
  1. v42_tw_admin_omission       (2,000 rows): Taiwan missing 省/市/区/里/村 suffixes & levels,
     covering BOTH with `里/村` and without `里/村` (direct `路+巷+弄+号`), Simplified & Traditional (`s2tw`).
  2. v42_hk_admin_omission       (1,000 rows): Hong Kong missing 特别行政区/香港岛/九龙/新界/区 suffix/road,
     Simplified & Traditional (`s2hk`).
  3. v42_mo_admin_omission       (  800 rows): Macau missing 特别行政区/半岛/堂区 suffix/road,
     Simplified & Traditional (`s2t`).
  4. v42_mainland_admin_omission (3,000 rows): Mainland China missing 省/市/区/街道 suffixes & levels,
     covering BOTH with `里/村` and without `里/村` (direct `路+巷+弄+号`), Simplified & Traditional (`s2t`).

Idempotent: strips any prior `v42_*` rows before appending, enforces strict zero-leakage
against both `blind_test.jsonl` and `eval_user_mainland_10k.jsonl`, updates `manifest.json`,
and re-compresses `data/recipient_v4/train.jsonl.gz` for Colab GPU resume training.
"""

from __future__ import annotations

import gzip
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.data.build_omniformat_v2 import load_five_level_admin
from src.data.sft_dataset import canonicalize_target_dict, check_blind_test_leakage
from src.data.trad_converter import check_orthography_gate, to_traditional

TRAIN_PATH = Path("data/recipient_v4/train.jsonl")
TRAIN_GZ_PATH = Path("data/recipient_v4/train.jsonl.gz")
MANIFEST_PATH = Path("data/recipient_v4/manifest.json")
BLIND_PATH = Path("data/recipient_v2_preserve_fixed/blind_test.jsonl")
USER_EVAL_PATH = Path("data/eval_user_mainland_10k.jsonl")
ADMIN_DIR = Path("data/admin")
HMT_PATH = ADMIN_DIR / "hmt_divisions.json"

_SURNAMES = list(
    "陈林黄张李王吴刘蔡杨许郑谢郭洪邱曾廖赖徐周叶苏庄吕江何罗高萧潘简朱钟施沈彭范涂游"
    "赵钱冯褚卫蒋韩秦尤孔曹严华金魏陶姜戚邹喻柏水窦章云葛奚郎鲁韦昌马苗凤花方俞任袁"
    "柳鲍史唐费廉岑薛雷贺倪汤滕殷毕郝邬安常乐于时傅皮齐康伍余元顾孟平穆尹姚邵湛汪祁"
)
_GIVEN_NAMES = [
    "明远", "志强", "晓东", "文静", "丽娟", "建国", "振东", "俊峰", "晓敏", "明辉",
    "嘉豪", "静怡", "伟强", "淑芬", "海燕", "子轩", "雨桐", "浩然", "思涵", "佳琪",
    "冠廷", "佳桦", "祐诚", "诗婷", "柏翰", "郁雯", "承恩", "品妍", "宗霖", "宜蓁",
    "家铭", "雅筑", "宇轩", "欣怡", "伟哲", "子涵", "俊维", "亭妤", "冠宇", "千惠",
    "彦宏", "庭瑜", "柏均", "雅惠", "宗颖", "品萱", "承祐", "心瑜", "佩蓉", "韵如",
    "依林", "杰伦", "心凌", "学友", "德华", "奕迅", "惠妹", "若英", "光良", "力宏",
]
_TITLES = ["先生", "女士", "小姐", "老师", "经理"]

_PROVINCE_ABBR = {
    "北京市": "北京", "天津市": "天津", "上海市": "上海", "重庆市": "重庆",
    "河北省": "河北", "山西省": "山西", "辽宁省": "辽宁", "吉林省": "吉林",
    "黑龙江省": "黑龙江", "江苏省": "江苏", "浙江省": "浙江", "安徽省": "安徽",
    "福建省": "福建", "江西省": "江西", "山东省": "山东", "河南省": "河南",
    "湖北省": "湖北", "湖南省": "湖南", "广东省": "广东", "海南省": "海南",
    "四川省": "四川", "贵州省": "贵州", "云南省": "云南", "陕西省": "陕西",
    "甘肃省": "甘肃", "青海省": "青海",
    "内蒙古自治区": "内蒙古", "广西壮族自治区": "广西", "西藏自治区": "西藏",
    "宁夏回族自治区": "宁夏", "新疆维吾尔自治区": "新疆",
}

_TW_ROADS = [
    "中正路", "中山路", "民生路", "忠孝东路", "忠孝西路", "仁爱路", "信义路", "和平东路",
    "敦化南路", "复兴北路", "松江路", "南京东路", "建国北路", "博爱三路", "博爱二路",
    "自由二路", "华夏路", "明诚三路", "崇德路", "巨蛋路", "一心二路", "三多三路",
    "文心路", "公益路", "青海路", "市政路", "逢甲路", "美村路", "西门路", "林森路",
    "光复路", "中华路", "成功路", "北新路", "板新路", "县民大道", "复兴路", "经国路",
    "慈云路", "神农路", "更生路", "大同路", "环北路", "新泰路", "幸福路", "思源路",
]
_TW_SECTIONS = ["", "", "", "一段", "二段", "三段", "四段", "五段"]
_TW_LI = [
    "福山里", "新庄里", "文化里", "和平里", "忠孝里", "仁爱里", "中正里", "光明里",
    "成功里", "复兴里", "民生里", "建国里", "大安里", "中山里", "永康里", "幸福里",
    "长兴里", "新南里", "东兴里", "西门里", "北门里", "南门里", "明德里", "正心里",
]
_TW_CUN = [
    "中山村", "和平村", "新光村", "大兴村", "永安村", "成功村", "复兴村", "光明村",
    "福兴村", "中正村", "仁爱村", "文化村",
]
_TW_POSTCODES = {
    "台北市": "106", "新北市": "220", "桃园市": "330", "台中市": "407",
    "台南市": "700", "高雄市": "813", "基隆市": "200", "新竹市": "300",
    "嘉义市": "600", "新竹县": "302", "苗栗县": "360", "彰化县": "500",
    "南投县": "540", "云林县": "640", "嘉义县": "612", "屏东县": "900",
    "宜兰县": "260", "花莲县": "970", "台东县": "950", "澎湖县": "880",
    "金门县": "893", "连江县": "209",
}

_HK_ROADS = [
    "弥敦道", "皇后大道中", "德辅道中", "干诺道中", "轩尼诗道", "告士打道", "英皇道",
    "渣华道", "亚皆老街", "上海街", "广东道", "漆咸道南", "旺角道", "荔枝角道",
    "青山道", "太子道西", "马头围道", "观塘道", "巧明街", "宏照道", "源禾路",
    "大涌桥路", "沙咀道", "青山公路", "葵涌道", "屯门乡事会路", "大棠路", "宝乡街",
]
_HK_BLDGS = ["商业中心", "工业大厦", "大厦", "广场", "中心", "花园", "新邨"]
_HK_ESTATES = ["海港城", "太古城", "美孚新邨", "杏花邨", "置富花园", "嘉湖山庄", "丽港城", "德福花园", "第一城"]

_MO_BLDGS = ["商业中心", "大厦", "花园", "广场", "工业大厦", "豪庭", "新邨"]
_MO_ESTATES = ["寰宇天下", "濠景花园", "海天居", "君悦湾", "海上居", "金峰南岸", "星玥", "泉亮花园"]

_ML_ROADS = [
    "中山路", "建设路", "解放路", "人民大道", "科技园南路", "和平路", "新华路", "文化路",
    "复兴路", "滨海大道", "长江路", "黄河路", "芙蓉中路", "天府大道", "南京西路",
    "前进西路", "工人北路", "宝安大道", "曹杨路", "荣华中路", "建新南路", "华强北路",
    "光谷大道", "学院路", "迎宾大道", "青年路", "振兴路", "兴业路", "文三路", "延安路",
]
_ML_LI = [
    "幸福里", "和平里", "光明里", "建国里", "团结里", "新风里", "安康里", "福田里",
    "长寿里", "永安里", "兴隆里", "顺义里", "文昌里", "德胜里", "崇文里", "东升里",
]
_ML_CUN = [
    "红星村", "幸福村", "和平村", "新民村", "光明村", "团结村", "前进村", "曙光村",
    "新建村", "胜利村", "朝阳村", "东湖村", "西山村", "南坡村", "北园村", "兴旺村",
]
_ML_BLDGS = [
    "国贸写字楼", "恒隆广场", "万象汇", "万达广场", "时代广场", "国际中心", "科技大厦",
    "金融中心", "创业大厦", "软件园", "锦绣花园", "御景湾", "翡翠城", "悦府",
]

_MAINLAND_PRIORITY_DISTRICTS = [
    ("北京市", "北京市", "海淀区"), ("北京市", "北京市", "朝阳区"), ("北京市", "北京市", "西城区"),
    ("北京市", "北京市", "东城区"), ("北京市", "北京市", "丰台区"), ("北京市", "北京市", "通州区"),
    ("上海市", "上海市", "浦东新区"), ("上海市", "上海市", "静安区"), ("上海市", "上海市", "徐汇区"),
    ("上海市", "上海市", "闵行区"), ("上海市", "上海市", "长宁区"), ("上海市", "上海市", "黄浦区"),
    ("天津市", "天津市", "南开区"), ("天津市", "天津市", "滨海新区"), ("天津市", "天津市", "河西区"),
    ("重庆市", "重庆市", "渝北区"), ("重庆市", "重庆市", "渝中区"), ("重庆市", "重庆市", "沙坪坝区"),
    ("广东省", "深圳市", "南山区"), ("广东省", "深圳市", "福田区"), ("广东省", "深圳市", "宝安区"),
    ("广东省", "深圳市", "龙华区"), ("广东省", "深圳市", "龙岗区"), ("广东省", "深圳市", "罗湖区"),
    ("广东省", "广州市", "天河区"), ("广东省", "广州市", "越秀区"), ("广东省", "广州市", "海珠区"),
    ("广东省", "广州市", "番禺区"), ("广东省", "佛山市", "顺德区"), ("广东省", "佛山市", "南海区"),
    ("浙江省", "杭州市", "西湖区"), ("浙江省", "杭州市", "余杭区"), ("浙江省", "杭州市", "滨江区"),
    ("浙江省", "宁波市", "鄞州区"), ("浙江省", "金华市", "义乌市"), ("浙江省", "温州市", "鹿城区"),
    ("江苏省", "苏州市", "姑苏区"), ("江苏省", "苏州市", "昆山市"), ("江苏省", "苏州市", "吴江区"),
    ("江苏省", "南京市", "玄武区"), ("江苏省", "南京市", "建邺区"), ("江苏省", "无锡市", "滨湖区"),
    ("四川省", "成都市", "武侯区"), ("四川省", "成都市", "锦江区"), ("四川省", "成都市", "高新区"),
    ("湖北省", "武汉市", "武昌区"), ("湖北省", "武汉市", "洪山区"), ("湖北省", "武汉市", "江汉区"),
    ("湖南省", "长沙市", "岳麓区"), ("湖南省", "长沙市", "雨花区"), ("湖南省", "长沙市", "开福区"),
    ("福建省", "厦门市", "思明区"), ("福建省", "福州市", "鼓楼区"), ("福建省", "泉州市", "晋江市"),
    ("山东省", "青岛市", "市南区"), ("山东省", "济南市", "历下区"), ("河南省", "郑州市", "金水区"),
    ("陕西省", "西安市", "雁塔区"), ("陕西省", "西安市", "碑林区"), ("辽宁省", "沈阳市", "和平区"),
    ("云南省", "昆明市", "五华区"), ("贵州省", "贵阳市", "南明区"), ("广西壮族自治区", "南宁市", "青秀区"),
]


def _rand_name(rng: random.Random) -> str:
    sur = rng.choice(_SURNAMES)
    if rng.random() < 0.18:
        return sur + rng.choice(_TITLES)
    return sur + rng.choice(_GIVEN_NAMES)


def _rand_tw_phone(rng: random.Random) -> tuple[str, str]:
    p = f"09{rng.randint(10, 99)}{rng.randint(100, 999)}{rng.randint(100, 999)}"
    style = rng.random()
    if style < 0.45:
        return p, p
    if style < 0.78:
        return f"{p[:4]}-{p[4:7]}-{p[7:]}", p
    if style < 0.90:
        return f"{p[:4]} {p[4:7]} {p[7:]}", p
    return f"+886 {p[1:4]} {p[4:7]} {p[7:]}", p


def _rand_hk_phone(rng: random.Random) -> tuple[str, str]:
    p = f"{rng.choice([5, 6, 9])}{rng.randint(100, 999)}{rng.randint(1000, 9999)}"
    style = rng.random()
    if style < 0.45:
        return p, p
    if style < 0.75:
        return f"{p[:4]} {p[4:]}", p
    return f"+852 {p[:4]} {p[4:]}", p


def _rand_mo_phone(rng: random.Random) -> tuple[str, str]:
    p = f"6{rng.randint(200, 899)}{rng.randint(1000, 9999)}"
    style = rng.random()
    if style < 0.45:
        return p, p
    if style < 0.75:
        return f"{p[:4]} {p[4:]}", p
    return f"+853 {p[:4]} {p[4:]}", p


def _rand_ml_phone(rng: random.Random) -> tuple[str, str]:
    p = rng.choice(["13", "14", "15", "16", "17", "18", "19"]) + "".join(str(rng.randint(0, 9)) for _ in range(9))
    style = rng.random()
    if style < 0.60:
        return p, p
    if style < 0.80:
        return f"{p[:3]}-{p[3:7]}-{p[7:]}", p
    if style < 0.92:
        return f"{p[:3]} {p[3:7]} {p[7:]}", p
    return f"+86 {p}", p


def _strip_city_suffix(city: str) -> str:
    if len(city) >= 3 and city.endswith(("市", "县", "州", "盟")):
        return city[:-1]
    return city


def _strip_dist_suffix(dist: str) -> str:
    if len(dist) >= 3 and dist.endswith(("新区",)):
        return dist[:-2]
    if len(dist) >= 3 and dist.endswith(("堂区",)):
        return dist[:-2]
    if len(dist) >= 3 and dist.endswith(("区", "县", "市", "镇", "乡")):
        return dist[:-1]
    return dist


def _strip_street_suffix(street: str) -> str:
    if len(street) >= 4 and street.endswith(("街道",)):
        return street[:-2]
    if len(street) >= 3 and street.endswith(("镇", "乡")):
        return street[:-1]
    return street


def _format_raw(rng: random.Random, name: str, raw_phone: str, raw_addr: str, trad: bool = False) -> str:
    pat = rng.randint(0, 6)
    if pat == 0:
        return f"{name} {raw_phone} {raw_addr}"
    if pat == 1:
        return f"{name}, {raw_phone}, {raw_addr}"
    if pat == 2:
        return f"{name}，{raw_phone}，{raw_addr}"
    if pat == 3:
        lbl = ("收貨人", "電話", "地址") if trad else ("收货人", "电话", "地址")
        return f"{lbl[0]}：{name}，{lbl[1]}：{raw_phone}，{lbl[2]}：{raw_addr}"
    if pat == 4:
        lbl = ("收件人", "手機", "收貨地址") if trad else ("收件人", "手机", "收货地址")
        return f"{lbl[0]}：{name}\n{lbl[1]}：{raw_phone}\n{lbl[2]}：{raw_addr}"
    if pat == 5:
        return f"{raw_addr} {name} {raw_phone}"
    return f"{raw_phone} {name} {raw_addr}"


def _make_row(raw_text: str, target: dict[str, str], category: str) -> dict[str, Any]:
    return {
        "raw_text": raw_text,
        "target_json": canonicalize_target_dict(target),
        "task_name": "recipient_extraction",
        "category": category,
        "missing_province_policy": "infer_from_geo_knowledge",
    }


def _build_lane_alley_detail(rng: random.Random, road: str, include_floor: bool = True) -> str:
    num = rng.randint(1, 680)
    lane_style = rng.random()
    if lane_style < 0.45:
        detail = f"{road}{rng.randint(1, 320)}巷{rng.randint(1, 45)}弄{num}号"
    elif lane_style < 0.72:
        detail = f"{road}{rng.randint(1, 320)}巷{num}号"
    else:
        detail = f"{road}{num}号"
    if include_floor and rng.random() < 0.58:
        fl = rng.random()
        if fl < 0.40:
            detail += f"{rng.randint(1, 20)}楼"
        elif fl < 0.65:
            detail += f"{rng.randint(1, 20)}楼之{rng.randint(1, 8)}"
        elif fl < 0.85:
            detail += f"{rng.randint(1, 18)}F-{rng.randint(1, 6)}"
        else:
            detail += f"{rng.randint(1, 18)}楼{rng.randint(1, 8):02d}室"
    return detail


def _gen_tw_rows(rng: random.Random, hmt: dict[str, Any], target_n: int) -> list[dict[str, Any]]:
    tw_cities: dict[str, list[str]] = hmt["taiwan"]["cities"]
    city_items = list(tw_cities.items())
    # Give extra weight to the 6 special municipalities (especially 高雄市/台北市)
    weighted_cities = (
        city_items
        + [(c, tw_cities[c]) for c in ["高雄市", "台北市", "新北市", "台中市", "台南市", "桃园市"]] * 2
    )
    rows: list[dict[str, Any]] = []
    for i in range(target_n):
        use_trad = (i % 2 == 1)
        city, dists = rng.choice(weighted_cities)
        dist = rng.choice(dists)
        prov = "台湾省"
        road = rng.choice(_TW_ROADS) + (rng.choice(_TW_SECTIONS) if rng.random() < 0.55 else "")
        # Cover BOTH with 里/村 (50%) and without 里/村 (50%, direct road+巷+弄+号)
        has_li_cun = (rng.random() < 0.50)
        if has_li_cun:
            street = rng.choice(_TW_LI if rng.random() < 0.80 else _TW_CUN)
        else:
            street = ""
        detail = _build_lane_alley_detail(rng, road, include_floor=True)
        # Ensure strong coverage of explicit 巷+弄+号 when no 里/村
        if not has_li_cun and "弄" not in detail and rng.random() < 0.55:
            detail = f"{road}{rng.randint(1, 320)}巷{rng.randint(1, 45)}弄{rng.randint(1, 120)}号"
            if rng.random() < 0.40:
                detail += f"{rng.randint(1, 15)}楼"

        city_abbr = _strip_city_suffix(city)
        dist_abbr = _strip_dist_suffix(dist)
        pc = _TW_POSTCODES.get(city, "")

        # Diverse omission modes covering 省, 市, 区, 街道(里/村)
        mode = rng.random()
        if mode < 0.28:
            # 台湾 + 高雄 + 左营区 + (里/村 or empty) + detail  (core reported bug!)
            raw_addr = f"台湾{city_abbr}{dist}{street}{detail}"
        elif mode < 0.44:
            # 台湾 + 高雄 + 左营 + (里/村 or empty) + detail  (missing 省, 市, 区 suffixes!)
            raw_addr = f"台湾{city_abbr}{dist_abbr}{street}{detail}"
        elif mode < 0.58:
            # 高雄 + 左营区 + (里/村 or empty) + detail  (missing 省 completely, missing 市 suffix!)
            raw_addr = f"{city_abbr}{dist}{street}{detail}"
        elif mode < 0.70:
            # 台湾省 + 高雄 + 左营区 + (里/村 or empty) + detail
            raw_addr = f"台湾省{city_abbr}{dist}{street}{detail}"
        elif mode < 0.82:
            # 台湾 + 高雄市 + 左营区/左营 + (里/村 or empty) + detail
            raw_addr = f"台湾{city}{dist if rng.random() < 0.6 else dist_abbr}{street}{detail}"
        elif mode < 0.91:
            # 高雄市 + 左营 + (里/村 or empty) + detail (missing 省 & 区 suffix)
            raw_addr = f"{city}{dist_abbr}{street}{detail}"
        else:
            # Missing 区 completely: 台湾 + 高雄(市) + (里/村 or empty) + detail
            raw_dist_target = ""
            raw_addr = f"{'台湾' if rng.random() < 0.7 else '台湾省'}{city_abbr if rng.random() < 0.6 else city}{street}{detail}"
            dist = raw_dist_target

        # Optional leading 3-digit Taiwan postcode
        if pc and rng.random() < 0.22:
            raw_addr = f"{pc} {raw_addr}"

        name = _rand_name(rng)
        raw_phone, norm_phone = _rand_tw_phone(rng)
        raw_text = _format_raw(rng, name, raw_phone, raw_addr, trad=False)
        tgt = {
            "recipient_name": name,
            "phone": norm_phone,
            "province": prov,
            "city": city,
            "district": dist,
            "street": street,
            "detail_address": detail,
        }
        if use_trad:
            raw_text = to_traditional(raw_text, "s2tw")
            tgt = {k: (to_traditional(v, "s2tw") if k != "phone" else v) for k, v in tgt.items()}
            # OpenCC s2tw incorrectly converts administrative 里 -> 裡; fix it back for street/address
            if street.endswith("里"):
                trad_street_fixed = to_traditional(street[:-1], "s2tw") + "里"
                raw_text = raw_text.replace(to_traditional(street, "s2tw"), trad_street_fixed)
                tgt["street"] = trad_street_fixed
            # Sometimes use 台 instead of 臺 in raw input (very common in TW real input)
            if rng.random() < 0.45:
                raw_text = raw_text.replace("臺灣", "台灣").replace("臺北", "台北").replace("臺中", "台中").replace("臺南", "台南").replace("臺東", "台東")
                tgt["province"] = tgt["province"].replace("臺灣", "台灣")
                tgt["city"] = tgt["city"].replace("臺", "台")
        rows.append(_make_row(raw_text, tgt, "v42_tw_admin_omission"))
    return rows


def _gen_hk_rows(rng: random.Random, hmt: dict[str, Any], target_n: int) -> list[dict[str, Any]]:
    regions = hmt["hong_kong"]["regions"]
    # Build mapping from region -> list of (official_dist, alias_list)
    entries: list[tuple[str, str, list[str]]] = []
    for reg, info in regions.items():
        dists = info["official_districts"]
        aliases = info["aliases"]
        for d in dists:
            entries.append((reg, d, aliases))

    rows: list[dict[str, Any]] = []
    for i in range(target_n):
        use_trad = (i % 2 == 1)
        reg, dist, aliases = rng.choice(entries)
        road = rng.choice(_HK_ROADS)
        num = rng.randint(1, 520)
        bldg = f"{rng.choice(['恒生', '嘉华', '永利', '新鸿基', '金门', '海景', '美华', '时代'])}{rng.choice(_HK_BLDGS)}"
        unit = f"{rng.randint(1, 30)}楼{rng.randint(101, 2812)}室" if rng.random() < 0.6 else f"{rng.choice(['A','B','C'])}座{rng.randint(2,25)}楼{rng.choice(['A','B','C','D'])}室"
        omit_road = (rng.random() < 0.20)
        if omit_road:
            detail = f"{rng.choice(_HK_ESTATES)}{unit}"
        else:
            detail = f"{road}{num}号{bldg}{unit}"

        dist_abbr = _strip_dist_suffix(dist)
        alias = rng.choice(aliases)
        prov = "香港特别行政区"
        mode = rng.random()
        if mode < 0.28:
            # Omit 特别行政区 & region, omit 区 suffix: 香港 + 油尖旺 + detail
            raw_addr = f"香港{dist_abbr}{detail}"
        elif mode < 0.52:
            # Omit 香港 & region, keep/omit 区 suffix: 沙田(区) + detail
            raw_addr = f"{dist if rng.random() < 0.4 else dist_abbr}{detail}"
        elif mode < 0.75:
            # Omit region, keep 特别行政区 or 香港 + official dist: 香港沙田区 + detail
            raw_addr = f"{'香港' if rng.random() < 0.7 else '香港特别行政区'}{dist}{detail}"
        else:
            # Omit province & region & official dist, use alias (e.g. 旺角/铜锣湾/中环) -> omit dist in target only when alias isn't matched
            raw_addr = f"{'香港' if rng.random() < 0.5 else ''}{reg if rng.random() < 0.35 else ''}{alias}{detail}"
            dist = ""
            detail = f"{alias}{detail}"

        name = _rand_name(rng)
        raw_phone, norm_phone = _rand_hk_phone(rng)
        raw_text = _format_raw(rng, name, raw_phone, raw_addr, trad=False)
        tgt = {
            "recipient_name": name,
            "phone": norm_phone,
            "province": prov,
            "city": reg,
            "district": dist,
            "street": "",
            "detail_address": detail,
        }
        if use_trad:
            raw_text = to_traditional(raw_text, "s2hk")
            tgt = {k: (to_traditional(v, "s2hk") if k != "phone" else v) for k, v in tgt.items()}
        rows.append(_make_row(raw_text, tgt, "v42_hk_admin_omission"))
    return rows


def _gen_mo_rows(rng: random.Random, hmt: dict[str, Any], target_n: int) -> list[dict[str, Any]]:
    regions = hmt["macau"]["regions"]
    reg_items = list(regions.items())
    rows: list[dict[str, Any]] = []
    for i in range(target_n):
        use_trad = (i % 2 == 1)
        reg, info = rng.choice(reg_items)
        parishes = info["official_parishes"]
        parish = rng.choice(parishes) if (parishes and rng.random() < 0.60) else info["omit_parish_gold"]
        road = rng.choice(info["roads"])
        num = rng.randint(10, 480)
        bldg = f"{rng.choice(['濠江', '永安', '利盈', '南晖', '中华', '通利', '广福'])}{rng.choice(_MO_BLDGS)}"
        unit = f"{rng.randint(2, 22)}楼{rng.choice(['A座', 'B室', 'C座', 'D室'])}"
        omit_road = (rng.random() < 0.18)
        if omit_road:
            detail = f"{rng.choice(_MO_ESTATES)}{unit}"
        else:
            detail = f"{road}{num}号{bldg}{unit}"

        prov = "澳门特别行政区"
        reg_abbr = "澳门" if reg == "澳门半岛" else reg
        parish_abbr = _strip_dist_suffix(parish) if parish else ""
        mode = rng.random()
        if mode < 0.30:
            # 澳门 + (road/detail), omit 特别行政区 & 半岛 & 堂区
            raw_addr = f"澳门{detail}" if reg == "澳门半岛" else f"澳门{reg}{detail}"
            if reg == "澳门半岛":
                parish = info["omit_parish_gold"]
        elif mode < 0.55:
            # Omit 澳门 prefix completely: 氹仔/路环/路氹城 + detail
            if reg == "澳门半岛" and parish:
                raw_addr = f"{parish if rng.random() < 0.5 else parish_abbr}{detail}"
            else:
                raw_addr = f"{reg_abbr}{detail}"
                parish = info["omit_parish_gold"]
        elif mode < 0.78:
            # Keep 澳门, omit 堂区 suffix: 澳门大堂/望德/风顺/嘉模 + detail
            if parish:
                raw_addr = f"澳门{parish_abbr}{detail}"
            else:
                raw_addr = f"澳门{reg}{detail}"
        else:
            # Keep 特别行政区, omit 半岛/堂区 (avoid duplicated 澳門澳門半島)
            if reg == "澳门半岛":
                raw_addr = f"澳门特别行政区{detail}"
                parish = info["omit_parish_gold"]
            else:
                raw_addr = f"澳门特别行政区{reg}{detail}"

        name = _rand_name(rng)
        raw_phone, norm_phone = _rand_mo_phone(rng)
        raw_text = _format_raw(rng, name, raw_phone, raw_addr, trad=False)
        tgt = {
            "recipient_name": name,
            "phone": norm_phone,
            "province": prov,
            "city": reg,
            "district": parish,
            "street": "",
            "detail_address": detail,
        }
        if use_trad:
            raw_text = to_traditional(raw_text, "s2t")
            tgt = {k: (to_traditional(v, "s2t") if k != "phone" else v) for k, v in tgt.items()}
        rows.append(_make_row(raw_text, tgt, "v42_mo_admin_omission"))
    return rows


def _gen_mainland_rows(
    rng: random.Random,
    triples: list[tuple[str, str, str]],
    streets_map: dict[tuple[str, str, str], list[str]],
    target_n: int,
) -> list[dict[str, Any]]:
    # Build unique district map so omitted province+city is unambiguous
    dist_to_triples: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for p, c, d in triples:
        if d:
            dist_to_triples[d].append((p, c, d))
    unique_triples = [ts[0] for d, ts in dist_to_triples.items() if len(ts) == 1]

    rows: list[dict[str, Any]] = []
    for i in range(target_n):
        use_trad = (rng.random() < 0.45)
        pick = rng.random()
        if pick < 0.45:
            prov, city, dist = rng.choice(_MAINLAND_PRIORITY_DISTRICTS)
        elif pick < 0.78:
            prov, city, dist = rng.choice(unique_triples)
        else:
            prov, city, dist = rng.choice(triples)

        prov_abbr = _PROVINCE_ABBR.get(prov, prov.rstrip("省市"))
        city_abbr = _strip_city_suffix(city)
        dist_abbr = _strip_dist_suffix(dist)
        st_list = streets_map.get((prov, city, dist), [])
        is_muni = (prov == city)

        # Cover BOTH with 里/村 (or real street) and without 里/村 (direct road+巷+弄+号)
        street_mode = rng.random()
        if street_mode < 0.30:
            # Explicit 里/村 (matches Taiwan 福山里 pattern in Mainland too!)
            street = rng.choice(_ML_LI if rng.random() < 0.55 else _ML_CUN)
        elif street_mode < 0.55 and st_list:
            # Real 街道/镇 from 5-level admin data
            street = rng.choice(st_list)
        else:
            # NO 里/村/街道 at all -> directly road+巷+弄+号
            street = ""

        road = rng.choice(_ML_ROADS)
        if not street and rng.random() < 0.65:
            detail = f"{road}{rng.randint(1, 260)}巷{rng.randint(1, 40)}弄{rng.randint(1, 180)}号"
            if rng.random() < 0.45:
                detail += f"{rng.randint(1, 24)}{rng.randint(1, 8):02d}室"
        else:
            detail = _build_lane_alley_detail(rng, road, include_floor=True)
            if rng.random() < 0.35:
                detail += rng.choice(_ML_BLDGS)

        # Omission modes across 省 / 市 / 区 / 街道
        mode = rng.random()
        raw_street = street
        if mode < 0.24:
            # Missing 省 suffix + missing 市 suffix: 广东深圳南山区 + street + detail
            if is_muni:
                raw_addr = f"{city_abbr}{dist}{raw_street}{detail}"
            else:
                raw_addr = f"{prov_abbr}{city_abbr}{dist}{raw_street}{detail}"
        elif mode < 0.42:
            # Missing 省 suffix + missing 市 suffix + missing 区 suffix: 广东深圳南山 + street + detail
            if is_muni:
                raw_addr = f"{city_abbr}{dist_abbr}{raw_street}{detail}"
            else:
                raw_addr = f"{prov_abbr}{city_abbr}{dist_abbr}{raw_street}{detail}"
        elif mode < 0.60:
            # Missing 省 completely + missing 市 suffix: 深圳南山区 + street + detail
            if is_muni:
                raw_addr = f"{city_abbr}{dist_abbr}{raw_street}{detail}"
            else:
                raw_addr = f"{city_abbr}{dist}{raw_street}{detail}"
        elif mode < 0.75:
            # Missing 省 & 市 completely (direct district, with or without 区/县 suffix)
            if (prov, city, dist) in unique_triples or (prov, city, dist) in _MAINLAND_PRIORITY_DISTRICTS:
                raw_addr = f"{dist if rng.random() < 0.55 else dist_abbr}{raw_street}{detail}"
            else:
                raw_addr = f"{city_abbr}{dist}{raw_street}{detail}"
        elif mode < 0.88:
            # Missing 街道 suffix (e.g. 粤海 instead of 粤海街道)
            raw_street_abbr = _strip_street_suffix(street) if street.endswith(("街道", "镇", "乡")) else street
            if is_muni:
                raw_addr = f"{city_abbr}{dist}{raw_street_abbr}{detail}"
            else:
                raw_addr = f"{prov_abbr}{city_abbr}{dist}{raw_street_abbr}{detail}"
        else:
            # Missing 区 completely: 广东深圳(市) + street + detail (only if unambiguous city)
            if is_muni:
                raw_addr = f"{city_abbr}{raw_street}{detail}"
            else:
                raw_addr = f"{prov_abbr}{city_abbr}{raw_street}{detail}"
            dist = ""

        name = _rand_name(rng)
        raw_phone, norm_phone = _rand_ml_phone(rng)
        raw_text = _format_raw(rng, name, raw_phone, raw_addr, trad=False)
        tgt = {
            "recipient_name": name,
            "phone": norm_phone,
            "province": prov,
            "city": city,
            "district": dist,
            "street": street,
            "detail_address": detail,
        }
        if use_trad:
            raw_text = to_traditional(raw_text, "s2t")
            tgt = {k: (to_traditional(v, "s2t") if k != "phone" else v) for k, v in tgt.items()}
            if street.endswith("里"):
                trad_street_fixed = to_traditional(street[:-1], "s2t") + "里"
                raw_text = raw_text.replace(to_traditional(street, "s2t"), trad_street_fixed)
                tgt["street"] = trad_street_fixed
        rows.append(_make_row(raw_text, tgt, "v42_mainland_admin_omission"))
    return rows


def main() -> None:
    rng = random.Random(2026121942)
    hmt = json.loads(HMT_PATH.read_text(encoding="utf-8"))
    triples, streets_map, _ = load_five_level_admin(ADMIN_DIR)

    # Collect existing raw_texts from blind_test & user_eval to guarantee zero overlap
    forbidden_raws: set[str] = set()
    for fpath in (BLIND_PATH, USER_EVAL_PATH):
        if fpath.exists():
            for line in fpath.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    forbidden_raws.add(obj["raw_text"].strip())

    # Oversample slightly and filter against forbidden_raws + orthography gate
    raw_candidates = (
        _gen_tw_rows(rng, hmt, 2100)
        + _gen_hk_rows(rng, hmt, 1050)
        + _gen_mo_rows(rng, hmt, 850)
        + _gen_mainland_rows(rng, triples, streets_map, 3150)
    )
    caps = {
        "v42_tw_admin_omission": 2000,
        "v42_hk_admin_omission": 1000,
        "v42_mo_admin_omission": 800,
        "v42_mainland_admin_omission": 3000,
    }
    kept_counts: Counter[str] = Counter()
    new_rows: list[dict[str, Any]] = []
    seen_raws: set[str] = set()
    ortho_skipped = 0
    for row in raw_candidates:
        cat = row["category"]
        if kept_counts[cat] >= caps[cat]:
            continue
        raw = row["raw_text"].strip()
        if raw in forbidden_raws or raw in seen_raws:
            continue
        # Soft orthography check (skip only severe script mismatches)
        violations = check_orthography_gate(raw, row["target_json"], expected_script="auto")
        if violations:
            ortho_skipped += 1
            continue
        seen_raws.add(raw)
        kept_counts[cat] += 1
        new_rows.append(row)

    # Load existing train.jsonl (strip any previous v42_* rows for idempotency)
    base_rows: list[dict[str, Any]] = []
    for line in TRAIN_PATH.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        obj = json.loads(line)
        if str(obj.get("category", "")).startswith("v42_"):
            continue
        base_rows.append(obj)

    merged = base_rows + new_rows
    rng.shuffle(merged)

    with TRAIN_PATH.open("w", encoding="utf-8") as fh:
        for obj in merged:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # Strict anti-leakage checks against BOTH blind_test.jsonl AND eval_user_mainland_10k.jsonl
    all_raw_texts = [obj["raw_text"] for obj in merged]
    check_blind_test_leakage(all_raw_texts, BLIND_PATH)
    check_blind_test_leakage(all_raw_texts, USER_EVAL_PATH)

    # Compress to train.jsonl.gz for GitHub / Colab
    with TRAIN_PATH.open("rb") as f_in, gzip.open(TRAIN_GZ_PATH, "wb", compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out)

    # Update manifest.json
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    manifest["total_rows"] = len(merged)
    manifest["v42_admin_omission_total"] = len(new_rows)
    manifest["v42_breakdown"] = dict(kept_counts)
    manifest["v42_ortho_skipped"] = ortho_skipped
    manifest["blind_test_leaks"] = 0
    manifest["train_gz_mb"] = round(TRAIN_GZ_PATH.stat().st_size / 1024 / 1024, 2)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Base rows: {len(base_rows)}, Added V4.2 rows: {len(new_rows)}, Total: {len(merged)}")
    print("V4.2 breakdown:", dict(kept_counts))
    print(f"Ortho-gate skipped: {ortho_skipped}")
    print(f"Compressed: {TRAIN_GZ_PATH} ({manifest['train_gz_mb']} MB)")
    print("Anti-leakage PASSED against both blind_test.jsonl and eval_user_mainland_10k.jsonl!")


if __name__ == "__main__":
    main()
