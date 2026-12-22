"""Build V4.3 strict statutory-street dataset pack on top of data/recipient_v4/train.jsonl.

Rules enforced (Simplified & Traditional, Mainland + HK/MO/TW):
- `street` ONLY holds statutory township-level administrative divisions:
  Mainland: 街道 / 镇 / 鎮 / 乡 / 鄉 / 苏木 / 蘇木 / 办事处 / 辦事處 (including 民族乡/民族苏木/街道办事处).
- ALL non-statutory entries (商圈 / CBD / 片区 / 功能区 / 园区 / 工业园 / 开发区 / 高新区 / 社区 /
  农场 / 林场 / 牧场 / 良种场 / 马场 / 村 / 里 / 裡 / 裏) and ALL HK/MO/TW sub-areas/里/村 are
  merged into `detail_address` with `street = ""`.
- Cleans existing rows in `data/recipient_v4/train.jsonl` in place (no backup per user request),
  then appends:
    1. v43_all_legal_streets       (38,735 rows): EVERY strict statutory township-level division in
       data/admin/streets.json (Simplified & Traditional).
    2. v43_ml_bizarea_to_detail     (2,500 rows): Mainland CBD/biz-area/zone/park/community -> detail.
    3. v43_ml_farm_cun_li_to_detail (1,200 rows): Mainland farm/forest/pasture/里/村/社区 -> detail.
    4. v43_hk_subarea_to_detail       (800 rows): Hong Kong 18 districts + sub-areas/parks -> detail.
    5. v43_mo_area_to_detail          (500 rows): Macau peninsula/island + parish + areas -> detail.
    6. v43_tw_li_cun_biz_to_detail  (1,000 rows): Taiwan 里/村/CBD/science parks -> detail.
- Idempotent: strips prior `v43_*` rows before appending.
- Enforces strict zero-leakage against blind_test.jsonl and eval_user_mainland_10k.jsonl.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from src.data.sft_dataset import canonicalize_target_dict, check_blind_test_leakage
from src.data.trad_converter import to_traditional

ADMIN_DIR = Path("data/admin")
TRAIN_PATH = Path("data/recipient_v4/train.jsonl")
MANIFEST_PATH = Path("data/recipient_v4/manifest.json")
BLIND_PATH = Path("data/recipient_v2_preserve_fixed/blind_test.jsonl")
USER_EVAL_PATH = Path("data/eval_user_mainland_10k.jsonl")

LEGAL_STREET_SUFFIXES: tuple[str, ...] = (
    "街道办事处",
    "街道辦事處",
    "街道",
    "办事处",
    "辦事處",
    "镇",
    "鎮",
    "乡",
    "鄉",
    "苏木",
    "蘇木",
)

_SURNAMES = list(
    "陈林黄张李王吴刘蔡杨许郑谢郭洪邱曾廖赖徐周叶苏庄吕江何罗高萧潘简朱钟施沈彭范涂游"
    "赵钱冯褚卫蒋韩秦尤孔曹严华金魏陶姜戚邹喻柏水窦章云葛奚郎鲁韦昌马苗凤花方俞任袁"
    "柳鲍史唐费廉岑薛雷贺倪汤滕殷毕郝邬安常乐于时傅皮齐康伍余元顾孟平穆尹姚邵湛汪祁"
)
_GIVEN_NAMES = [
    "明远", "志强", "晓东", "文静", "丽娟", "建国", "振东", "俊峰", "晓敏", "明辉",
    "嘉豪", "静怡", "伟强", "淑芬", "海燕", "子轩", "雨桐", "浩然", "思涵", "佳琪",
    "冠廷", "佳桦", "诗婷", "柏翰", "郁雯", "承恩", "品妍", "宗霖", "宜蓁", "家铭",
    "宇轩", "欣怡", "伟哲", "子涵", "俊维", "冠宇", "千惠", "彦宏", "柏均", "雅惠",
    "陈晨", "致远", "思远", "若溪", "子墨", "书瑶", "俊杰", "梓涵", "一帆", "嘉诚",
]
_TITLES = ["先生", "女士", "小姐", "老师", "经理"]

_PROVINCE_SHORT: dict[str, str] = {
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

_ML_ROADS = [
    "华夏路", "兴盛路", "兴民路", "花城大道", "建国路", "中关村大街", "陆家嘴环路",
    "中山路", "建设路", "解放路", "人民大道", "科技园南路", "和平路", "新华路",
    "文化路", "复兴路", "滨海大道", "长江路", "黄河路", "芙蓉中路", "天府大道",
    "南京西路", "前进西路", "宝安大道", "曹杨路", "华强北路", "光谷大道", "学院路",
    "文一西路", "文三路", "延安路", "春熙路", "青年路", "振兴路", "兴业路", "体育西路",
    "高新南一道", "深南大道", "世纪大道", "望京街", "阜通东大街", "张江路", "软件大道",
]

_ML_BLDGS = [
    "富力盈凯广场", "富力盈通大厦", "SOHO现代城A座", "恒生银行大厦", "国际金融中心",
    "科技大厦", "创新中心", "软件园B座", "时代广场", "万达广场", "万象城", "恒隆广场",
    "创业大厦", "国贸写字楼", "锦绣花园", "御景湾", "翡翠城", "悦府", "财富中心", "环球广场",
    "汇丰中心", "中信广场", "保利中心", "绿地中心", "龙湖天街", "银泰城", "凯德广场",
]

_ML_BIZ_AREAS: list[tuple[str, str, str, str, str]] = [
    ("广东省", "广州市", "天河区", "珠江新城", "华夏路"),
    ("广东省", "广州市", "天河区", "珠江新城", "兴盛路"),
    ("广东省", "广州市", "天河区", "珠江新城", "花城大道"),
    ("广东省", "广州市", "天河区", "体育中心", "体育西路"),
    ("广东省", "广州市", "天河区", "天河北", "林和西路"),
    ("广东省", "广州市", "天河区", "智慧城", "高唐路"),
    ("广东省", "广州市", "海珠区", "琶洲", "新港东路"),
    ("广东省", "广州市", "越秀区", "北京路商圈", "北京路"),
    ("广东省", "深圳市", "南山区", "科技园", "高新南一道"),
    ("广东省", "深圳市", "南山区", "科技园南区", "科苑南路"),
    ("广东省", "深圳市", "南山区", "后海", "海德三道"),
    ("广东省", "深圳市", "南山区", "前海", "梦海大道"),
    ("广东省", "深圳市", "南山区", "蛇口", "太子路"),
    ("广东省", "深圳市", "福田区", "车公庙", "泰然四路"),
    ("广东省", "深圳市", "福田区", "华强北", "华强北路"),
    ("广东省", "深圳市", "福田区", "福田CBD", "福华三路"),
    ("广东省", "深圳市", "龙岗区", "坂田", "五和大道"),
    ("北京市", "北京市", "朝阳区", "望京", "阜通东大街"),
    ("北京市", "北京市", "朝阳区", "国贸", "建国门外大街"),
    ("北京市", "北京市", "朝阳区", "三里屯", "工人体育场北路"),
    ("北京市", "北京市", "朝阳区", "亚运村", "北辰东路"),
    ("北京市", "北京市", "海淀区", "中关村", "中关村大街"),
    ("北京市", "北京市", "海淀区", "上地", "信息路"),
    ("北京市", "北京市", "海淀区", "西二旗", "辉煌国际广场"),
    ("北京市", "北京市", "西城区", "金融街", "金融大街"),
    ("北京市", "北京市", "大兴区", "亦庄经开区", "荣华中路"),
    ("上海市", "上海市", "浦东新区", "陆家嘴", "陆家嘴环路"),
    ("上海市", "上海市", "浦东新区", "张江高科", "博云路"),
    ("上海市", "上海市", "浦东新区", "前滩", "东育路"),
    ("上海市", "上海市", "徐汇区", "徐家汇", "漕溪北路"),
    ("上海市", "上海市", "徐汇区", "漕河泾", "桂平路"),
    ("上海市", "上海市", "静安区", "静安寺", "南京西路"),
    ("上海市", "上海市", "杨浦区", "五角场", "邯郸路"),
    ("上海市", "上海市", "闵行区", "虹桥商务区", "申长路"),
    ("浙江省", "杭州市", "余杭区", "未来科技城", "文一西路"),
    ("浙江省", "杭州市", "上城区", "钱江新城", "富春路"),
    ("浙江省", "杭州市", "滨江区", "滨江高新区", "江南大道"),
    ("浙江省", "杭州市", "西湖区", "黄龙商圈", "教工路"),
    ("江苏省", "苏州市", "吴中区", "苏州工业园区", "星湖街"),
    ("江苏省", "苏州市", "虎丘区", "高新区", "塔园路"),
    ("江苏省", "苏州市", "昆山市", "昆山开发区", "前进东路"),
    ("江苏省", "南京市", "玄武区", "新街口", "中山东路"),
    ("江苏省", "南京市", "建邺区", "河西CBD", "江东中路"),
    ("江苏省", "南京市", "雨花台区", "软件谷", "软件大道"),
    ("四川省", "成都市", "锦江区", "春熙路商圈", "红星路"),
    ("四川省", "成都市", "武侯区", "金融城", "交子大道"),
    ("四川省", "成都市", "武侯区", "高新南区", "天府大道"),
    ("湖北省", "武汉市", "洪山区", "光谷", "关山大道"),
    ("湖北省", "武汉市", "洪山区", "街道口", "珞喻路"),
    ("湖北省", "武汉市", "武昌区", "楚河汉街", "中北路"),
    ("陕西省", "西安市", "雁塔区", "高新区", "科技路"),
    ("重庆市", "重庆市", "渝中区", "解放碑", "邹容路"),
    ("重庆市", "重庆市", "江北区", "观音桥", "建新南路"),
    ("天津市", "天津市", "滨海新区", "经开区", "南海路"),
    ("湖南省", "长沙市", "岳麓区", "梅溪湖", "环湖路"),
    ("福建省", "厦门市", "思明区", "软件园", "观日路"),
    ("山东省", "青岛市", "市南区", "五四广场商圈", "香港中路"),
    ("河南省", "郑州市", "金水区", "郑东新区", "商务内环路"),
]

_ML_NONLEGAL_MID = [
    "幸福社区", "阳光社区", "和谐社区", "朝阳社区", "东方社区", "锦绣社区", "翠湖社区",
    "红星社区", "和平里", "光明里", "幸福里", "安康里", "永安里", "崇文里", "德胜里",
    "东升里", "红星村", "幸福村", "和平村", "新民村", "光明村", "前进村", "曙光村",
    "红星农场", "建设农场", "官山林场", "毛登牧场", "第一良种场", "九龙山马场",
    "经济技术开发区", "高新技术产业园区", "工业园", "科技园", "软件园", "产业园",
    "自贸区", "商务中心区", "科教新城", "中央商务区",
]

_HK_SUBAREAS: list[tuple[str, str, str, str]] = [
    ("九龙", "油尖旺区", "旺角", "弥敦道"),
    ("九龙", "油尖旺区", "尖沙咀", "广东道"),
    ("九龙", "油尖旺区", "大角咀", "角祥街"),
    ("九龙", "九龙城区", "红磡", "漆咸道北"),
    ("九龙", "九龙城区", "启德", "协调道"),
    ("九龙", "观塘区", "九龙湾", "宏照道"),
    ("九龙", "观塘区", "观塘", "巧明街"),
    ("香港岛", "中西区", "中环", "德辅道中"),
    ("香港岛", "中西区", "西营盘", "皇后大道西"),
    ("香港岛", "湾仔区", "铜锣湾", "轩尼诗道"),
    ("香港岛", "湾仔区", "湾仔", "告士打道"),
    ("香港岛", "东区", "北角", "英皇道"),
    ("香港岛", "东区", "太古城", "太古城道"),
    ("香港岛", "南区", "鸭脷洲", "海怡路"),
    ("香港岛", "南区", "数码港", "数码港道"),
    ("香港岛", "南区", "赤柱", "赤柱大街"),
    ("新界", "葵青区", "葵芳", "兴芳路"),
    ("新界", "西贡区", "将军澳", "唐俊街"),
    ("新界", "北区", "上水", "龙琛路"),
    ("新界", "离岛区", "东涌", "达东路"),
    ("新界", "沙田区", "香港科学园", "科技大道东"),
    ("新界", "沙田区", "大围", "村南道"),
]

_MO_AREAS: list[tuple[str, str, str, str]] = [
    ("澳门半岛", "花地玛堂区", "黑沙环", "马场海边马路"),
    ("澳门半岛", "花地玛堂区", "台山", "巴波沙大马路"),
    ("澳门半岛", "圣安多尼堂区", "新桥", "渡船街"),
    ("澳门半岛", "大堂区", "新口岸", "友谊大马路"),
    ("澳门半岛", "大堂区", "皇朝区", "宋玉生广场"),
    ("澳门半岛", "大堂区", "新马路", "亚美打利庇卢大马路"),
    ("澳门半岛", "望德堂区", "高士德", "高士德大马路"),
    ("澳门半岛", "风顺堂区", "下环", "河边新街"),
    ("氹仔", "嘉模堂区", "氹仔旧城区", "官也街"),
    ("氹仔", "嘉模堂区", "路氹城", "路氹连贯公路"),
    ("氹仔", "嘉模堂区", "湖畔", "美副将马路"),
    ("路环", "圣方济各堂区", "石排湾", "石排湾马路"),
]

_TW_AREAS: list[tuple[str, str, str, str, str]] = [
    ("台湾省", "台北市", "信义区", "信义商圈", "松寿路"),
    ("台湾省", "台北市", "信义区", "兴雅里", "忠孝东路五段"),
    ("台湾省", "台北市", "内湖区", "内湖科技园区", "瑞光路"),
    ("台湾省", "台北市", "南港区", "南港软体园区", "园区街"),
    ("台湾省", "台北市", "万华区", "西门町", "成都路"),
    ("台湾省", "台北市", "大安区", "东区商圈", "忠孝东路四段"),
    ("台湾省", "台北市", "中山区", "晴光商圈", "农安街"),
    ("台湾省", "新北市", "板桥区", "新板特区", "县民大道二段"),
    ("台湾省", "新北市", "汐止区", "汐止科学园区", "新台五路一段"),
    ("台湾省", "桃园市", "中坜区", "青埔", "领航北路"),
    ("台湾省", "新竹市", "东区", "新竹科学园区", "力行路"),
    ("台湾省", "台中市", "西屯区", "逢甲商圈", "福星路"),
    ("台湾省", "台中市", "西屯区", "七期重划区", "市政路"),
    ("台湾省", "台中市", "西屯区", "中部科学园区", "中科路"),
    ("台湾省", "台南市", "新市区", "南部科学园区", "南科三路"),
    ("台湾省", "高雄市", "左营区", "福山里", "博爱三路"),
    ("台湾省", "高雄市", "左营区", "巨蛋商圈", "博爱二路"),
    ("台湾省", "高雄市", "前镇区", "亚洲新湾区", "成功二路"),
]

_TW_LI_CUN = [
    "福山里", "新庄里", "文化里", "和平里", "忠孝里", "仁爱里", "中正里", "光明里",
    "成功里", "复兴里", "民生里", "建国里", "大安里", "中山里", "永康里", "幸福里",
    "中山村", "和平村", "新光村", "大兴村", "永安村", "成功村", "光明村", "福兴村",
]


def is_hmt_province(prov: str) -> bool:
    return any(k in prov for k in ("香港", "澳門", "澳门", "台湾", "台灣", "臺灣"))


def is_legal_mainland_street(street: str) -> bool:
    if not street:
        return False
    return street.endswith(LEGAL_STREET_SUFFIXES)


def _rand_name(rng: random.Random) -> str:
    sur = rng.choice(_SURNAMES)
    if rng.random() < 0.14:
        return sur + rng.choice(_TITLES)
    return sur + rng.choice(_GIVEN_NAMES)


def _rand_ml_phone(rng: random.Random) -> tuple[str, str]:
    prefix = rng.choice(["13", "15", "17", "18", "19"])
    p = prefix + "".join(str(rng.randint(0, 9)) for _ in range(9))
    r = rng.random()
    if r < 0.72:
        return p, p
    if r < 0.86:
        return f"{p[:3]}-{p[3:7]}-{p[7:]}", p
    return f"+86 {p}", p


def _rand_hmt_phone(rng: random.Random, region: str) -> tuple[str, str]:
    if region == "hk":
        p = str(rng.choice([5, 6, 9])) + "".join(str(rng.randint(0, 9)) for _ in range(7))
        return (f"+852-{p}", p) if rng.random() < 0.3 else (p, p)
    if region == "mo":
        p = "6" + "".join(str(rng.randint(0, 9)) for _ in range(7))
        return (f"+853 {p}", p) if rng.random() < 0.3 else (p, p)
    p = "09" + "".join(str(rng.randint(0, 9)) for _ in range(8))
    return (f"{p[:4]}-{p[4:7]}-{p[7:]}", p) if rng.random() < 0.3 else (p, p)


def _format_sample(
    rng: random.Random,
    name: str,
    raw_phone: str,
    clean_phone: str,
    prov: str,
    city: str,
    dist: str,
    street: str,
    detail: str,
    category: str,
    trad: bool = False,
    omit_prov_prob: float = 0.20,
) -> dict[str, Any]:
    if trad:
        name = to_traditional(name, "s2t")
        prov = to_traditional(prov, "s2t")
        city = to_traditional(city, "s2t")
        dist = to_traditional(dist, "s2t")
        street = to_traditional(street, "s2t")
        detail = to_traditional(detail, "s2t")

    # Decide address prefix in raw_text
    addr_parts = []
    if rng.random() > omit_prov_prob:
        if not trad and prov in _PROVINCE_SHORT and rng.random() < 0.22:
            addr_parts.append(_PROVINCE_SHORT[prov])
        else:
            addr_parts.append(prov)
    if city and not (prov == city and rng.random() < 0.45):
        addr_parts.append(city)
    if dist:
        addr_parts.append(dist)
    if street:
        addr_parts.append(street)
    addr_parts.append(detail)
    addr = "".join(addr_parts)

    style = rng.random()
    if style < 0.28:
        raw_text = f"收件人：{name}，{raw_phone}，{addr}" if not trad else f"收件人：{name}，{raw_phone}，{addr}"
    elif style < 0.52:
        raw_text = f"{name} {raw_phone} {addr}"
    elif style < 0.72:
        lbl_phone = "電話" if trad else "电话"
        raw_text = f"{name}，{lbl_phone}：{raw_phone}，地址：{addr}"
    elif style < 0.86:
        raw_text = f"{addr} {name} {raw_phone}"
    else:
        raw_text = f"收件人:{name} 手机:{raw_phone} 收货地址:{addr}" if not trad else f"收件人:{name} 手機:{raw_phone} 收貨地址:{addr}"

    target = canonicalize_target_dict(
        {
            "recipient_name": name,
            "phone": clean_phone,
            "province": prov,
            "city": city,
            "district": dist,
            "street": street,
            "detail_address": detail,
        }
    )
    return {
        "raw_text": raw_text,
        "target_json": target,
        "task_name": "recipient_extraction",
        "category": category,
        "missing_province_policy": "infer_from_geo",
    }


def _clean_existing_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = Counter()
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        cat = str(row.get("category") or "")
        if cat.startswith("v43_"):
            stats["stripped_old_v43"] += 1
            continue
        raw_text = str(row.get("raw_text") or "")
        target = row.get("target_json")
        if isinstance(target, str):
            target = json.loads(target)
        target = dict(target)
        prov = str(target.get("province") or "").strip()
        street = str(target.get("street") or "").strip()
        detail = str(target.get("detail_address") or "").strip()

        if street:
            if is_hmt_province(prov):
                if street in raw_text and street not in detail:
                    target["detail_address"] = f"{street}{detail}"
                    stats["hmt_moved_to_detail"] += 1
                else:
                    stats["hmt_cleared_noise"] += 1
                target["street"] = ""
            elif not is_legal_mainland_street(street):
                if street in raw_text and not detail.startswith(street):
                    target["detail_address"] = f"{street}{detail}"
                    stats["ml_nonlegal_moved_to_detail"] += 1
                else:
                    stats["ml_nonlegal_cleared"] += 1
                target["street"] = ""
            else:
                stats["ml_legal_kept"] += 1
        row["target_json"] = canonicalize_target_dict(target)
        cleaned.append(row)
    return cleaned, dict(stats)


def _load_legal_streets() -> list[tuple[str, str, str, str]]:
    provs = {x["code"]: x["name"] for x in json.loads((ADMIN_DIR / "provinces.json").read_text(encoding="utf-8"))}
    cities = {x["code"]: x["name"] for x in json.loads((ADMIN_DIR / "cities.json").read_text(encoding="utf-8"))}
    areas = {x["code"]: x["name"] for x in json.loads((ADMIN_DIR / "areas.json").read_text(encoding="utf-8"))}
    streets = json.loads((ADMIN_DIR / "streets.json").read_text(encoding="utf-8"))

    out: list[tuple[str, str, str, str]] = []
    for item in streets:
        name = str(item.get("name") or "").strip()
        if not is_legal_mainland_street(name):
            continue
        p = provs.get(str(item.get("provinceCode") or ""), "")
        c = cities.get(str(item.get("cityCode") or ""), "")
        a = areas.get(str(item.get("areaCode") or ""), "")
        if not (p and a):
            continue
        if p in ("北京市", "天津市", "上海市", "重庆市"):
            c = p
        out.append((p, c, a, name))
    return out


def main() -> None:
    rng = random.Random(20261222)
    print("Loading existing train.jsonl ...")
    existing: list[dict[str, Any]] = []
    with TRAIN_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                existing.append(json.loads(line))

    cleaned_existing, clean_stats = _clean_existing_rows(existing)
    print("Clean stats:", json.dumps(clean_stats, ensure_ascii=False))

    new_rows: list[dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()

    # 1. ALL 38,735 strict statutory Mainland streets
    legal_streets = _load_legal_streets()
    print(f"Loaded strict statutory Mainland streets: {len(legal_streets)}")
    for p, c, a, st in legal_streets:
        name = _rand_name(rng)
        raw_phone, clean_phone = _rand_ml_phone(rng)
        road = rng.choice(_ML_ROADS)
        num = rng.randint(1, 999)
        bldg = rng.choice(_ML_BLDGS)
        room = f"{rng.randint(1, 28)}{rng.randint(1, 9):02d}"
        detail = f"{road}{num}号{bldg}{room}"
        trad = rng.random() < 0.16
        new_rows.append(
            _format_sample(
                rng, name, raw_phone, clean_phone, p, c, a, st, detail,
                category="v43_all_legal_streets", trad=trad, omit_prov_prob=0.18,
            )
        )
        cat_counts["v43_all_legal_streets"] += 1

    # 2. Mainland biz-area / CBD / zone / park / community -> detail_address (2,500)
    for _ in range(2500):
        p, c, d, biz, road = rng.choice(_ML_BIZ_AREAS)
        name = _rand_name(rng)
        raw_phone, clean_phone = _rand_ml_phone(rng)
        num = rng.randint(1, 300)
        bldg = rng.choice(_ML_BLDGS)
        room = f"{rng.randint(1, 32)}{rng.randint(1, 9):02d}"
        detail = f"{biz}{road}{num}号{bldg}{room}"
        trad = rng.random() < 0.25
        new_rows.append(
            _format_sample(
                rng, name, raw_phone, clean_phone, p, c, d, "", detail,
                category="v43_ml_bizarea_to_detail", trad=trad, omit_prov_prob=0.22,
            )
        )
        cat_counts["v43_ml_bizarea_to_detail"] += 1

    # 3. Mainland farm / forest / pasture / 里 / 村 / 社区 -> detail_address (1,200)
    sample_areas = [(p, c, a) for p, c, a, _ in legal_streets[:8000]]
    for _ in range(1200):
        p, c, d = rng.choice(sample_areas)
        mid = rng.choice(_ML_NONLEGAL_MID)
        name = _rand_name(rng)
        raw_phone, clean_phone = _rand_ml_phone(rng)
        road = rng.choice(_ML_ROADS)
        num = rng.randint(1, 500)
        detail = f"{mid}{road}{num}号"
        trad = rng.random() < 0.25
        new_rows.append(
            _format_sample(
                rng, name, raw_phone, clean_phone, p, c, d, "", detail,
                category="v43_ml_farm_cun_li_to_detail", trad=trad, omit_prov_prob=0.22,
            )
        )
        cat_counts["v43_ml_farm_cun_li_to_detail"] += 1

    # 4. Hong Kong sub-areas / estates / parks -> detail_address (800)
    for _ in range(800):
        region, dist, sub, road = rng.choice(_HK_SUBAREAS)
        name = _rand_name(rng)
        raw_phone, clean_phone = _rand_hmt_phone(rng, "hk")
        num = rng.randint(1, 200)
        floor = f"{rng.randint(1, 35)}/F"
        unit = f"{rng.choice('ABCD')}{rng.randint(1, 9)}室"
        detail = f"{sub}{road}{num}号{floor}{unit}"
        trad = rng.random() < 0.60
        new_rows.append(
            _format_sample(
                rng, name, raw_phone, clean_phone, "香港特别行政区", region, dist, "", detail,
                category="v43_hk_subarea_to_detail", trad=trad, omit_prov_prob=0.25,
            )
        )
        cat_counts["v43_hk_subarea_to_detail"] += 1

    # 5. Macau areas / estates -> detail_address (500)
    for _ in range(500):
        island, parish, sub, road = rng.choice(_MO_AREAS)
        name = _rand_name(rng)
        raw_phone, clean_phone = _rand_hmt_phone(rng, "mo")
        num = rng.randint(1, 150)
        floor = f"{rng.randint(1, 22)}楼{rng.choice('ABCD')}座"
        detail = f"{sub}{road}{num}号{floor}"
        trad = rng.random() < 0.60
        new_rows.append(
            _format_sample(
                rng, name, raw_phone, clean_phone, "澳门特别行政区", island, parish, "", detail,
                category="v43_mo_area_to_detail", trad=trad, omit_prov_prob=0.25,
            )
        )
        cat_counts["v43_mo_area_to_detail"] += 1

    # 6. Taiwan 里 / 村 / CBD / science parks -> detail_address (1,000)
    for _ in range(1000):
        prov, city, dist, sub, road = rng.choice(_TW_AREAS)
        if rng.random() < 0.45:
            sub = rng.choice(_TW_LI_CUN)
        name = _rand_name(rng)
        raw_phone, clean_phone = _rand_hmt_phone(rng, "tw")
        num = rng.randint(1, 400)
        floor = f"{rng.randint(1, 18)}楼"
        detail = f"{sub}{road}{num}号{floor}"
        trad = rng.random() < 0.70
        new_rows.append(
            _format_sample(
                rng, name, raw_phone, clean_phone, prov, city, dist, "", detail,
                category="v43_tw_li_cun_biz_to_detail", trad=trad, omit_prov_prob=0.25,
            )
        )
        cat_counts["v43_tw_li_cun_biz_to_detail"] += 1

    # Anti-leakage gate against blind_test and eval_user_mainland_10k
    new_texts = [r["raw_text"] for r in new_rows]
    blind_leaks = check_blind_test_leakage(new_texts, str(BLIND_PATH)) if BLIND_PATH.exists() else []
    user_leaks = check_blind_test_leakage(new_texts, str(USER_EVAL_PATH)) if USER_EVAL_PATH.exists() else []
    if blind_leaks or user_leaks:
        leak_set = set(blind_leaks) | set(user_leaks)
        new_rows = [r for r in new_rows if r["raw_text"] not in leak_set]
        print(f"Dropped {len(leak_set)} leaking samples against blind/user_eval.")

    final_rows = cleaned_existing + new_rows
    replay_ratio = len(cleaned_existing) / max(1, len(final_rows))
    print(f"Final rows: {len(final_rows)} (cleaned_old={len(cleaned_existing)}, new_v43={len(new_rows)}, replay_ratio={replay_ratio:.3f})")
    if replay_ratio < 0.70:
        raise RuntimeError(f"Replay ratio {replay_ratio:.3f} below CONSTRAINTS.md 0.70 threshold!")

    with TRAIN_PATH.open("w", encoding="utf-8") as fh:
        for row in final_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    manifest.update(
        {
            "total_rows": len(final_rows),
            "v43_clean_stats": clean_stats,
            "v43_new_total": len(new_rows),
            "v43_breakdown": dict(cat_counts),
            "v43_replay_ratio": round(replay_ratio, 4),
            "v43_blind_leaks": len(blind_leaks),
            "v43_user_eval_leaks": len(user_leaks),
        }
    )
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Updated train.jsonl and manifest.json successfully.")


if __name__ == "__main__":
    main()
