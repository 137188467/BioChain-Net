"""Offline V2.0 Dataset & Pretrain Corpus Builder (STRICTLY OFFLINE — never imported by model/infer).

Builds:
1. `data/recipient_v2/{train,val,blind_test}.jsonl` + `manifest.json` (SHA-256 locked, zero leakage):
   - Uniform canonical 7-field simplified JSON
   - Uniform `infer_from_geo_knowledge` missing-province policy
   - Direct municipalities & HK/Macau `province == city`
   - Full phone morphology (regular, virtual 170/171/165/167/162/19x, 700 privacy, 950/400/800,
     extensions `<main>-<ext>`, landlines `<area>-<main>[-<ext>]`, mistyped separators/spaces/emoji)
   - Privacy masking (`*`/`＊` -> `*`, decorative symbols stripped, anti-hallucination)
   - All 34 provinces x 15 categories including typos, negation/override + pronoun coreference,
     sender interference, unseen rare names (strictly disjoint in blind_test).
2. `data/pretrain_corpus/{pretrain_zh.txt,val_zh.txt,denoise_eval.jsonl}`:
   - General Chinese prose/dialogue/logic/coreference + full 34-province/350-city/3000-district
     geographic hierarchy knowledge + held-out BPB validation + zero-shot denoising eval.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

from src.data.noise_corruptor import (
    corrupt_chinese_text,
    corrupt_phone_to_noisy,
    generate_synthetic_phone_and_mask_pairs,
)
from src.data.sft_dataset import CANONICAL_FIELDS, canonicalize_target_dict, check_blind_test_leakage, file_sha256
from src.data.trad_converter import to_traditional

DIRECT_MUNICIPALITIES = {"北京市", "天津市", "上海市", "重庆市", "香港特别行政区", "澳门特别行政区"}

_SIMP_TO_TRAD_EXT = str.maketrans(
    "广东省深圳市南山区海口龙华国贸大道电话号码收件人联系转分机地址街道张陈刘"
    "北京市天津上海市重庆江苏省浙江省福建省山东省河南省湖北省湖南省四川省"
    "陕西省辽宁省黑龙江吉林安徽省江西广西云南贵州甘肃青海宁夏新疆西藏内蒙古"
    "香港特别行政区澳门台湾楼栋室号单元广场大厦科技园软件发件请寄给麻烦尽快谢"
    "这里那个不要改联系手机固定虚拟隐私快递包裹收货姓名门牌路镇乡县州",
    "廣東省深圳市南山區海口龍華國貿大道電話號碼收件人聯繫轉分機地址街道張陳劉"
    "北京市天津上海市重慶江蘇省浙江省福建省山東省河南省湖北省湖南省四川省"
    "陝西省遼寧省黑龍江吉林安徽省江西廣西雲南貴州甘肅青海寧夏新疆西藏內蒙古"
    "香港特別行政區澳門台灣樓棟室號單元廣場大廈科技園軟件發件請寄給麻煩盡快謝"
    "這裡那個不要改聯繫手機固定虛擬隱私快遞包裹收貨姓名門牌路鎮鄉縣州",
)

_HALF_TO_FULL = str.maketrans(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-:#,.",
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ－：＃，．",
)

_TYPO_RULES: list[tuple[str, str]] = [
    ("海南省", "海楠省"),
    ("福建省", "付建省"),
    ("广东省", "广栋省"),
    ("浙江省", "折江省"),
    ("江苏省", "江酥省"),
    ("四川省", "四传省"),
    ("山东省", "山栋省"),
    ("河南省", "河楠省"),
    ("龙华区", "隆华区"),
    ("海淀区", "海店区"),
    ("南山区", "楠山区"),
    ("福田区", "付田区"),
    ("朝阳区", "朝扬区"),
    ("余杭区", "于杭区"),
    ("福州市", "付州市"),
    ("深圳市", "申圳市"),
    ("广州市", "广州市"),
    ("大道", "大到"),
    ("街道", "街到"),
    ("科技园", "科技圆"),
    ("大厦", "大夏"),
    ("广场", "广厂"),
    ("软件园", "软键园"),
]

_COMMON_NAMES = [
    "张伟", "王芳", "李娜", "刘洋", "陈静", "杨帆", "赵敏", "黄磊", "周杰", "吴敏",
    "徐明", "孙悦", "马超", "朱婷", "胡歌", "郭涛", "林清玄", "何炅", "高圆圆", "罗翔",
    "郑爽", "梁朝伟", "谢霆锋", "唐嫣", "韩寒", "冯军", "董明珠", "萧炎", "程咬金", "曹雪芹",
    "袁隆平", "邓紫棋", "许嵩", "傅园慧", "沈腾", "曾国藩", "彭于晏", "吕布", "苏轼", "卢本伟",
    "蒋介石", "蔡徐坤", "贾玲", "丁真", "魏晨", "薛凯", "叶问", "阎维文", "余华", "潘玮柏",
]

# Strictly disjoint rare names for train vs blind_test
_TRAIN_RARE_NAMES = [
    "蹇彧", "禤靐", "奚璥", "纪璆", "柏瑝", "阮玘", "尉迟琳琅", "南宫问天", "端木磊",
    "欧阳修", "司马曌", "令狐麟", "艾合买提", "努尔买买提", "上官婉儿", "慕容复",
    "诸葛亮", "司徒南", "夏侯惇", "宇文拓", "长孙无忌", "东方不败", "独孤求败", "西门吹雪",
    "澹台明月", "公孙策", "皇甫谧", "轩辕澈", "拓跋浚", "赫连勃勃", "百里屠苏", "闻人羽",
]

_BLIND_RARE_NAMES = [
    "褚璿玑", "璩景行", "冼星海", "蒯彻", "郗鉴", "邴原", "郜林", "缑玉",
    "濮阳逸", "申屠嘉", "漆雕开", "壤驷赤", "公冶长", "宗政珏", "闾丘露", "万俟卨",
    "淳于髡", "仲孙蔑", "仲长统", "太史慈", "谷梁赤", "乐正绫", "宰父明", "梁丘贺",
]

_SURNAMES = list(
    "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜"
    "戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳酆鲍史唐"
    "费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮卞齐康伍余元卜顾孟平黄"
    "和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁"
    "杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍"
) + ["欧阳", "司马", "上官", "诸葛", "东方", "独孤", "南宫", "慕容", "尉迟", "长孙", "端木", "令狐", "皇甫", "公孙", "轩辕"]

_GIVEN_CHARS = list(
    "伟芳娜敏静秀英丽强磊军洋勇艳杰娟涛明超秀兰霞平刚桂英玉兰萍毅浩宇"
    "子轩梓涵一诺欣怡沐辰语桐思远知行清玄林风月星河海山川云松竹梅兰菊"
    "博雅文轩嘉豪俊熙泽宇晨曦若汐安然景行鸿运瑞雪兆丰德华学森永康宁静"
    "建国志强红梅春燕晓东美玲建华淑芬志明玉梅文博俊杰思琪雅婷雨欣宇轩"
    "彧靐璥璆瑝玘曌麟璇玑璀璨瑾瑜璟琛瑛瑶玮琦琰琥珀琉璃翡翠珊瑚玛瑙"
    "霆锋圆圆隆平紫棋咬金雪芹园慧国藩于晏东坡本伟维文玮柏问天琳琅买提"
)


def _sample_diverse_name(rng: random.Random, pool: list[str] | None) -> str:
    if pool is not None:
        return rng.choice(pool)
    # 35% arbitrary Unicode CJK ideographs (0x4E00..0x9FA5) so the network MUST learn
    # universal UTF-8 byte-level copying rather than memorizing a closed name vocabulary!
    if rng.random() < 0.35:
        length = rng.choice([2, 3, 3, 4])
        return "".join(chr(rng.randint(0x4E00, 0x9FA5)) for _ in range(length))
    sn = rng.choice(_SURNAMES)
    k = 1 if (len(sn) == 2 and rng.random() < 0.5) else rng.choice([1, 2])
    return sn + "".join(rng.choice(_GIVEN_CHARS) for _ in range(k))

_STREETS = [
    "粤海街道", "望京街道", "中关村街道", "解放碑街道", "开源街道", "瓶窑镇",
    "银河北路街道", "广武门街道", "南街街道", "五道口街道", "西湖街道", "陆家嘴街道",
    "徐家汇街道", "天河街道", "车公庙街道", "高新街道", "梅林街道", "蛇口街道",
    "新街口街道", "夫子庙街道", "观前街道", "春熙路街道", "锦里街道", "光谷街道",
    "橘子洲街道", "吾斯塘博依街道", "八一街道", "和平街道", "团结镇", "振兴乡",
]

_ROADS = [
    "高新南一道", "中关村南大街", "人民中路", "解放南路", "和平路", "文化路",
    "清华东路", "五四路", "长虹路", "复兴路", "华兴路", "金光道", "庆阳路",
    "中山北路", "建设大道", "科技中二路", "滨海大道", "长江中路", "长安街",
    "弥敦道", "望德圣母湾大马路", "忠孝东路", "天府大道", "芙蓉中路", "延安西路",
]

_BUILDINGS = [
    "科技园B座", "软件园二期3栋", "创业园A座", "万达广场2号楼", "明珠大厦C座",
    "海创大厦8幢1单元", "世纪金花19楼", "中金国际广场6幢2单元", "日月光中心1栋",
    "民安大厦二期7号楼", "御东学府4号楼", "现代购物广场3单元", "恒力城4号楼",
    "旺角中心大厦3座", "银河时尚汇2座", "幸福小区5栋2单元", "阳光花园12栋",
]

_HK_MACAU_TW: list[tuple[str, str, str]] = [
    ("香港特别行政区", "香港特别行政区", "油尖旺区"),
    ("香港特别行政区", "香港特别行政区", "中西区"),
    ("香港特别行政区", "香港特别行政区", "湾仔区"),
    ("香港特别行政区", "香港特别行政区", "沙田区"),
    ("香港特别行政区", "香港特别行政区", "九龙城区"),
    ("澳门特别行政区", "澳门特别行政区", "嘉模堂区"),
    ("澳门特别行政区", "澳门特别行政区", "花地玛堂区"),
    ("澳门特别行政区", "澳门特别行政区", "大堂区"),
    ("台湾省", "台北市", "信义区"),
    ("台湾省", "台北市", "大安区"),
    ("台湾省", "新北市", "板桥区"),
    ("台湾省", "台中市", "西屯区"),
    ("台湾省", "高雄市", "苓雅区"),
]


def load_admin_triples(admin_dir: Path) -> list[tuple[str, str, str]]:
    """Load all (province, city, district) triples across all 34 provincial units."""
    provs = {p["code"]: p["name"] for p in json.loads((admin_dir / "provinces.json").read_text(encoding="utf-8"))}
    cities_raw = json.loads((admin_dir / "cities.json").read_text(encoding="utf-8"))
    cities: dict[str, tuple[str, str]] = {}
    for c in cities_raw:
        p_name = provs[c["provinceCode"]]
        c_name = p_name if (p_name in DIRECT_MUNICIPALITIES or c["name"] in ("市辖区", "县", "省直辖县级行政区划", "自治区直辖县级行政区划")) else c["name"]
        cities[c["code"]] = (p_name, c_name)

    areas_raw = json.loads((admin_dir / "areas.json").read_text(encoding="utf-8"))
    triples: list[tuple[str, str, str]] = []
    for a in areas_raw:
        c_info = cities.get(a["cityCode"])
        if c_info is None:
            p_name = provs.get(a["provinceCode"], "")
            c_name = p_name
        else:
            p_name, c_name = c_info
        if c_name == p_name and p_name not in DIRECT_MUNICIPALITIES:
            c_name = a["name"]
        triples.append((p_name, c_name, a["name"]))

    triples.extend(_HK_MACAU_TW)
    return triples


def _rand_digits(rng: random.Random, n: int) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def _make_phone(rng: random.Random, mode: str) -> tuple[str, str]:
    """Return (raw_phone_in_text, canonical_phone)."""
    if mode == "standard":
        prefix = rng.choice(["130", "131", "135", "136", "137", "138", "139", "150", "151", "158", "159", "180", "186", "188", "189", "191", "198", "199"])
        canon = prefix + _rand_digits(rng, 8)
        return canon, canon
    if mode == "virtual_noisy":
        prefix = rng.choice(["170", "171", "165", "167", "162", "192", "195"])
        canon = prefix + _rand_digits(rng, 8)
        return corrupt_phone_to_noisy(canon, rng), canon
    if mode == "v700_ext":
        main = "700" + _rand_digits(rng, rng.choice([8, 9, 10]))
        if rng.random() < 0.7:
            ext = _rand_digits(rng, 4)
            canon = f"{main}-{ext}"
        else:
            canon = main
        return corrupt_phone_to_noisy(canon, rng), canon
    if mode == "mobile_ext":
        prefix = rng.choice(["138", "139", "150", "186", "170", "171", "9501"])
        main = prefix + _rand_digits(rng, 8 if len(prefix) == 3 else 7)
        ext = _rand_digits(rng, 4)
        canon = f"{main}-{ext}"
        return corrupt_phone_to_noisy(canon, rng), canon
    if mode == "landline":
        area = rng.choice(["010", "021", "020", "0755", "0571", "028", "025"])
        host = _rand_digits(rng, 8)
        if rng.random() < 0.5:
            ext = _rand_digits(rng, 3)
            canon = f"{area}-{host}-{ext}"
            conn = rng.choice(["-", " 转 ", "分机", "#"])
            sep = rng.choice(["-", " ", ""])
            raw = f"{area}{sep}{host}{conn}{ext}"
        else:
            canon = f"{area}-{host}"
            raw = f"{area}{rng.choice(['-', ' ', '－'])}{host}"
        return raw, canon
    if mode == "service_400":
        canon = rng.choice(["400", "800"]) + _rand_digits(rng, 7)
        raw = f"{canon[:3]}-{canon[3:6]}-{canon[6:]}" if rng.random() < 0.6 else f"{canon[:3]} {canon[3:6]} {canon[6:]}"
        return raw, canon
    # mobile_corrupted
    prefix = rng.choice(["138", "139", "150", "186", "199", "176"])
    canon = prefix + _rand_digits(rng, 8)
    return corrupt_phone_to_noisy(canon, rng), canon


_ROAD_PREFIXES = [
    "高新", "中关村", "人民", "解放", "和平", "文化", "清华", "五四", "长虹", "复兴",
    "华兴", "金光", "庆阳", "中山", "建设", "科技", "滨海", "长江", "长安", "天府",
    "芙蓉", "延安", "建国", "碧波", "文三", "文二", "学院", "知春", "朝阳", "望京",
    "科苑", "深南", "北环", "南山", "前海", "滨江", "江南", "淮海", "南京", "世纪",
    "东方", "华夏", "博爱", "信义", "忠孝", "敦化", "光复", "新华", "东风", "青年",
    "红旗", "胜利", "团结", "光明", "银海", "金沙", "翠湖", "龙翔", "凤起", "春风",
]
_ROAD_MID = ["", "", "", "南", "北", "东", "西", "中", "南一", "北二", "东三", "中二", "三", "五"]
_ROAD_SUFFIXES = ["路", "路", "大道", "大街", "街", "道", "马路", "北段", "南段", "西段"]

_PARK_PREFIXES = [
    "东部", "西部", "南部", "北部", "张江", "中关村", "天府", "光谷", "滨海", "前海",
    "高新", "临港", "漕河泾", "未来", "智慧", "数字", "创意", "国际", "金融", "商务",
    "世纪", "现代", "环球", "万科", "保利", "华润", "绿地", "龙湖", "招商", "恒大",
    "星河", "云谷", "梦想", "启迪", "联东", "金地", "碧桂园", "阳光", "锦绣", "翡翠",
]
_PARK_TYPES = [
    "软件园", "科技园", "高科技园区", "创业园", "产业园", "工业园", "现代城", "商业中心",
    "国际广场", "万达广场", "时代广场", "金融中心", "商务大厦", "科技大厦", "中心大厦",
    "花园", "小区", "公馆", "华府", "新村", "家园", "公寓", "中心", "大厦", "广场",
]
_EN_TAGS = ["SOHO", "CBD", "IT", "AI", "VIP", "A", "B", "C", "D", "E", "T1", "T2", "G1"]

_STREET_ROOTS = [
    "粤海", "望京", "中关村", "解放碑", "开源", "瓶窑", "广武门", "南街", "五道口",
    "西湖", "陆家嘴", "徐家汇", "天河", "车公庙", "高新", "梅林", "蛇口", "新街口",
    "夫子庙", "观前", "春熙路", "锦里", "光谷", "橘子洲", "和平", "团结", "振兴",
    "福山", "张江", "古荡", "翠苑", "三墩", "双井", "三里屯", "亚运村", "上地", "西二旗",
    "龙华", "民治", "坂田", "西乡", "沙井", "南头", "桂城", "大良", "虎门", "长安",
]


def _make_open_street(rng: random.Random) -> str:
    if rng.random() < 0.45:
        return rng.choice(_STREETS)
    root = rng.choice(_STREET_ROOTS)
    suffix = rng.choice(["街道", "街道", "街道", "镇", "乡", "里"])
    return f"{root}{suffix}"


def _make_open_road(rng: random.Random) -> str:
    if rng.random() < 0.35:
        return rng.choice(_ROADS)
    prefix = rng.choice(_ROAD_PREFIXES)
    mid = rng.choice(_ROAD_MID)
    suf = rng.choice(_ROAD_SUFFIXES)
    if suf.endswith("段"):
        return f"{prefix}大道{suf}"
    return f"{prefix}{mid}{suf}"


def _make_open_building(rng: random.Random) -> str:
    if rng.random() < 0.3:
        return rng.choice(_BUILDINGS)
    p = rng.choice(_PARK_PREFIXES)
    t = rng.choice(_PARK_TYPES)
    if rng.random() < 0.15:
        return f"{rng.choice(_EN_TAGS[:3])}{t}"
    return f"{p}{t}"


def _make_detail(rng: random.Random) -> str:
    """Generate diverse detail_address granularities so the model never hallucinates buildings/rooms."""
    road = _make_open_road(rng)
    num = rng.randint(1, 1899)
    style = rng.random()

    # 1. Short road + door number only (22%): e.g. "国贸大道88号", "天府大道北段18号"
    if style < 0.22:
        return f"{road}{num}号"

    # 2. Road + door + park/building name WITHOUT room/unit (28%): e.g. "建国路88号SOHO现代城", "文三路90号东部软件园"
    if style < 0.50:
        bldg = _make_open_building(rng)
        if rng.random() < 0.35:
            # Park before road: e.g. "张江高科技园区碧波路690号"
            return f"{bldg}{road}{num}号"
        tail = ""
        if rng.random() < 0.35:
            tail = rng.choice([
                f"{rng.choice(['A', 'B', 'C', 'D'])}座",
                f"{rng.randint(1, 30)}楼",
                f"{rng.randint(1, 15)}号楼",
                f"{rng.choice(['一', '二', '三'])}期",
            ])
        return f"{road}{num}号{bldg}{tail}"

    # 3. Lane/alley style (10%): e.g. "博爱三路108巷15弄8号", "和平路32弄6号3楼A座"
    if style < 0.60:
        lane = rng.randint(1, 320)
        sub = rng.randint(1, 45)
        door = rng.randint(1, 99)
        if rng.random() < 0.5:
            return f"{road}{lane}巷{sub}弄{door}号"
        return f"{road}{lane}弄{door}号{rng.randint(1, 18)}楼{rng.choice(['A座', 'B座', 'C座', ''])}"

    # 4. Full address with building + unit/room (40%)
    bldg = _make_open_building(rng)
    unit_part = rng.choice([
        f"{rng.randint(1, 12)}栋{rng.randint(1, 4)}单元",
        f"{rng.randint(1, 12)}号楼",
        f"{rng.choice(['A', 'B', 'C', 'D'])}座",
        f"{rng.randint(1, 20)}楼",
        "",
    ])
    room = f"{rng.randint(1, 28)}{rng.randint(1, 12):02d}室"
    return f"{road}{num}号{bldg}{unit_part}{room}"


def generate_sft_example(
    rng: random.Random,
    triples: list[tuple[str, str, str]],
    category: str,
    name_pool: list[str] | None,
) -> dict[str, Any]:
    prov, city, dist = rng.choice(triples)
    if category == "hk_macau_tw":
        prov, city, dist = rng.choice(_HK_MACAU_TW)
    elif category == "municipality":
        m_triples = [t for t in triples if t[0] in ("北京市", "天津市", "上海市", "重庆市")]
        prov, city, dist = rng.choice(m_triples)

    name = _sample_diverse_name(rng, name_pool)
    street = _make_open_street(rng) if rng.random() < 0.40 else ""
    detail = _make_detail(rng)

    # Default phone
    raw_phone, canon_phone = _make_phone(rng, "standard")
    think_trace: str | None = None
    trad_all = category == "traditional"

    # Build address display string (avoid duplicating province==city for municipalities in raw text most of the time)
    addr_prefix = f"{prov}{dist}" if prov == city else f"{prov}{city}{dist}"
    full_addr_clean = f"{addr_prefix}{street}{detail}"

    if category == "standard":
        postcode = _rand_digits(rng, 6)
        tmpl = rng.choice([
            f"收件人：{name}，电话：{raw_phone}，地址：{full_addr_clean}",
            f"收件人: {name} 电话: {raw_phone} 地址: {full_addr_clean}",
            f"{full_addr_clean}，{name}，{raw_phone}",
            f"姓名：{name} 手机：{raw_phone} 收货地址：{full_addr_clean}",
            f"{name} {raw_phone} {full_addr_clean}",
            f"{name}，{raw_phone}，{full_addr_clean}",
            f"{name}，{raw_phone}，{full_addr_clean}，邮编：{postcode}",
            f"【收货人】{name}【电话】{raw_phone}【地址】{full_addr_clean}",
            f"收件：{name} {raw_phone} {full_addr_clean}",
            f"{name}\n{raw_phone}\n{full_addr_clean}",
        ])
        raw_text = tmpl
    elif category == "free_format":
        # Diverse real-world unstructured formats (spaces, brackets, colons, newlines, postcodes, prefixes)
        if rng.random() < 0.4:
            raw_phone, canon_phone = _make_phone(rng, rng.choice(["mobile_corrupted", "v700_ext", "mobile_ext", "landline"]))
        postcode = _rand_digits(rng, 6)
        raw_text = rng.choice([
            f"{name} {raw_phone} {full_addr_clean}",
            f"{full_addr_clean} {name} {raw_phone}",
            f"{name} {raw_phone} {full_addr_clean} ({postcode})",
            f"{name}，{raw_phone}，{full_addr_clean}，邮编：{postcode}",
            f"收件人: {name} 电话: {raw_phone} 地址: {full_addr_clean}",
            f"【收货人】{name}【电话】{raw_phone}【地址】{full_addr_clean}",
            f"【收件人】{name} 【手机号】{raw_phone} 【收货地址】{full_addr_clean}",
            f"隐私号配送：{name} {raw_phone} {full_addr_clean}",
            f"收件：{name} {raw_phone} {full_addr_clean}",
            f"发货给{name}，{raw_phone}，{full_addr_clean}",
            f"收件人：{name}\n手机：{raw_phone}\n地址：{full_addr_clean}",
            f"{name}\n{raw_phone}\n{full_addr_clean}",
            f"收货人：{name}联系电话：{raw_phone}详细地址：{full_addr_clean}",
        ])
    elif category == "traditional":
        raw_text = to_traditional(f"收件人：{name}，电话：{raw_phone}，地址：{full_addr_clean}", "s2t")
    elif category == "trad_simp_mix":
        raw_text = (
            f"收件人：{to_traditional(name, 's2t')}，電話{raw_phone}，"
            f"地址：{prov}{city if prov != city else ''}{to_traditional(dist, 's2t')}"
            f"{street}{to_traditional(detail, 's2t')}，麻烦尽快发货谢谢。"
        )
    elif category == "fullwidth":
        raw_text = f"收货人：{name}，电话：{raw_phone}，收货地址：{full_addr_clean}".translate(_HALF_TO_FULL)
    elif category == "emoji":
        raw_text = f"📦收件人：{name} ☎️{raw_phone} 🏠{full_addr_clean} 🙏麻烦放前台✨"
    elif category == "special_symbols":
        # Contrastive decorative symbols (must be stripped, NOT kept as mask!)
        raw_phone, canon_phone = _make_phone(rng, "mobile_corrupted")
        raw_text = f"★收件人★【{name}】✨电话：{raw_phone} ◆地址：{full_addr_clean}★"
    elif category == "english_mix":
        raw_text = f"Name: {name} | Tel: {raw_phone} | Address: {full_addr_clean} (Express)"
    elif category == "incomplete_province":
        # Uniform policy: infer_from_geo_knowledge -> target still has canonical province!
        non_muni = [t for t in triples if t[0] not in DIRECT_MUNICIPALITIES]
        prov, city, dist = rng.choice(non_muni)
        full_addr_no_prov = f"{city}{dist}{street}{detail}"
        raw_text = f"寄给{name}，{raw_phone}，{full_addr_no_prov}"
    elif category == "incomplete_district":
        dist = ""
        street = ""
        addr_no_dist = f"{prov}{detail}" if prov == city else f"{prov}{city}{detail}"
        raw_text = f"帮我发{addr_no_dist}，收件人{name}，电话{raw_phone}"
    elif category == "typo":
        raw_addr = full_addr_clean
        applied = False
        for right, wrong in _TYPO_RULES:
            if right in raw_addr:
                raw_addr = raw_addr.replace(right, wrong, 1)
                applied = True
                if rng.random() < 0.65:
                    break
        if not applied:
            prov, city, dist = rng.choice([
                ("海南省", "海口市", "龙华区"),
                ("福建省", "福州市", "鼓楼区"),
                ("广东省", "深圳市", "南山区"),
                ("浙江省", "杭州市", "余杭区"),
                ("北京市", "北京市", "海淀区"),
            ])
            street = _make_open_street(rng) if rng.random() < 0.4 else ""
            detail = _make_detail(rng)
            raw_addr = f"{prov if prov == city else prov + city}{dist}{street}{detail}"
            for right, wrong in _TYPO_RULES:
                if right in raw_addr:
                    raw_addr = raw_addr.replace(right, wrong, 1)
                    if rng.random() < 0.5:
                        break
        if rng.random() < 0.35:
            raw_phone, canon_phone = _make_phone(rng, "mobile_corrupted")
        raw_text = rng.choice([
            f"寄到{raw_addr}，收件人{name}，电话{raw_phone}",
            f"发货给{name}，{raw_phone}，{raw_addr}",
            f"{name} {raw_phone} {raw_addr}",
        ])
        trad_all = rng.random() < 0.3
        if trad_all:
            raw_text = to_traditional(raw_text, "s2t")
    elif category == "glued_colloquial":
        raw_text = f"你好请寄个快递去{full_addr_clean}联系人{name}手机号{raw_phone}谢谢老板"
    elif category == "sender_interference":
        s_prov, s_city, s_dist = rng.choice(triples)
        s_name = rng.choice(_COMMON_NAMES)
        while s_name == name:
            s_name = rng.choice(_COMMON_NAMES)
        s_phone, _ = _make_phone(rng, "standard")
        s_addr = f"{s_prov if s_prov == s_city else s_prov + s_city}{s_dist}{_make_detail(rng)}"
        if rng.random() < 0.5:
            raw_text = f"寄件人：{s_name}，{s_phone}，{s_addr}；收件人：{name}，电话{raw_phone}，地址：{full_addr_clean}"
        else:
            raw_text = f"收件人信息：{name}，{raw_phone}，{full_addr_clean}。备注：发件人写我本人{s_name}，电话{s_phone}，地址{s_addr}。"
        if rng.random() < 0.25:
            think_trace = f"寄件人={s_name}排除;生效收件人={name}"
    elif category == "negation_override":
        o_prov, o_city, o_dist = rng.choice(triples)
        o_name = rng.choice(_COMMON_NAMES)
        while o_name == name:
            o_name = rng.choice(_COMMON_NAMES)
        s_name = rng.choice(_COMMON_NAMES)
        while s_name in (name, o_name):
            s_name = rng.choice(_COMMON_NAMES)
        s_phone, _ = _make_phone(rng, "standard")
        o_phone, _ = _make_phone(rng, rng.choice(["standard", "v700_ext", "mobile_ext"]))
        raw_phone, canon_phone = _make_phone(rng, rng.choice(["standard", "v700_ext", "mobile_ext"]))
        o_addr = f"{o_prov if o_prov == o_city else o_prov + o_city}{o_dist}{_make_detail(rng)}"
        tmpl = rng.choice([
            f"不要寄给{o_name}（{o_phone}，{o_addr}）了，改寄给{name}，电话{raw_phone}，地址{full_addr_clean}",
            f"之前发给{o_name}的取消，不要寄给她了，改成{name}，手机{raw_phone}，送到{full_addr_clean}",
            f"原收件人{o_name}（{o_phone}）失效，改联系{name}，{raw_phone}，地址：{full_addr_clean}",
            f"寄件人{s_name}{s_phone}。注意不要寄给{o_name}({o_phone}，{o_city}{o_dist})了，全部改成{name}收，虚拟号{raw_phone}，{full_addr_clean}",
        ])
        raw_text = tmpl
        if rng.random() < 0.35:
            think_trace = f"否定旧收件人={o_name};生效收件人={name}"
    elif category == "complex_phone":
        p_mode = rng.choice(["virtual_noisy", "v700_ext", "mobile_ext", "landline", "service_400", "mobile_corrupted"])
        raw_phone, canon_phone = _make_phone(rng, p_mode)
        postcode = _rand_digits(rng, 6)
        raw_text = rng.choice([
            f"收件人：{name}，电话：{raw_phone}，地址：{full_addr_clean}，邮编{postcode}",
            f"联系人{name} 隐私号{raw_phone} 送到{full_addr_clean}",
            f"隐私号配送：{name} {raw_phone} {full_addr_clean}",
            f"收件：{name} 固话 {raw_phone} {full_addr_clean}",
            f"{full_addr_clean} {name} 联系{raw_phone}",
            f"{name} {raw_phone} {full_addr_clean}",
        ])
    elif category == "masked_privacy":
        # Privacy masking with anti-hallucination: preserve '*' count and position, strip decorative '★'
        surname = name[0]
        stars = rng.choice(["*", "**"])
        canon_name = f"{surname}{stars}"
        raw_name = f"{to_traditional(surname, 's2t') if rng.random() < 0.35 else surname}{rng.choice(['*', '＊']) * len(stars)}"

        p_head = rng.choice(["138", "139", "186", "150", "700"])
        p_tail = _rand_digits(rng, 4)
        star_char = rng.choice(["*", "＊"])
        if rng.random() < 0.45:
            ext = _rand_digits(rng, 4)
            canon_phone = f"{p_head}****{p_tail}-{ext}"
            raw_phone = f"{p_head}{rng.choice(['-', ' ', ''])}{star_char * 4}{rng.choice(['-', ' ', ''])}{p_tail}{rng.choice(['转', '轉', '-', '#'])}{ext}"
        else:
            canon_phone = f"{p_head}****{p_tail}"
            raw_phone = f"{p_head}{rng.choice(['-', ' ', ''])}{star_char * 4}{rng.choice(['-', ' ', ''])}{p_tail}"

        road = rng.choice(_ROADS)
        if rng.random() < 0.6:
            room_num = f"{rng.randint(1, 20)}{rng.randint(1, 9):02d}室"
            detail = f"{road}****{room_num}"
            raw_detail = f"{road}{star_char * 4}{room_num}"
        else:
            bldg = rng.choice(["科技园B座", "创业园A座", "万达广场2栋"])
            detail = f"{road}{bldg}****"
            raw_detail = f"{road}{bldg}{star_char * 4}"

        name = canon_name
        raw_addr_str = f"{addr_prefix}{street}{raw_detail}"
        if rng.random() < 0.3:
            raw_text = f"★收件人：{raw_name}，電話：{raw_phone}，地址：{raw_addr_str}🙏"
        else:
            raw_text = f"收件人：{raw_name}，电话：{raw_phone}，地址：{raw_addr_str}"
    else:
        raw_text = f"收件人：{name}，电话：{raw_phone}，地址：{full_addr_clean}"

    target_src = {
        "recipient_name": name,
        "phone": canon_phone,
        "province": prov,
        "city": city,
        "district": dist,
        "street": street,
        "detail_address": detail,
    }
    # Preserve original traditional orthography in supervision (only typos are corrected).
    if trad_all:
        trad_fields = CANONICAL_FIELDS[0:1] + CANONICAL_FIELDS[2:]
    elif category == "trad_simp_mix":
        trad_fields = ("recipient_name", "district", "detail_address")
    else:
        trad_fields = ()
    for field in trad_fields:
        target_src[field] = to_traditional(target_src[field], "s2t")
    target = canonicalize_target_dict(target_src)
    row: dict[str, Any] = {
        "raw_text": raw_text,
        "target_json": target,
        "task_name": "recipient_extraction",
        "category": category,
        "missing_province_policy": "infer_from_geo_knowledge",
    }
    if think_trace is not None:
        row["think_trace"] = think_trace
    return row


def build_recipient_v2_splits(
    admin_dir: Path,
    out_dir: Path,
    n_train: int = 12000,
    n_val: int = 600,
    n_blind: int = 1200,
    seed: int = 2026,
    rebuild_train_only: bool = False,
) -> dict[str, Any]:
    rng = random.Random(seed)
    triples = load_admin_triples(admin_dir)

    categories = [
        ("standard", 8),
        ("free_format", 20),
        ("traditional", 8),
        ("trad_simp_mix", 7),
        ("fullwidth", 7),
        ("emoji", 6),
        ("special_symbols", 7),
        ("english_mix", 5),
        ("incomplete_province", 14),
        ("incomplete_district", 5),
        ("typo", 11),
        ("glued_colloquial", 7),
        ("sender_interference", 9),
        ("negation_override", 12),
        ("complex_phone", 18),
        ("masked_privacy", 16),
        ("municipality", 6),
        ("hk_macau_tw", 5),
    ]
    cat_names = [c for c, _ in categories]
    cat_weights = [w for _, w in categories]

    seen_raw: set[str] = set()
    out_dir.mkdir(parents=True, exist_ok=True)
    blind_path = out_dir / "blind_test.jsonl"
    val_path = out_dir / "val.jsonl"

    def _sample_rows(count: int, pool: list[str] | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        attempts = 0
        while len(out) < count and attempts < count * 5:
            attempts += 1
            cat = rng.choices(cat_names, weights=cat_weights, k=1)[0]
            ex = generate_sft_example(rng, triples, cat, pool)
            if ex["raw_text"] in seen_raw:
                continue
            seen_raw.add(ex["raw_text"])
            out.append(ex)
        return out

    if rebuild_train_only and blind_path.exists() and val_path.exists():
        blind_rows = [json.loads(l) for l in blind_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        val_rows = [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in blind_rows + val_rows:
            seen_raw.add(str(r.get("raw_text", "")))
        train_rows = _sample_rows(n_train, None)
    else:
        blind_pool = _COMMON_NAMES[:20] + _BLIND_RARE_NAMES
        blind_rows = _sample_rows(n_blind, blind_pool)
        val_rows = _sample_rows(n_val, None)
        train_rows = _sample_rows(n_train, None)
        with blind_path.open("w", encoding="utf-8") as fh:
            for r in blind_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    for llm_file in ("data/llm_gen/train_street.jsonl", "data/llm_gen/test_street.jsonl"):
        p = Path(llm_file)
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                item = json.loads(line)
                raw = str(item.get("raw_text") or item.get("text") or "").strip()
                if not raw or raw in seen_raw:
                    continue
                gt = canonicalize_target_dict(item.get("target_json") or item.get("ground_truth") or item)
                # Enforce direct municipality province == city
                if gt["province"] in DIRECT_MUNICIPALITIES:
                    gt["city"] = gt["province"]
                if not gt["province"]:
                    continue  # Skip any legacy row violating uniform infer_from_geo_knowledge policy
                seen_raw.add(raw)
                train_rows.append({
                    "raw_text": raw,
                    "target_json": gt,
                    "task_name": "recipient_extraction",
                    "category": str(item.get("category", "llm_street")),
                    "missing_province_policy": "infer_from_geo_knowledge",
                })

    # Verify zero exact or N-gram leakage between train/val and blind_test
    leaks = check_blind_test_leakage([r["raw_text"] for r in train_rows], blind_path, ngram_jaccard_threshold=0.8)
    if leaks:
        leak_indices = {lk["index"] for lk in leaks}
        train_rows = [r for i, r in enumerate(train_rows) if i not in leak_indices]
    val_leaks = check_blind_test_leakage([r["raw_text"] for r in val_rows], blind_path, ngram_jaccard_threshold=0.8)
    if val_leaks:
        leak_indices = {lk["index"] for lk in val_leaks}
        val_rows = [r for i, r in enumerate(val_rows) if i not in leak_indices]

    final_leaks = check_blind_test_leakage([r["raw_text"] for r in train_rows], blind_path, ngram_jaccard_threshold=0.8)
    assert len(final_leaks) == 0, f"Leakage still present: {len(final_leaks)}"

    for name, subset in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        with (out_dir / name).open("w", encoding="utf-8") as fh:
            for r in subset:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "policy": {
            "missing_province": "infer_from_geo_knowledge",
            "canonical_output": "preserve_original_orthography_correct_typos_7_field_json",
            "phone_extension_format": "<main>-<ext>",
            "mask_fidelity_target": 0.995,
            "disjoint_blind_rare_names": len(_BLIND_RARE_NAMES),
        },
        "counts": {
            "train": len(train_rows),
            "val": len(val_rows),
            "blind_test": len(blind_rows),
        },
        "sha256": {
            "train": file_sha256(out_dir / "train.jsonl"),
            "val": file_sha256(out_dir / "val.jsonl"),
            "blind_test": file_sha256(blind_path),
        },
        "train_blind_leaks": len(final_leaks),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_pretrain_corpus(
    admin_dir: Path,
    out_dir: Path,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build Stage-1 general Chinese + geographic hierarchy + held-out val & denoising eval corpus."""
    rng = random.Random(seed + 101)
    triples = load_admin_triples(admin_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. General Chinese prose, dialogues, coreference, negation, everyday logistics
    general_templates = [
        "今天天气晴朗，微风拂面，我们在公园里散步讨论人工智能与类脑神经网络的发展前景。",
        "中国地大物博，共有三十四个省级行政区，包括二十三个省、五个自治区、四个直辖市和两个特别行政区。",
        "快递物流网络覆盖全国城乡，从一线城市到偏远乡镇，包裹都能够准确高效地送达收件人手中。",
        "如果原定收件人临时出差无法签收，可以通知客服取消原地址并改寄到新的联系地址。",
        "不要把这份重要文件寄给原来的联系人了，她已经调离总部，请改寄给新任项目负责人。",
        "电商平台为了保护用户隐私，常常会对面单上的姓名、手机号码和门牌号进行星号脱敏处理。",
        "在处理脱敏文本时，必须保留原有的星号占位符，绝对不能凭空编造数字或姓名。",
        "虚拟运营商号段和七百开头的隐私中间号常带有分机号，拨打时需要输入主号与分机号。",
        "全角字符与繁体汉字在中文信息处理中很常见，经过语义理解可以准确还原为规范简体。",
        "语言模型通过阅读大量通用中文文本，逐步习得词汇搭配、语法结构、指代消解与逻辑推理能力。",
        "海马体负责快速记录新近发生的情景记忆，而新皮层则通过睡眠期巩固将知识沉淀为长期记忆。",
        "深度学习框架支持多种国产与国际加速硬件，通过批量张量并行计算显著提升训练吞吐量。",
        "请问这批货物什么时候能发出？如果明天上午能到深圳南山，请直接送到科技园前台签收。",
        "张先生昨天订购了两箱水果，原本打算寄往北京朝阳区，后来改口让快递员送到上海浦东新区。",
        "在日常交流中，人们经常省略省份名称，直接说出城市和区县，听者可以凭地理常识自然补全。",
    ]

    lines: list[str] = []
    # General Chinese sentences (~60%): rich recombinations of everyday prose, dialogue, coreference
    subjects = ["李明", "王敏", "张华", "陈晓", "林静", "周涛", "赵雪", "刘畅", "杨帆", "徐亮"]
    items = ["图书", "电脑配件", "茶叶", "水果", "合同文件", "实验器材", "日用品", "药品", "服装", "样品"]
    for _ in range(4000):
        base = rng.choice(general_templates)
        if rng.random() < 0.5:
            s1, s2 = rng.sample(subjects, 2)
            p1, c1, d1 = rng.choice(triples)
            p2, c2, d2 = rng.choice(triples)
            item = rng.choice(items)
            loc1 = f"{p1}{d1}" if p1 == c1 else f"{p1}{c1}{d1}"
            loc2 = f"{p2}{d2}" if p2 == c2 else f"{p2}{c2}{d2}"
            extra = rng.choice([
                f"{s1}从{loc1}寄出一箱{item}，目的地是{loc2}的{s2}。",
                f"原计划发往{loc1}的{item}暂时取消，不要寄给{s1}了，改发给{loc2}的{s2}。",
                f"{s1}问客服快递到哪里了，客服回复包裹已抵达{loc2}分拨中心，预计今日派送。",
                f"{c1}位于{p1}，下辖{d1}等多个区县，当地交通便利、商贸发达。",
            ])
            lines.append(extra)
        else:
            lines.append(base)

    # Geographic & administrative hierarchy knowledge covering ALL 34 provinces & 3000+ districts (~40% raw lines)
    for prov, city, dist in triples:
        street = rng.choice(_STREETS)
        if prov == city:
            lines.append(f"{prov}是直辖市或特别行政区，省市同名为{city}，下辖{dist}，常见街道包括{street}。")
        else:
            lines.append(f"{dist}隶属于{prov}{city}，标准行政区划写作{prov}{city}{dist}，省略省份时常写作{city}{dist}。")

    rng.shuffle(lines)
    val_lines = lines[:300]
    train_lines = lines[300:]

    train_path = out_dir / "pretrain_zh.txt"
    val_path = out_dir / "val_zh.txt"
    train_path.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    # Build held-out zero-shot denoising eval set (60 pairs: trad/fullwidth/typo/phone/mask)
    denoise_eval: list[dict[str, str]] = []
    for clean in val_lines[:30]:
        noisy = corrupt_chinese_text(clean, rng)
        if noisy == clean:
            noisy = to_traditional(clean, "s2t")
        denoise_eval.append({"noisy": noisy, "clean": clean, "kind": "text_denoise"})
    for noisy, clean in generate_synthetic_phone_and_mask_pairs(rng, count=30):
        denoise_eval.append({"noisy": noisy, "clean": clean, "kind": "phone_or_mask_denoise"})

    denoise_path = out_dir / "denoise_eval.jsonl"
    with denoise_path.open("w", encoding="utf-8") as fh:
        for row in denoise_eval:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "pretrain_lines": len(train_lines),
        "val_lines": len(val_lines),
        "denoise_eval_pairs": len(denoise_eval),
        "admin_triples_covered": len(triples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BioChain-Net V2.0 Pretrain & SFT Datasets")
    parser.add_argument("--admin-dir", default="data/admin")
    parser.add_argument("--recipient-out", default="data/recipient_v2")
    parser.add_argument("--pretrain-out", default="data/pretrain_corpus")
    parser.add_argument("--n-train", type=int, default=12000)
    parser.add_argument("--n-val", type=int, default=600)
    parser.add_argument("--n-blind", type=int, default=1200)
    parser.add_argument("--rebuild-train-only", action="store_true")
    args = parser.parse_args()

    sft_manifest = build_recipient_v2_splits(
        Path(args.admin_dir),
        Path(args.recipient_out),
        n_train=args.n_train,
        n_val=args.n_val,
        n_blind=args.n_blind,
        rebuild_train_only=args.rebuild_train_only,
    )
    if args.rebuild_train_only:
        pretrain_stats = build_pretrain_corpus(Path(args.admin_dir), Path(args.pretrain_out))
        print(json.dumps({"sft_manifest": sft_manifest, "pretrain_stats": pretrain_stats}, ensure_ascii=False, indent=2))
        return
    pretrain_stats = build_pretrain_corpus(Path(args.admin_dir), Path(args.pretrain_out))
    print(json.dumps({"sft_manifest": sft_manifest, "pretrain_stats": pretrain_stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
