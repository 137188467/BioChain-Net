"""Build V4.1 real-world targeted augmentation pack on top of data/recipient_v4/train.jsonl.

Targets the 6 concrete gaps discovered during the 1,253-sample 31-province/351-city
real-world stress test + blind_test v2_000262 + HMT English apostrophe probe:
  1. v41_direct_district   (3,000 rows): Missing province & city, starting directly with district/county/county-level city.
  2. v41_landline_4digit   (1,500 rows): 4-digit area code landlines (7-digit & 8-digit local, with/without ext), preserving '-'.
  3. v41_abbr_adjacent     (1,200 rows): Abbreviated province/city directly adjacent to district/new area (no 省/市 suffix).
  4. v41_collision_surname (  800 rows): Surnames that collide with geo/address tokens (区/省/市/路/庄/关/边/易/巴/买/冼/麦...).
  5. v41_fw_repeat_phone   (1,000 rows): Fullwidth consecutive & interleaved repeated-digit phones (fixes v2_000262).
  6. v41_en_apostrophe_hmt (  500 rows): HK/Macau English & Portuguese addresses with apostrophes (') and hyphens.
  7. v41_colloquial_prefix (1,000 rows): Colloquial prefix/suffix noise before/after 'name phone addr' (never copy prefix/suffix as name).

Idempotent: strips any prior `v41_*` rows before appending, enforces strict zero-leakage
against both `blind_test.jsonl` and `eval_user_mainland_10k.jsonl`, and re-compresses
`data/recipient_v4/train.jsonl.gz` for Colab A100 resume training.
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
from src.data.sft_dataset import CANONICAL_FIELDS, canonicalize_target_dict, check_blind_test_leakage

TRAIN_PATH = Path("data/recipient_v4/train.jsonl")
TRAIN_GZ_PATH = Path("data/recipient_v4/train.jsonl.gz")
BLIND_PATH = Path("data/recipient_v2_preserve_fixed/blind_test.jsonl")
USER_EVAL_PATH = Path("data/eval_user_mainland_10k.jsonl")
ADMIN_DIR = Path("data/admin")

_HALF_TO_FULL = str.maketrans(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-,.:()/",
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ－，．：（）／",
)

_COMMON_GIVEN = [
    "明远", "志强", "晓东", "文静", "丽娟", "建国", "振东", "俊峰", "晓敏", "明辉",
    "嘉豪", "静怡", "伟强", "淑芬", "海燕", "子轩", "雨桐", "浩然", "思涵", "佳琪",
    "志伟", "国强", "秀英", "桂兰", "永强", "红梅", "国庆", "建华", "玉兰", "春梅",
    "志远", "晓燕", "丽娜", "文博", "宇航", "欣怡", "诗涵", "明珠", "承翰", "柏宇",
]
_COMMON_SURNAMES = list("陈林黄张李王吴刘蔡杨许郑谢郭洪邱曾廖赖徐周叶苏庄吕江何罗高萧潘简朱钟施沈彭范涂游赵钱孙周郑王冯褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮卞齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍虞万支柯昝管卢莫经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉钮龚程嵇邢滑裴陆荣翁荀羊於惠甄曲家封芮羿储靳汲邴糜松井段富巫乌焦巴弓牧隗山谷车侯宓蓬全郗班仰秋仲伊宫宁仇栾暴甘钭厉戎祖武符刘景詹束龙叶幸司韶郜黎蓟薄印宿白怀蒲邰从鄂索咸籍赖卓蔺屠蒙池乔阴鬱胥能苍双闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍却璩桑桂濮牛寿通边扈燕冀郏浦尚农温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘匡国文寇广禄阙东欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空曾毋沙乜养鞠须丰巢关蒯相查后荆红游竺权逯盖益桓公")

_COLLISION_SURNAMES = [
    "区", "区", "区", "区", "区",  # High weight for Cantonese surname 区(ōu)
    "省", "市", "路", "庄", "关", "边", "城", "镇", "村", "街",
    "道", "楼", "房", "门", "桥", "港", "湾", "山", "海", "江",
    "河", "湖", "池", "田", "园", "苑", "易", "时", "巴", "买",
    "冼", "麦", "冉", "党", "滕", "佟", "曲", "焦", "郝", "魏",
]

_TITLES = ["先生", "女士", "小姐", "工", "老师", "经理", "哥", "师傅"]

_COLLOQUIAL_PREFIXES = [
    "请帮忙寄到以下地址：", "帮我发这个地址：", "麻烦寄到这里：", "地址：",
    "帮我发到：", "收货地址如下：", "发这个地址：", "寄这个地址就行：",
    "快递发这里：", "新地址：", "改一下地址：", "麻烦发这个：",
    "请发到这个地址：", "寄到这里谢谢：", "发货信息：", "收件信息：",
]
_COLLOQUIAL_SUFFIXES = [
    "", "", " 麻烦核对一下谢谢", " 辛苦加急发出", " 帮我发顺丰",
    " 收到回复一下", " 不要发错啦", " 尽快安排哈", " 谢谢老板",
    " 麻烦今天发出", " 急用谢谢",
]

_ROADS = [
    "中山路", "建设路", "解放路", "人民大道", "科技园南路", "和平路", "新华路", "文化路",
    "复兴路", "滨海大道", "长江路", "黄河路", "芙蓉中路", "天府大道", "建国门外大街",
    "南京西路", "前进西路", "工人北路", "南国东路", "宝安大道", "曹杨路", "荣华中路",
    "建新南路", "华强北路", "光谷大道", "学院路", "迎宾大道", "青年路", "振兴路", "兴业路",
]
_BUILDINGS = [
    "国贸写字楼", "恒隆广场", "万象汇", "万达广场", "时代广场", "国际中心", "科技大厦",
    "金融中心", "创业大厦", "软件园", "商业广场", "锦绣花园", "御景湾", "翡翠城",
    "悦府", "天悦城", "中银大厦", "保利中心", "绿地中心", "华润大厦", "嘉里中心",
    "招商大厦", "天虹商场旁大厦", "苏宁广场", "银泰城", "龙湖天街", "吾悦广场",
]

# 4-digit mainland area codes (diverse provinces & 7-digit vs 8-digit local lengths)
_AREA_CODES_4 = [
    ("0311", 8), ("0312", 7), ("0313", 7), ("0315", 7), ("0316", 7), ("0319", 7),
    ("0351", 7), ("0352", 7), ("0353", 7), ("0354", 7), ("0371", 8), ("0379", 8),
    ("0411", 8), ("0412", 7), ("0431", 8), ("0432", 8), ("0434", 7), ("0451", 8),
    ("0452", 7), ("0459", 7), ("0467", 7), ("0471", 7), ("0472", 7), ("0473", 7),
    ("0510", 8), ("0512", 8), ("0513", 8), ("0516", 8), ("0519", 8), ("0531", 8),
    ("0532", 8), ("0535", 7), ("0551", 8), ("0571", 8), ("0574", 8), ("0577", 8),
    ("0579", 8), ("0591", 8), ("0592", 7), ("0595", 8), ("0731", 8), ("0752", 7),
    ("0755", 8), ("0756", 7), ("0757", 8), ("0760", 8), ("0769", 8), ("0771", 7),
    ("0791", 8), ("0799", 7), ("0851", 8), ("0871", 8), ("0898", 8), ("0931", 7),
    ("0951", 7), ("0971", 7), ("0991", 7),
]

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

_PRIORITY_DIRECT_DISTRICTS = [
    ("北京市", "北京市", "海淀区"), ("北京市", "北京市", "西城区"), ("北京市", "北京市", "东城区"),
    ("北京市", "北京市", "丰台区"), ("北京市", "北京市", "大兴区"), ("北京市", "北京市", "昌平区"),
    ("北京市", "北京市", "顺义区"), ("北京市", "北京市", "通州区"), ("北京市", "北京市", "石景山区"),
    ("上海市", "上海市", "静安区"), ("上海市", "上海市", "徐汇区"), ("上海市", "上海市", "长宁区"),
    ("上海市", "上海市", "黄浦区"), ("上海市", "上海市", "杨浦区"), ("上海市", "上海市", "闵行区"),
    ("上海市", "上海市", "浦东新区"), ("上海市", "上海市", "嘉定区"), ("上海市", "上海市", "松江区"),
    ("上海市", "上海市", "宝山区"), ("上海市", "上海市", "虹口区"),
    ("天津市", "天津市", "滨海新区"), ("天津市", "天津市", "南开区"), ("天津市", "天津市", "河西区"),
    ("重庆市", "重庆市", "渝北区"), ("重庆市", "重庆市", "渝中区"), ("重庆市", "重庆市", "沙坪坝区"),
    ("重庆市", "重庆市", "南岸区"), ("重庆市", "重庆市", "九龙坡区"), ("重庆市", "重庆市", "两江新区"),
    ("广东省", "深圳市", "宝安区"), ("广东省", "深圳市", "南山区"), ("广东省", "深圳市", "福田区"),
    ("广东省", "深圳市", "罗湖区"), ("广东省", "深圳市", "龙岗区"), ("广东省", "深圳市", "龙华区"),
    ("广东省", "广州市", "天河区"), ("广东省", "广州市", "越秀区"), ("广东省", "广州市", "海珠区"),
    ("广东省", "广州市", "番禺区"), ("广东省", "广州市", "黄埔区"),
    ("广东省", "佛山市", "顺德区"), ("广东省", "佛山市", "南海区"), ("广东省", "佛山市", "禅城区"),
    ("江苏省", "苏州市", "昆山市"), ("江苏省", "苏州市", "张家港市"), ("江苏省", "苏州市", "常熟市"),
    ("江苏省", "苏州市", "太仓市"), ("江苏省", "苏州市", "吴江区"), ("江苏省", "苏州市", "姑苏区"),
    ("江苏省", "无锡市", "江阴市"), ("江苏省", "无锡市", "宜兴市"),
    ("浙江省", "金华市", "义乌市"), ("浙江省", "金华市", "东阳市"), ("浙江省", "金华市", "永康市"),
    ("浙江省", "杭州市", "余杭区"), ("浙江省", "杭州市", "萧山区"), ("浙江省", "杭州市", "滨江区"),
    ("浙江省", "杭州市", "西湖区"), ("浙江省", "宁波市", "慈溪市"), ("浙江省", "宁波市", "余姚市"),
    ("浙江省", "嘉兴市", "海宁市"), ("浙江省", "嘉兴市", "桐乡市"),
    ("福建省", "泉州市", "晋江市"), ("福建省", "泉州市", "石狮市"), ("福建省", "厦门市", "思明区"),
    ("四川省", "成都市", "武侯区"), ("四川省", "成都市", "锦江区"), ("四川省", "成都市", "成华区"),
    ("湖北省", "武汉市", "武昌区"), ("湖北省", "武汉市", "洪山区"), ("湖北省", "武汉市", "江汉区"),
    ("湖南省", "长沙市", "岳麓区"), ("湖南省", "长沙市", "雨花区"), ("湖南省", "长沙市", "芙蓉区"),
    ("陕西省", "西安市", "雁塔区"), ("陕西省", "西安市", "碑林区"), ("陕西省", "西安市", "未央区"),
    ("河南省", "郑州市", "金水区"), ("河南省", "郑州市", "中原区"),
    ("山东省", "青岛市", "市南区"), ("山东省", "青岛市", "崂山区"), ("山东省", "济南市", "历下区"),
]

# Contextual cues for famous ambiguous district names (朝阳区/普陀区/江北区)
_CONTEXTUAL_DIRECT_DISTRICTS = [
    ("北京市", "北京市", "朝阳区", ["建外街道", "三里屯街道", "望京街道", "朝外街道", "亚运村街道", "劲松街道", "酒仙桥街道", "双井街道"]),
    ("上海市", "上海市", "普陀区", ["真如镇街道", "长寿路街道", "曹杨新村街道", "长风新村街道", "宜川路街道", "甘泉路街道", "万里街道"]),
    ("重庆市", "重庆市", "江北区", ["观音桥街道", "五里店街道", "江北城街道", "石马河街道", "大石坝街道", "寸滩街道", "铁山坪街道"]),
]

_EN_APOSTROPHE_HMT = [
    # (province, city, district, building_or_road_templates)
    ("香港特别行政区", "香港岛", "中西区", [
        "The Belcher's, 89 Pok Fu Lam Road",
        "St. John's Building, 33 Garden Road, Central",
        "Prince's Building, 10 Chater Road, Central",
        "Queen's Road Central, No. {num} Central Tower",
        "King's Road, No. {num} Fortress Tower",
        "St. George's Building, 2 Ice House Street, Central",
        "The Queen's, 160 Queen's Road West",
        "Chater House, 8 Connaught Road Central",
    ]),
    ("香港特别行政区", "香港岛", "湾仔区", [
        "Jardine's Bazaar, No. {num} Causeway Bay",
        "St. Paul's Convent Road, No. {num} Causeway Bay",
        "Queen's Road East, No. {num} Hopewell Centre",
        "Lee Garden One, 33 Hysan Avenue, Causeway Bay",
        "Jardine's Lookout, {num} Perkins Road",
    ]),
    ("香港特别行政区", "九龙", "油尖旺区", [
        "St. Andrew's Place, {num} Nathan Road, Tsim Sha Tsui",
        "Harbour City, Ocean Centre, {num} Canton Road, TST",
        "King's Park Rise, No. {num} Homantin",
        "The Masterpiece, 18 Hanoi Road, Tsim Sha Tsui",
    ]),
    ("香港特别行政区", "九龙", "观塘区", [
        "Laguna City, Kwun Tong, Kowloon",
        "Millennium City 5, 418 Kwun Tong Road",
        "APM Tower, 418 Kwun Tong Road, Kowloon",
    ]),
    ("香港特别行政区", "新界", "葵青区", [
        "Metroplaza Tower {blk}, Kwai Fong, NT",
        "Maritime Square, 33 Tsing King Road, Tsing Yi",
    ]),
    ("澳门特别行政区", "澳门半岛", "", [
        "Av. da Praia Grande, No. {num}, Edif. Comercial Rodrigues, Macau",
        "Rua de Pequim No. {num}, Centro Financeiro de Macau, MO",
        "Av. Almeida Ribeiro, No. {num}, Edif. Tai Fung, Macau",
        "Rua do Campo, No. {num}, Edif. Comercial, Macau",
    ]),
    ("澳门特别行政区", "氹仔", "", [
        "Av. Dr. Sun Yat-Sen, No. {num}, Nova Taipa Gardens, Taipa, Macau",
        "Rua de Coimbra, No. {num}, Flower City, Taipa, MO",
    ]),
]


def _rand_name(rng: random.Random, collision: bool = False) -> str:
    if collision:
        sur = rng.choice(_COLLISION_SURNAMES)
    else:
        sur = rng.choice(_COMMON_SURNAMES)
    if rng.random() < 0.22:
        return sur + rng.choice(_TITLES)
    return sur + rng.choice(_COMMON_GIVEN)


def _rand_mobile(rng: random.Random) -> tuple[str, str]:
    p = rng.choice(["13", "14", "15", "16", "17", "18", "19"]) + "".join(str(rng.randint(0, 9)) for _ in range(9))
    style = rng.random()
    if style < 0.65:
        return p, p
    if style < 0.80:
        return f"{p[:3]}-{p[3:7]}-{p[7:]}", p
    if style < 0.90:
        return f"{p[:3]} {p[3:7]} {p[7:]}", p
    return f"+86 {p}", p


def _rand_detail(rng: random.Random) -> str:
    road = rng.choice(_ROADS)
    num = rng.randint(1, 1888)
    bldg = rng.choice(_BUILDINGS)
    tower = rng.choice(["A座", "B座", "C座", "1栋", "2号楼", "3栋", "T1座", "西塔", ""])
    unit = rng.choice(["1单元", "2单元", ""]) if "号楼" in tower or "栋" in tower else ""
    room = f"{rng.randint(1, 32)}{rng.randint(1, 12):02d}" + rng.choice(["室", ""])
    return f"{road}{num}号{bldg}{tower}{unit}{room}"


def _format_raw(rng: random.Random, name: str, raw_phone: str, raw_addr: str) -> str:
    pat = rng.randint(0, 5)
    if pat == 0:
        return f"收货人：{name}，电话：{raw_phone}，地址：{raw_addr}"
    if pat == 1:
        return f"{raw_addr} {name} {raw_phone}"
    if pat == 2:
        return f"{raw_phone} {name} {raw_addr}"
    if pat == 3:
        return f"{name}，{raw_phone}，{raw_addr}"
    if pat == 4:
        return f"收件人：{name}\n联系电话：{raw_phone}\n收货地址：{raw_addr}"
    return f"{raw_addr}，{name}，{raw_phone}"


def _make_row(raw_text: str, target: dict[str, str], category: str) -> dict[str, Any]:
    return {
        "raw_text": raw_text,
        "target_json": canonicalize_target_dict(target),
        "task_name": "recipient_extraction",
        "category": category,
        "missing_province_policy": "infer_from_geo_knowledge",
    }


def _gen_fw_repeat_phone(rng: random.Random) -> tuple[str, str]:
    """Generate fullwidth phone with 3..6 consecutive or interleaved repeated digits."""
    d = str(rng.randint(0, 9))
    mode = rng.random()
    if mode < 0.45:
        # Interleaved + 4-in-a-row like 15012111199
        prefix = rng.choice(["13", "15", "17", "18", "19"]) + str(rng.randint(0, 9))
        mid1 = d + str(rng.randint(0, 9))
        rep = d * rng.choice([3, 4, 5])
        tail_len = 11 - len(prefix) - len(mid1) - len(rep)
        if tail_len < 0:
            rep = d * (11 - len(prefix) - len(mid1))
            tail = ""
        else:
            t_d = str(rng.randint(0, 9))
            tail = (t_d * tail_len) if rng.random() < 0.5 else "".join(str(rng.randint(0, 9)) for _ in range(tail_len))
        p = (prefix + mid1 + rep + tail)[:11]
    elif mode < 0.80:
        # Straight 4..6 consecutive digits
        prefix = rng.choice(["13", "15", "17", "18", "19"]) + str(rng.randint(0, 9))
        rep_len = rng.choice([4, 4, 5, 6])
        pos = rng.randint(0, 8 - rep_len)
        rest = [str(rng.randint(0, 9)) for _ in range(8)]
        for k in range(pos, pos + rep_len):
            rest[k] = d
        p = prefix + "".join(rest)
    else:
        # Two blocks of repeated digits like 13666668888
        d2 = str((int(d) + rng.randint(1, 8)) % 10)
        p = rng.choice(["13", "15", "18", "19"]) + str(rng.randint(0, 9)) + d * 4 + d2 * 4
    return p.translate(_HALF_TO_FULL), p


def main() -> None:
    rng = random.Random(2026121941)
    triples, streets_map, _ = load_five_level_admin(ADMIN_DIR)

    # Identify globally unique district names across China so direct-district inference is unambiguous
    dist_to_triples: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for p, c, d in triples:
        if d:
            dist_to_triples[d].append((p, c, d))
    unique_triples = [ts[0] for d, ts in dist_to_triples.items() if len(ts) == 1]

    # Collect existing raw_texts from blind_test & user_eval to guarantee zero overlap
    forbidden_raws: set[str] = set()
    for fpath in (BLIND_PATH, USER_EVAL_PATH):
        if fpath.exists():
            for line in fpath.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    forbidden_raws.add(obj["raw_text"].strip())

    new_rows: list[dict[str, Any]] = []

    def add_if_clean(row: dict[str, Any]) -> bool:
        if row["raw_text"].strip() in forbidden_raws:
            return False
        new_rows.append(row)
        return True

    # ------------------------------------------------------------------
    # Pack 1: v41_direct_district (3,000 rows)
    # ------------------------------------------------------------------
    p1_count = 0
    while p1_count < 3000:
        r_pick = rng.random()
        if r_pick < 0.15:
            prov, city, dist, st_pool = rng.choice(_CONTEXTUAL_DIRECT_DISTRICTS)
            street = rng.choice(st_pool)
        elif r_pick < 0.65:
            prov, city, dist = rng.choice(_PRIORITY_DIRECT_DISTRICTS)
            st_list = streets_map.get((prov, city, dist), [])
            street = rng.choice(st_list) if st_list and rng.random() < 0.80 else ""
        else:
            prov, city, dist = rng.choice(unique_triples)
            st_list = streets_map.get((prov, city, dist), [])
            street = rng.choice(st_list) if st_list and rng.random() < 0.70 else ""
        detail = _rand_detail(rng)
        name = _rand_name(rng)
        raw_phone, norm_phone = _rand_mobile(rng)
        raw_addr = f"{dist}{street}{detail}"
        raw_text = _format_raw(rng, name, raw_phone, raw_addr)
        row = _make_row(
            raw_text,
            {
                "recipient_name": name,
                "phone": norm_phone,
                "province": prov,
                "city": city,
                "district": dist,
                "street": street,
                "detail_address": detail,
            },
            "v41_direct_district",
        )
        if add_if_clean(row):
            p1_count += 1

    # ------------------------------------------------------------------
    # Pack 2: v41_landline_4digit (1,500 rows)
    # ------------------------------------------------------------------
    p2_count = 0
    while p2_count < 1500:
        prov, city, dist = rng.choice(triples)
        st_list = streets_map.get((prov, city, dist), [])
        street = rng.choice(st_list) if st_list and rng.random() < 0.65 else ""
        detail = _rand_detail(rng)
        name = _rand_name(rng)
        area, loc_len = rng.choice(_AREA_CODES_4)
        local = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(loc_len - 1))
        has_ext = rng.random() < 0.30
        if has_ext:
            ext = str(rng.randint(10, 8999))
            norm_phone = f"{area}-{local}-{ext}"
            raw_phone = rng.choice([norm_phone, f"{area}-{local}转{ext}", f"({area}){local}-{ext}"])
        else:
            norm_phone = f"{area}-{local}"
            raw_phone = rng.choice([norm_phone, norm_phone, f"{area} {local}", f"({area}){local}"])
        if rng.random() < 0.35 and prov not in ("北京市", "上海市", "天津市", "重庆市"):
            raw_addr = f"{city}{dist}{street}{detail}"
        else:
            raw_addr = f"{prov}{'' if prov == city else city}{dist}{street}{detail}"
        raw_text = _format_raw(rng, name, raw_phone, raw_addr)
        row = _make_row(
            raw_text,
            {
                "recipient_name": name,
                "phone": norm_phone,
                "province": prov,
                "city": city,
                "district": dist,
                "street": street,
                "detail_address": detail,
            },
            "v41_landline_4digit",
        )
        if add_if_clean(row):
            p2_count += 1

    # ------------------------------------------------------------------
    # Pack 3: v41_abbr_adjacent (1,200 rows)
    # ------------------------------------------------------------------
    p3_count = 0
    while p3_count < 1200:
        prov, city, dist = rng.choice(triples)
        p_abbr = _PROVINCE_ABBR.get(prov, prov)
        st_list = streets_map.get((prov, city, dist), [])
        street = rng.choice(st_list) if st_list and rng.random() < 0.70 else ""
        detail = _rand_detail(rng)
        name = _rand_name(rng)
        raw_phone, norm_phone = _rand_mobile(rng)
        if prov == city:
            # Direct municipality: e.g. 天津滨海新区..., 重庆江北区..., 北京海淀中关村街道...
            d_short = dist[:-1] if (dist.endswith("区") and len(dist) >= 3 and rng.random() < 0.35) else dist
            raw_addr = f"{p_abbr}{d_short}{street}{detail}"
        else:
            c_short = city[:-1] if (city.endswith("市") and len(city) >= 3 and rng.random() < 0.65) else city
            d_short = dist[:-1] if (dist.endswith("区") and len(dist) >= 3 and rng.random() < 0.35) else dist
            raw_addr = f"{p_abbr}{c_short}{d_short}{street}{detail}"
        raw_text = _format_raw(rng, name, raw_phone, raw_addr)
        row = _make_row(
            raw_text,
            {
                "recipient_name": name,
                "phone": norm_phone,
                "province": prov,
                "city": city,
                "district": dist,
                "street": street,
                "detail_address": detail,
            },
            "v41_abbr_adjacent",
        )
        if add_if_clean(row):
            p3_count += 1

    # ------------------------------------------------------------------
    # Pack 4: v41_collision_surname (800 rows)
    # ------------------------------------------------------------------
    p4_count = 0
    while p4_count < 800:
        prov, city, dist = rng.choice(triples)
        st_list = streets_map.get((prov, city, dist), [])
        street = rng.choice(st_list) if st_list and rng.random() < 0.65 else ""
        detail = _rand_detail(rng)
        name = _rand_name(rng, collision=True)
        raw_phone, norm_phone = _rand_mobile(rng)
        raw_addr = f"{prov}{'' if prov == city else city}{dist}{street}{detail}"
        # Prefer unlabeled addr-first pattern where collision surname right after address is hardest
        if rng.random() < 0.55:
            raw_text = f"{raw_addr} {name} {raw_phone}"
        else:
            raw_text = _format_raw(rng, name, raw_phone, raw_addr)
        row = _make_row(
            raw_text,
            {
                "recipient_name": name,
                "phone": norm_phone,
                "province": prov,
                "city": city,
                "district": dist,
                "street": street,
                "detail_address": detail,
            },
            "v41_collision_surname",
        )
        if add_if_clean(row):
            p4_count += 1

    # ------------------------------------------------------------------
    # Pack 5: v41_fw_repeat_phone (1,000 rows)
    # ------------------------------------------------------------------
    p5_count = 0
    while p5_count < 1000:
        prov, city, dist = rng.choice(triples)
        st_list = streets_map.get((prov, city, dist), [])
        street = rng.choice(st_list) if st_list and rng.random() < 0.65 else ""
        detail = _rand_detail(rng)
        name = _rand_name(rng)
        fw_phone, norm_phone = _gen_fw_repeat_phone(rng)
        raw_detail = detail.translate(_HALF_TO_FULL) if rng.random() < 0.70 else detail
        raw_addr = f"{prov}{'' if prov == city else city}{dist}{street}{raw_detail}"
        raw_text = _format_raw(rng, name, fw_phone, raw_addr)
        row = _make_row(
            raw_text,
            {
                "recipient_name": name,
                "phone": norm_phone,
                "province": prov,
                "city": city,
                "district": dist,
                "street": street,
                "detail_address": detail,
            },
            "v41_fw_repeat_phone",
        )
        if add_if_clean(row):
            p5_count += 1

    # ------------------------------------------------------------------
    # Pack 6: v41_en_apostrophe_hmt (500 rows)
    # ------------------------------------------------------------------
    p6_count = 0
    while p6_count < 500:
        prov, city, dist, tmpls = rng.choice(_EN_APOSTROPHE_HMT)
        tmpl = rng.choice(tmpls)
        num = rng.randint(10, 680)
        blk = rng.choice(["1", "2", "3", "A", "B"])
        base_addr = tmpl.format(num=num, blk=blk)
        flat = rng.choice(["Flat A", "Flat B", "Flat C", "Flat D", "Unit 1203", "Unit 1502", "Room 805", "Suite 2108"])
        floor = f"{rng.randint(2, 38)}/F"
        tower = rng.choice([f", Tower {blk}", f", Block {blk}", ""])
        if "Macau" in base_addr or "MO" in base_addr:
            detail = f"{base_addr}, {floor} {rng.choice(['A', 'B', 'C', 'D'])}"
            p_raw = f"{rng.choice(['+853 ', ''])}6{rng.randint(200, 699)} {rng.randint(1000, 9999)}"
            p_norm = p_raw.replace("+853 ", "").replace(" ", "")
        else:
            detail = f"{flat}, {floor}{tower}, {base_addr}"
            p_raw = f"{rng.choice(['+852 ', ''])}{rng.choice(['5', '6', '9'])}{rng.randint(100, 999)} {rng.randint(1000, 9999)}"
            p_norm = p_raw.replace("+852 ", "").replace(" ", "")
        name = _rand_name(rng)
        raw_text = rng.choice([
            f"{name}, {p_raw}, {detail}",
            f"{name} {p_raw} {detail}",
            f"收件人：{name}，电话：{p_raw}，地址：{detail}",
        ])
        row = _make_row(
            raw_text,
            {
                "recipient_name": name,
                "phone": p_norm,
                "province": prov,
                "city": city,
                "district": dist,
                "street": "",
                "detail_address": detail,
            },
            "v41_en_apostrophe_hmt",
        )
        if add_if_clean(row):
            p6_count += 1

    # ------------------------------------------------------------------
    # Pack 7: v41_colloquial_prefix (1,000 rows)
    # ------------------------------------------------------------------
    p7_count = 0
    while p7_count < 1000:
        prov, city, dist = rng.choice(triples)
        st_list = streets_map.get((prov, city, dist), [])
        street = rng.choice(st_list) if st_list and rng.random() < 0.70 else ""
        detail = _rand_detail(rng)
        name = _rand_name(rng)
        raw_phone, norm_phone = _rand_mobile(rng)
        prefix = rng.choice(_COLLOQUIAL_PREFIXES)
        suffix = rng.choice(_COLLOQUIAL_SUFFIXES)
        raw_addr = f"{prov}{'' if prov == city else city}{dist}{street}{detail}"
        mode = rng.random()
        if mode < 0.65:
            # Core failure shape: prefix directly followed by Name Phone Address + suffix
            raw_text = f"{prefix}{name} {raw_phone} {raw_addr}{suffix}"
        elif mode < 0.85:
            raw_text = f"{prefix}{raw_addr} {name} {raw_phone}{suffix}"
        else:
            raw_text = f"{prefix}{raw_phone} {name} {raw_addr}{suffix}"
        row = _make_row(
            raw_text,
            {
                "recipient_name": name,
                "phone": norm_phone,
                "province": prov,
                "city": city,
                "district": dist,
                "street": street,
                "detail_address": detail,
            },
            "v41_colloquial_prefix",
        )
        if add_if_clean(row):
            p7_count += 1

    # Load existing train.jsonl (strip any previous v41_* rows for idempotency)
    base_rows: list[dict[str, Any]] = []
    for line in TRAIN_PATH.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        obj = json.loads(line)
        if str(obj.get("category", "")).startswith("v41_"):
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

    cats = Counter(r["category"] for r in new_rows)
    print(f"Base rows: {len(base_rows)}, Added V4.1 rows: {len(new_rows)}, Total: {len(merged)}")
    print("V4.1 breakdown:", dict(cats))
    print(f"Compressed: {TRAIN_GZ_PATH} ({TRAIN_GZ_PATH.stat().st_size / 1024 / 1024:.2f} MB)")
    print("Anti-leakage PASSED against both blind_test.jsonl and eval_user_mainland_10k.jsonl!")


if __name__ == "__main__":
    main()
