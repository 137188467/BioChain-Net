"""Augment `data/recipient_v4/train.jsonl` with real-world Taiwan/HK/Macau patterns
discovered by the 100-address HMT probe (zero overlap with the 100 probe lines or blind_test).

Covers 4 systematic gaps:
1. Taiwan leading 3-digit postcode + hyphenated 09xx-xxx-xxx phone + 5F-1 / 之X / B1 (1,500 rows)
2. Hong Kong omitted-island/region shorthand (`香港北角`->東區, `香港太古`->東區, `香港中環`->中西區,
   `香港銅鑼灣`->灣仔區, `九龍/新界` sub-districts, `（G/F）`/`（SF智能櫃#...）` retention) (1,200 rows)
3. Macau omitted-peninsula shorthand (`澳門新口岸/高士德/荷蘭園/黑沙環/祐漢/俾利喇/提督馬路/皇朝區/
   下環/草堆街/水坑尾/南灣` -> `city="澳門半島", district=""`, `（R/C）` retention, `（999078）` removal) (1,000 rows)
4. Hong Kong & Macau pure English / Portuguese addresses (`Flat A, 18/F, ... HK/Kowloon/NT`,
   `Av. da ... / Rua de ... Macau/MO`) (800 rows)
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.sft_dataset import check_blind_test_leakage

TW_LOCS = [
    ("100", "台北市", "中正區", ["忠孝西路一段", "羅斯福路一段", "杭州南路一段", "仁愛路二段"]),
    ("104", "台北市", "中山區", ["松江路", "復興北路", "林森北路", "長安東路二段"]),
    ("105", "台北市", "松山區", ["南京東路五段", "八德路三段", "敦化北路", "光復北路"]),
    ("106", "台北市", "大安區", ["信義路四段", "和平東路二段", "敦化南路一段", "復興南路二段"]),
    ("110", "台北市", "信義區", ["忠孝東路五段", "基隆路一段", "松高路", "光復南路"]),
    ("111", "台北市", "士林區", ["中山北路六段", "中正路", "天母西路", "承德路四段"]),
    ("112", "台北市", "北投區", ["中央北路二段", "石牌路二段", "大業路", "致遠一路"]),
    ("200", "基隆市", "仁愛區", ["孝二路", "仁二路", "愛一路", "忠一路"]),
    ("220", "新北市", "板橋區", ["中山路一段", "縣民大道二段", "民生路三段", "新府路"]),
    ("231", "新北市", "新店區", ["北新路二段", "民權路", "建國路", "寶強路"]),
    ("234", "新北市", "永和區", ["中正路", "福和路", "竹林路", "自由街"]),
    ("235", "新北市", "中和區", ["中山路二段", "連城路", "中正路", "建一路"]),
    ("241", "新北市", "三重區", ["正義北路", "三和路四段", "重陽路三段", "集賢路"]),
    ("242", "新北市", "新莊區", ["思源路", "幸福路", "新泰路", "中華路二段"]),
    ("251", "新北市", "淡水區", ["中山北路一段", "學府路", "英專路", "淡金路"]),
    ("260", "宜蘭縣", "宜蘭市", ["中山路三段", "神農路二段", "復興路二段", "光復路"]),
    ("300", "新竹市", "東區", ["慈雲路", "公道五路二段", "民生路", "忠孝路"]),
    ("302", "新竹縣", "竹北市", ["文興路一段", "成功八路", "縣政二路", "福興東路"]),
    ("320", "桃園市", "中壢區", ["中央西路一段", "環北路", "新生路", "中華路一段"]),
    ("330", "桃園市", "桃園區", ["復興路", "大興西路二段", "經國路", "三民路三段"]),
    ("403", "台中市", "西區", ["美村路一段", "英才路", "向上路一段", "五權路"]),
    ("404", "台中市", "北區", ["中清路一段", "進化北路", "健行路", "崇德路一段"]),
    ("406", "台中市", "北屯區", ["文心路四段", "松竹路二段", "北屯路", "太原路三段"]),
    ("407", "台中市", "西屯區", ["市政路", "逢甲路", "青海路二段", "河南路三段"]),
    ("412", "台中市", "大里區", ["中興路二段", "德芳南路", "益民路二段", "大明路"]),
    ("500", "彰化縣", "彰化市", ["中正路二段", "中山路二段", "金馬路三段", "民族路"]),
    ("540", "南投縣", "南投市", ["復興路", "彰南路二段", "民族路", "中興路"]),
    ("600", "嘉義市", "西區", ["垂楊路", "友愛路", "興業西路", "博愛路二段"]),
    ("640", "雲林縣", "斗六市", ["民生南路", "中山路", "雲林路二段", "大學路三段"]),
    ("700", "台南市", "中西區", ["中正路", "西門路二段", "民生路一段", "健康路一段"]),
    ("701", "台南市", "東區", ["林森路一段", "崇學路", "裕農路", "東門路二段"]),
    ("710", "台南市", "永康區", ["中正南路", "中山南路", "復國一路", "大灣路"]),
    ("802", "高雄市", "苓雅區", ["四維三路", "中正二路", "青年一路", "和平一路"]),
    ("804", "高雄市", "鼓山區", ["明誠三路", "中華一路", "青海路", "裕誠路"]),
    ("806", "高雄市", "前鎮區", ["一心二路", "三多三路", "中華五路", "復興三路"]),
    ("813", "高雄市", "左營區", ["自由二路", "華夏路", "巨蛋路", "崇德路"]),
    ("900", "屏東縣", "屏東市", ["中正路", "自由路", "廣東路", "復興路"]),
    ("946", "屏東縣", "恆春鎮", ["中正路", "南門路", "省北路", "恆公路"]),
    ("950", "台東縣", "台東市", ["更生路", "新生路", "大同路", "正氣路"]),
    ("970", "花蓮縣", "花蓮市", ["中正路", "中華路", "林森路", "民國路"]),
]

HK_SHORTHAND = [
    ("香港", "香港島", "灣仔區", "灣仔", ["告士打道", "駱克道", "謝斐道", "莊士敦道"]),
    ("香港", "香港島", "灣仔區", "銅鑼灣", ["波斯富街", "怡和街", "百德新街", "渣甸街"]),
    ("香港", "香港島", "中西區", "中環", ["德輔道中", "干諾道中", "威靈頓街", "雲咸街"]),
    ("香港", "香港島", "中西區", "西營盤", ["皇后大道西", "高街", "正街", "第二街"]),
    ("香港", "香港島", "東區", "北角", ["渣華道", "電氣道", "七姊妹道", "馬寶道"]),
    ("香港", "香港島", "東區", "太古", ["太古城道", "太裕路", "康山道", "英皇道"]),
    ("香港", "香港島", "東區", "柴灣", ["柴灣道", "利眾街", "康民街", "盛泰道"]),
    ("香港島", "香港島", "南區", "香港仔", ["香港仔大道", "成都道", "湖北街", "東勝道"]),
    ("九龍", "九龍", "油尖旺區", "旺角", ["亞皆老街", "通菜街", "登打士街", "山東街"]),
    ("九龍", "九龍", "油尖旺區", "尖沙咀", ["彌敦道", "海防道", "加連威老道", "漆咸道南"]),
    ("九龍", "九龍", "油尖旺區", "油麻地", ["上海街", "碧街", "窩打老道", "文明里"]),
    ("九龍", "九龍", "油尖旺區", "佐敦", ["佐敦道", "白加士街", "吳松街", "寶靈街"]),
    ("九龍", "九龍", "九龍城區", "紅磡", ["德民街", "蕪湖街", "馬頭圍道", "船景街"]),
    ("九龍", "九龍", "九龍城區", "土瓜灣", ["土瓜灣道", "北帝街", "譚公道", "落山道"]),
    ("九龍", "九龍", "觀塘區", "觀塘", ["巧明街", "駿業街", "成業街", "鴻圖道"]),
    ("九龍", "九龍", "觀塘區", "九龍灣", ["宏照道", "常悅道", "臨興街", "啟祥道"]),
    ("九龍", "九龍", "黃大仙區", "鑽石山", ["彩虹道", "鳳德道", "大磡道", "龍翔道"]),
    ("九龍", "九龍", "深水埗區", "深水埗", ["荔枝角道", "元州街", "福榮街", "欽州街"]),
    ("九龍", "九龍", "深水埗區", "荔枝角", ["長義街", "長荔街", "青山道", "瓊林街"]),
    ("新界", "新界", "沙田區", "沙田", ["源禾路", "橫壆街", "大涌橋路", "沙田圍路"]),
    ("新界", "新界", "沙田區", "大圍", ["積存街", "美田路", "大圍道", "村南道"]),
    ("新界", "新界", "沙田區", "馬鞍山", ["西沙路", "鞍駿街", "馬鞍山路", "恆康街"]),
    ("新界", "新界", "沙田區", "石門", ["安睦街", "安麗街", "安心街", "安耀街"]),
    ("新界", "新界", "大埔區", "大埔", ["寶鄉街", "廣福道", "汀角路", "南運路"]),
    ("新界", "新界", "北區", "粉嶺", ["聯和道", "沙頭角公路", "馬適路", "新運路"]),
    ("新界", "新界", "北區", "上水", ["新豐路", "智昌路", "彩園路", "符興街"]),
    ("新界", "新界", "元朗區", "元朗", ["大棠路", "教育路", "朗日路", "鳳翔路"]),
    ("新界", "新界", "元朗區", "天水圍", ["天華路", "天瑞路", "天城路", "天湖路"]),
    ("新界", "新界", "屯門區", "屯門", ["杯渡路", "青海圍", "啟民徑", "鄉事會路"]),
    ("新界", "新界", "荃灣區", "荃灣", ["沙咀道", "眾安街", "大河道", "青山公路荃灣段"]),
    ("新界", "新界", "葵青區", "葵涌", ["葵涌道", "和宜合道", "大連排道", "葵富路"]),
    ("新界", "新界", "葵青區", "青衣", ["青衣鄉事會路", "擔桿山路", "楓樹窩路", "長安邨"]),
    ("新界", "新界", "西貢區", "將軍澳", ["寶康路", "唐德街", "重華路", "景嶺路"]),
    ("新界", "新界", "西貢區", "西貢", ["福民路", "親民街", "普通道", "市場街"]),
    ("新界", "新界", "離島區", "東涌", ["美東街", "文東路", "健東路", "迎禧路"]),
    ("新界", "新界", "離島區", "大嶼山", ["愉景灣道", "梅窩碼頭路", "大澳道", "東涌道"]),
]

MACAU_SHORTHAND = [
    ("澳門半島", ["南灣大馬路", "新口岸北京街", "高士德大馬路", "荷蘭園大馬路", "黑沙環馬路", "祐漢新村第一街", "俾利喇街", "提督馬路", "皇朝區馬濟時總督大馬路", "下環街", "草堆街", "水坑尾街", "雅廉訪大馬路", "美副將大馬路", "士多鳥拜斯大馬路", "新馬路", "十月初五日街"]),
    ("氹仔", ["孫逸仙博士大馬路", "基馬拉斯大馬路", "柯維納馬路", "望德聖母灣大馬路", "哥英布拉街", "廣東大馬路", "南京街", "成都街", "布拉干薩街", "奧林匹克大馬路"]),
    ("路環", ["石排灣馬路", "竹灣馬路", "恩尼斯總統前地", "十月初五馬路", "黑沙馬路"]),
]

NAMES_TRAD = [
    "陳冠廷", "林佳樺", "張祐誠", "王詩婷", "李柏翰", "黃郁雯", "吳承恩", "劉品妍",
    "蔡宗霖", "楊宜蓁", "許家銘", "鄭雅筑", "謝宇軒", "郭欣怡", "洪偉哲", "邱子涵",
    "曾俊維", "廖亭妤", "賴冠宇", "徐千惠", "周彥宏", "葉庭瑜", "蘇柏均", "莊雅惠",
    "呂宗穎", "江品萱", "何承祐", "羅心瑜", "高誌遠", "蕭佩蓉", "潘建廷", "簡韻如",
    "陳太", "黃生", "林小姐", "張先生", "李生", "梁小姐", "鄭太", "吳先生",
]

REMARKS_DROP = [
    "", "", "", "",
    "（管理室代收）", "（順豐站代收）", "（放門口致電）", "（致電再送）",
    "（工作日收）", "（閣樓旁）", "（999078）", "（999077）",
]


def _gen_tw_rows(rng: random.Random, count: int) -> list[dict]:
    rows = []
    for _ in range(count):
        name = rng.choice(NAMES_TRAD[:32])
        p4 = f"09{rng.randint(10, 89)}"
        m3 = f"{rng.randint(100, 999)}"
        t3 = f"{rng.randint(100, 999)}"
        phone_raw = f"{p4}-{m3}-{t3}" if rng.random() < 0.8 else f"{p4} {m3} {t3}"
        phone_clean = f"{p4}{m3}{t3}"
        pc, city, dist, roads = rng.choice(TW_LOCS)
        road = rng.choice(roads)
        num = rng.randint(2, 680)
        lane_part = f"{rng.randint(1, 350)}巷" if rng.random() < 0.35 else ""
        alley_part = f"{rng.randint(1, 45)}弄" if (lane_part and rng.random() < 0.5) else ""
        fl_style = rng.random()
        if fl_style < 0.35:
            floor = f"{rng.randint(1, 22)}樓之{rng.randint(1, 8)}"
        elif fl_style < 0.55:
            floor = f"{rng.randint(1, 20)}F-{rng.randint(1, 6)}"
        elif fl_style < 0.70:
            floor = f"之{rng.randint(1, 5)} {rng.randint(1, 15)}F"
        elif fl_style < 0.80:
            floor = f"B{rng.randint(1, 2)}"
        else:
            floor = f"{rng.randint(1, 18)}樓"
        detail = f"{road}{lane_part}{alley_part}{num}號{floor}"
        rem = rng.choice(REMARKS_DROP)
        raw = f"{name}, {phone_raw}, {pc} {city}{dist}{detail}{rem}"
        rows.append({
            "raw_text": raw,
            "target_json": {
                "recipient_name": name,
                "phone": phone_clean,
                "province": "台灣省",
                "city": city,
                "district": dist,
                "street": "",
                "detail_address": detail,
            },
            "task_name": "recipient_extraction",
            "category": "v4_tw_leading_postcode",
        })
    return rows


def _gen_hk_rows(rng: random.Random, count: int) -> list[dict]:
    bldgs = ["商業中心", "大廈", "廣場", "工業大廈", "中心", "花園", "邨和興樓"]
    rows = []
    for _ in range(count):
        name = rng.choice(NAMES_TRAD)
        p1 = f"{rng.choice([5, 6, 9])}{rng.randint(100, 999)}"
        p2 = f"{rng.randint(1000, 9999)}"
        phone_clean = f"{p1}{p2}"
        phone_raw = f"+852 {p1} {p2}" if rng.random() < 0.3 else f"{p1} {p2}"
        prefix, city, dist, sub, roads = rng.choice(HK_SHORTHAND)
        road = rng.choice(roads)
        num = rng.randint(1, 520)
        bldg = f"{rng.choice(['恒生', '嘉華', '永利', '新鴻基', '金門', '海景', '美華'])}{rng.choice(bldgs)}"
        unit_style = rng.random()
        if unit_style < 0.25:
            unit = f"{rng.randint(1, 30)}樓{rng.randint(101, 2812)}室"
        elif unit_style < 0.45:
            unit = f"{rng.choice(['A', 'B', 'C'])}座{rng.randint(2, 25)}樓{rng.choice(['A', 'B', 'C', 'D', 'F'])}室"
        elif unit_style < 0.65:
            unit = f"地下（G/F）{rng.choice(['鋪面', 'G12室', '3號舖'])}"
        elif unit_style < 0.80:
            unit = f"{rng.randint(1, 5)}樓{rng.randint(101, 399)}號舖"
        else:
            unit = f"{rng.randint(2, 18)}樓（SF智能櫃#HK{rng.randint(1000, 9999)}）"
        detail = f"{sub}{road}{num}號{bldg}{unit}"
        rem = rng.choice(REMARKS_DROP)
        raw = f"{name}, {phone_raw}, {prefix}{detail}{rem}"
        rows.append({
            "raw_text": raw,
            "target_json": {
                "recipient_name": name,
                "phone": phone_clean,
                "province": "香港特別行政區",
                "city": city,
                "district": dist,
                "street": "",
                "detail_address": detail,
            },
            "task_name": "recipient_extraction",
            "category": "v4_hk_shorthand_subdistrict",
        })
    return rows


def _gen_macau_rows(rng: random.Random, count: int) -> list[dict]:
    bldgs = ["商業中心", "大廈", "花園", "廣場", "工業大廈", "豪庭"]
    rows = []
    for _ in range(count):
        name = rng.choice(NAMES_TRAD[:32])
        p1 = f"6{rng.randint(200, 899)}"
        p2 = f"{rng.randint(1000, 9999)}"
        phone_clean = f"{p1}{p2}"
        phone_raw = f"+853 {p1} {p2}" if rng.random() < 0.3 else f"{p1} {p2}"
        city, streets = rng.choice(MACAU_SHORTHAND)
        st = rng.choice(streets)
        num = rng.randint(10, 450)
        bldg = f"{rng.choice(['濠江', '永安', '利盈', '南暉', '中華', '通利', '廣福'])}{rng.choice(bldgs)}"
        if rng.random() < 0.25:
            unit = f"地下（R/C）{rng.choice(['A鋪', 'B鋪', 'C1'])}"
        else:
            unit = f"{rng.randint(2, 22)}樓{rng.choice(['A座', 'B室', 'C座', 'D室', 'E室', 'F座'])}"
        detail = f"{st}{num}號{bldg}{unit}"
        rem = rng.choice(REMARKS_DROP)
        # Omit "半島" 75% of the time for 澳門半島 so model learns `澳門 + street -> 澳門半島`
        if city == "澳門半島" and rng.random() < 0.75:
            prefix = "澳門"
        elif city == "澳門半島":
            prefix = "澳門半島"
        else:
            prefix = f"澳門{city}"
        dist = "聖方濟各堂區" if city == "路環" else ""
        raw = f"{name}, {phone_raw}, {prefix}{detail}{rem}"
        rows.append({
            "raw_text": raw,
            "target_json": {
                "recipient_name": name,
                "phone": phone_clean,
                "province": "澳門特別行政區",
                "city": city,
                "district": dist,
                "street": "",
                "detail_address": detail,
            },
            "task_name": "recipient_extraction",
            "category": "v4_macau_shorthand",
        })
    return rows


def _gen_en_pt_hmt_rows(rng: random.Random, count: int) -> list[dict]:
    hk_en = [
        ("香港島", "中西區", "Pok Fu Lam Road", "HK"),
        ("香港島", "灣仔區", "Hennessy Road, Wan Chai", "HK"),
        ("九龍", "觀塘區", "Laguna City, Kwun Tong", "Kowloon"),
        ("九龍", "油尖旺區", "Nathan Road, Mong Kok", "Kowloon"),
        ("新界", "葵青區", "Metroplaza Tower 1, Kwai Fong", "NT"),
        ("新界", "沙田區", "New Town Plaza, Sha Tin", "NT"),
    ]
    mo_pt = [
        ("澳門半島", "", "Av. da Praia Grande", "Edif. Comercial", "Macau"),
        ("澳門半島", "", "Rua de Pequim", "Centro Financeiro de Macau", "MO"),
        ("澳門半島", "", "Av. de Almeida Ribeiro", "Edif. Tai Fung", "Macau"),
        ("氹仔", "", "Av. Dr. Sun Yat-Sen", "Taipa Plaza", "Macau"),
    ]
    rows = []
    for _ in range(count):
        name = rng.choice(NAMES_TRAD)
        if rng.random() < 0.6:
            p1 = f"{rng.choice([5, 6, 9])}{rng.randint(100, 999)}"
            p2 = f"{rng.randint(1000, 9999)}"
            phone_clean = f"{p1}{p2}"
            city, dist, place, suffix = rng.choice(hk_en)
            unit = f"Flat {rng.choice(['A','B','C','D'])}, {rng.randint(3,28)}/F, Block {rng.randint(1,6)}" if rng.random() < 0.6 else f"Unit {rng.randint(101,2508)}, {rng.randint(2,25)}/F"
            num = rng.randint(10, 380)
            detail = f"{unit}, {num} {place}" if "Road" in place else f"{unit}, {place}"
            raw = f"{name}, {p1} {p2}, {detail}, {suffix}"
            rows.append({
                "raw_text": raw,
                "target_json": {
                    "recipient_name": name,
                    "phone": phone_clean,
                    "province": "香港特別行政區",
                    "city": city,
                    "district": dist,
                    "street": "",
                    "detail_address": detail,
                },
                "task_name": "recipient_extraction",
                "category": "v4_hk_english_addr",
            })
        else:
            p1 = f"6{rng.randint(200, 899)}"
            p2 = f"{rng.randint(1000, 9999)}"
            phone_clean = f"{p1}{p2}"
            city, dist, road, bldg, suffix = rng.choice(mo_pt)
            num = rng.randint(10, 699)
            fl = f"{rng.randint(2, 20)}/F {rng.choice(['A', 'B', 'C', 'D'])}"
            detail = f"{road}, No. {num}, {bldg}, {fl}"
            raw = f"{name}, {p1} {p2}, {detail}, {suffix}"
            rows.append({
                "raw_text": raw,
                "target_json": {
                    "recipient_name": name,
                    "phone": phone_clean,
                    "province": "澳門特別行政區",
                    "city": city,
                    "district": dist,
                    "street": "",
                    "detail_address": detail,
                },
                "task_name": "recipient_extraction",
                "category": "v4_macau_pt_addr",
            })
    return rows


def main() -> None:
    train_path = ROOT / "data" / "recipient_v4" / "train.jsonl"
    blind_path = ROOT / "data" / "recipient_v2_preserve_fixed" / "blind_test.jsonl"
    rng = random.Random(20261219)

    existing = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Remove any previous run of these 4 categories so script is idempotent
    new_cats = {"v4_tw_leading_postcode", "v4_hk_shorthand_subdistrict", "v4_macau_shorthand", "v4_hk_english_addr", "v4_macau_pt_addr"}
    existing = [r for r in existing if r.get("category") not in new_cats]

    aug = (
        _gen_tw_rows(rng, 1500)
        + _gen_hk_rows(rng, 1200)
        + _gen_macau_rows(rng, 1000)
        + _gen_en_pt_hmt_rows(rng, 800)
    )
    leaks = check_blind_test_leakage([r["raw_text"] for r in aug], blind_path)
    if leaks:
        leak_idx = {l["index"] for l in leaks}
        aug = [r for i, r in enumerate(aug) if i not in leak_idx]
        print(f"[V4 HMT Aug] Filtered {len(leak_idx)} blind_test overlaps.")

    merged = existing + aug
    rng.shuffle(merged)
    with train_path.open("w", encoding="utf-8") as fh:
        for row in merged:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[OK] Updated {train_path} -> total={len(merged)} (+{len(aug)} HMT real-format rows, 0 leaks)")


if __name__ == "__main__":
    main()
