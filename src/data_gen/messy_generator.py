"""不规范收件人信息合成语料生成器。

覆盖全国 34 个省级行政区（含自治区、特别行政区、台湾省），叠加多类噪声：
繁体/繁简混排、emoji 表情、特殊符号、中英混排、全角字符、省份/区县缺失、
错别字、无标点粘连口语、寄件人干扰、否定改寄。金标按规范简体口径标注。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

from src.features.admin_divisions import ADMIN
from src.features.text_normalizer import to_traditional

SURNAMES = list("王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾萧田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤")
COMPOUND_SURNAMES = ["欧阳", "司马", "上官", "诸葛", "司徒", "皇甫", "尉迟", "公孙", "慕容", "长孙", "宇文", "轩辕", "令狐", "澹台", "宗政", "濮阳"]
GIVEN_NAMES = ["伟", "芳", "娜", "秀英", "敏", "静", "丽", "强", "磊", "军", "洋", "勇", "艳", "杰", "娟", "涛", "明", "超", "秀兰", "霞", "平", "刚", "桂英", "华", "建国", "建华", "文", "辉", "宇", "浩然", "子轩", "梓涵", "一诺", "欣怡", "清玄", "明月", "学森", "黛玉", "苏轼", "李白", "钱学森", "蹇彧", "禤靐", "彧", "赟", "曌", "翾", "睿", "鑫", "淼", "焱", "垚", "懿", "麟", "鹏", "鲲"]
RARE_NAMES = ["蹇彧", "禤靐", "宇文赟", "澹台明月", "欧阳修", "司马曌", "诸葛翾", "皇甫睿", "尉迟鑫", "公孙淼", "慕容焱", "长孙垚", "轩辕懿", "令狐麟", "宗政鹏", "濮阳鲲"]

STREETS = ["中山路", "解放大道", "人民路", "建设街", "和平路", "文化路", "科技大道", "高新南一道", "文一西路", "深南大道", "民族大道", "中关村南大街", "清华东路", "观日路", "干将东路", "软件园二期", "西溪园区", "特区报业大厦", "万象城", "科技广场"]
BUILDINGS = ["科技园", "软件园", "工业园", "创业园", "大厦", "广场", "中心", "小区", "花园", "苑", "村", "号楼", "座", "栋", "单元"]


def _phone(rng: random.Random) -> str:
    return "1" + rng.choice("35789") + "".join(rng.choice("0123456789") for _ in range(9))


def _name(rng: random.Random) -> str:
    if rng.random() < 0.18:
        return rng.choice(RARE_NAMES)
    if rng.random() < 0.12:
        return rng.choice(COMPOUND_SURNAMES) + rng.choice(GIVEN_NAMES)
    return rng.choice(SURNAMES) + rng.choice(GIVEN_NAMES)


def _detail(rng: random.Random) -> str:
    street = rng.choice(STREETS)
    num = rng.randint(1, 2000)
    building = rng.choice(BUILDINGS)
    bnum = rng.randint(1, 30)
    room = rng.randint(101, 2908)
    patterns = [
        f"{street}{num}号{building}{bnum}座{room}室",
        f"{street}{num}号{bnum}号楼{room}室",
        f"{street}{num}号{building}{bnum}栋{room}",
        f"{street}{num}号{bnum}单元{room}室",
        f"{street}{num}号{building}{room}室",
    ]
    return rng.choice(patterns)


def _base_fields(rng: random.Random, triple: Tuple[str, str, str]) -> Dict[str, str]:
    prov, city, dist = triple
    return {
        "recipient_name": _name(rng),
        "phone": _phone(rng),
        "province": prov,
        "city": city,
        "district": dist,
        "detail_address": _detail(rng),
    }


def _addr_str(f: Dict[str, str], with_prov: bool = True, with_dist: bool = True) -> str:
    parts = []
    if with_prov:
        parts.append(f["province"])
    # 直辖市 city==province，避免重复
    if f["city"] != f["province"]:
        parts.append(f["city"])
    if with_dist:
        parts.append(f["district"])
    parts.append(f["detail_address"])
    return "".join(parts)


# ---- 噪声变换 ----
EMOJIS = ["😀", "🙏", "👍", "🎉", "❤", "✨", "🌟", "😊", "🚚", "📦", "🔥", "💪", "🤝", "👌", "🎁"]
SPECIALS = ["★", "◆", "●", "○", "→", "≈", "～", "※", "§", "¤", "♂", "♀", "☞", "☜", "▪", "◈"]
TYPO_MAP = {"路": "陆", "号": "浩", "室": "市", "楼": "搂", "座": "坐", "栋": "冻", "区": "欧", "市": "事", "省": "生", "伟": "韦", "芳": "方", "明": "名", "华": "化", "强": "墙", "军": "君", "涛": "滔", "杰": "结", "静": "净", "敏": "民", "丽": "利", "艳": "燕", "霞": "侠", "平": "评", "刚": "钢", "辉": "灰", "宇": "雨", "浩": "号", "然": "燃", "轩": "宣", "涵": "寒", "诺": "若", "怡": "宜", "清": "青", "玄": "悬", "月": "岳", "学": "雪", "森": "深", "黛": "代", "玉": "遇", "苏": "酥", "李": "理", "白": "百", "钱": "前", "蹇": "赛", "彧": "或", "禤": "宣", "靐": "病", "赟": "斌", "曌": "照", "翾": "宣", "睿": "瑞", "鑫": "新", "淼": "渺", "焱": "炎", "垚": "尧", "懿": "意", "麟": "林", "鹏": "朋", "鲲": "昆"}


def _insert_between(rng: random.Random, text: str, tokens: List[str], prob: float = 0.5) -> str:
    out = []
    for ch in text:
        out.append(ch)
        if rng.random() < prob:
            out.append(rng.choice(tokens))
    return "".join(out)


def _typo(text: str, rng: random.Random, rate: float = 0.12) -> str:
    out = []
    for ch in text:
        if ch in TYPO_MAP and rng.random() < rate:
            out.append(TYPO_MAP[ch].strip())
        else:
            out.append(ch)
    return "".join(out)


def _trad_mix(text: str, rng: random.Random) -> str:
    trad = to_traditional(text)
    # 逐字随机保留简体或繁体
    return "".join(t if rng.random() < 0.5 else s for s, t in zip(text, trad))


def _fullwidth(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 33 <= code <= 126:
            out.append(chr(code + 0xFEE0))
        elif ch == " ":
            out.append("\u3000")
        else:
            out.append(ch)
    return "".join(out)


def render(category: str, f: Dict[str, str], rng: random.Random) -> Dict[str, str]:
    """按噪声类别渲染文本，返回 {text, gold...}（金标恒为规范简体）."""
    name, phone = f["recipient_name"], f["phone"]
    gold = dict(f)
    addr_full = _addr_str(f)

    if category == "standard":
        text = f"收件人：{name}，电话{phone}，地址：{addr_full}"
    elif category == "traditional":
        text = to_traditional(f"收件人：{name}，電話{phone}，地址：{addr_full}")
    elif category == "trad_simp_mix":
        text = _trad_mix(f"收件人：{name}，电话{phone}，地址：{addr_full}", rng)
    elif category == "emoji":
        text = _insert_between(rng, f"收件人{name}电话{phone}地址{addr_full}", EMOJIS, 0.35)
    elif category == "special_symbols":
        text = _insert_between(rng, f"收件人{name}电话{phone}地址{addr_full}", SPECIALS, 0.3)
    elif category == "english_mix":
        text = f"Name: {name}  Tel: {phone}  Address: {addr_full} (Building B)"
    elif category == "fullwidth":
        text = _fullwidth(f"收件人：{name}，电话{phone}，地址：{addr_full}")
    elif category == "incomplete_province":
        text = f"寄给{name}，{phone}，{_addr_str(f, with_prov=False)}"
    elif category == "incomplete_district":
        gold["district"] = ""
        text = f"收件人{name}，电话{phone}，{_addr_str(f, with_dist=False)}"
    elif category == "typo":
        text = _typo(f"收件人：{name}，电话{phone}，地址：{addr_full}", rng)
    elif category == "glued_colloquial":
        text = f"那个啥麻烦一下哈帮我发个快递呗收货人是{addr_full}{name}{phone}谢谢啦"
    elif category == "sender_interference":
        sender = _name(rng)
        sphone = _phone(rng)
        text = f"我是{sender}{sphone}，麻烦帮我寄个顺丰给{addr_full}的{name}，电话{phone}"
    elif category == "negation_override":
        old = _name(rng)
        ophone = _phone(rng)
        text = f"原本想寄给{old}{ophone}的，不要寄给她了，改发给{addr_full}的{name}，手机{phone}"
    else:
        text = f"收件人：{name}，电话{phone}，地址：{addr_full}"

    return {"text": text, **gold}


CATEGORIES = [
    "standard", "traditional", "trad_simp_mix", "emoji", "special_symbols",
    "english_mix", "fullwidth", "incomplete_province", "incomplete_district",
    "typo", "glued_colloquial", "sender_interference", "negation_override",
]


def generate(count: int = 12000, seed: int = 20261209) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    triples = ADMIN.all_city_district_pairs()
    rng.shuffle(triples)
    samples: List[Dict[str, str]] = []
    for i in range(count):
        triple = triples[i % len(triples)]
        category = CATEGORIES[i % len(CATEGORIES)]
        f = _base_fields(rng, triple)
        rec = render(category, f, rng)
        rec["id"] = f"gen_{i:06d}"
        rec["category"] = category
        rec["province_region"] = triple[0]
        samples.append(rec)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="生成不规范收件人识别语料")
    parser.add_argument("--count", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--out", type=str, default="data/eval_10k/messy_recipient_10k.jsonl")
    args = parser.parse_args()
    samples = generate(args.count, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    cats: Dict[str, int] = {}
    provs: set = set()
    for s in samples:
        cats[s["category"]] = cats.get(s["category"], 0) + 1
        provs.add(s["province_region"])
    print(json.dumps({
        "total": len(samples), "provinces_covered": len(provs),
        "per_category": cats, "out": str(out),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()