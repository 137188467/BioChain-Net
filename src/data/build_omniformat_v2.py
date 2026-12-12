"""Offline Builder for BioChain-Net V2.0 Stage-1 Pretrain Corpus V2 & Stage-2 Omniformat Open-Copy Dataset.

STRICT COMPLIANCE (CONSTRAINTS.md & biochain_net.md):
- Strictly offline under `src/data/`; NEVER imported by `src/model/` or `src/pipeline/infer.py`.
- Zero external pre-trained weights.
- Enforces:
  1. 180+ MB Stage-1 general Chinese + full 5-level NBS geography (41,352 streets) + CJK/POI + denoising corpus.
  2. 500-sample strictly disjoint `commercial_open_benchmark.jsonl` across 20 real-world commercial categories.
  3. ~90,000-sample `recipient_v2_omniformat` SFT dataset combining:
     - 5-level authentic administrative hierarchy
     - 10 commercial detail_address morphologies (enterprises, bare rooms, shops, hospitals/schools,
       Cainiao stations/lockers, rural villages, non-standard doors, intersections, masks)
     - 36% Open-Vocab Random GB2312 CJK Byte-Copy Pressure on `detail_address` & `street`
     - 8 real-world layout families (including 4-line split `所在地区` + `详细地址`, duplicated prefixes,
       order-ID/buyer-note/postcode distractor lines, all 6 unlabeled permutations, colloquial chat,
       dual sender/recipient, negation override)
  4. Zero exact or 5-gram Jaccard leakage against `blind_test.jsonl`, `user_hard_cases.jsonl`,
     and `commercial_open_benchmark.jsonl`; zero simplified->traditional label corruption.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
from typing import Any

from data._gen_commercial_aug import _REGIONS as HK_MACAU_TW_REGIONS, _local_phone
from data._migrate_preserve_trad import TRAD_CHARS, is_trad
from src.data.build_v2_datasets import (
    DIRECT_MUNICIPALITIES,
    _BLIND_RARE_NAMES,
    _COMMON_NAMES,
    _HALF_TO_FULL,
    _HK_MACAU_TW,
    _SIMP_TO_TRAD_EXT,
    _SURNAMES,
    _TRAIN_RARE_NAMES,
    _TYPO_RULES,
    _make_phone,
)
from src.data.noise_corruptor import corrupt_chinese_text, corrupt_phone_to_noisy, generate_synthetic_phone_and_mask_pairs
from src.data.sft_dataset import CANONICAL_FIELDS, canonicalize_target_dict, check_blind_test_leakage, file_sha256

# Function/stopword chars excluded from mined proper-noun stems
_STOP_CHARS = set(
    "的在是为有与和或了不从到往把被以于及等个些位处层这条那各某全该本其可由对将而并但如因所则却已曾又也还就只都更最很太非无没"
    "一二三四五六七八九十百千万亿零两上下左右前后里外内中大小多少长短高低新旧好坏快慢早晚男女老少人我你他她们它谁什哪怎几"
    "省市区县镇乡街道路巷弄号栋座幢楼室层单元组村屯旗州盟港澳台京津沪渝"
)

_PROVINCE_SHORT: dict[str, str] = {
    "北京市": "北京",
    "天津市": "天津",
    "上海市": "上海",
    "重庆市": "重庆",
    "河北省": "河北",
    "山西省": "山西",
    "辽宁省": "辽宁",
    "吉林省": "吉林",
    "黑龙江省": "黑龙江",
    "江苏省": "江苏",
    "浙江省": "浙江",
    "安徽省": "安徽",
    "福建省": "福建",
    "江西省": "江西",
    "山东省": "山东",
    "河南省": "河南",
    "湖北省": "湖北",
    "湖南省": "湖南",
    "广东省": "广东",
    "海南省": "海南",
    "四川省": "四川",
    "贵州省": "贵州",
    "云南省": "云南",
    "陕西省": "陕西",
    "甘肃省": "甘肃",
    "青海省": "青海",
    "台湾省": "台湾",
    "内蒙古自治区": "内蒙古",
    "广西壮族自治区": "广西",
    "西藏自治区": "西藏",
    "宁夏回族自治区": "宁夏",
    "新疆维吾尔自治区": "新疆",
    "香港特别行政区": "香港",
    "澳门特别行政区": "澳门",
}

_NAME_LABELS = ["收件人", "收货人", "姓名", "联系人", "客户姓名", "收方", "收件姓名", "收货方"]
_PHONE_LABELS = ["手机号码", "手机号", "联系电话", "电话", "手机", "联系方式", "联系手机", "收件电话", "电话号码"]
_REGION_LABELS = ["所在地区", "省市区", "所属地区", "收货地区", "地区", "所在省市", "区域"]
_DETAIL_LABELS = ["详细地址", "街道地址", "具体地址", "门牌地址", "收货详址", "地址明细", "详细收货地址"]
_SINGLE_ADDR_LABELS = ["收货地址", "收件地址", "地址", "详细地址", "寄达地址", "配送地址", "送货地址"]

_BUYER_NOTES = [
    "麻烦发顺丰尽快发出谢谢",
    "到货请放前台或物业代收，不要放快递柜",
    "工作日白天有人签收，周末请提前电话联系",
    "易碎物品请妥善包装，辛苦快递小哥",
    "生鲜急件请优先派送上门，勿放驿站",
    "请发圆通或中通快递，不要发邮政小包",
    "门口有监控直接放门口鞋架上即可",
    "家里有老人午休，下午两点后再打电话",
]

_PRODUCT_SPECS = [
    "恒温电热水壶 1.7L 珍珠白 x1",
    "人体工学办公椅 黑色网布款 x2",
    "A4复印纸 70g 500张*8包整箱",
    "有机特级龙井茶叶礼盒 250g*2罐",
    "无线蓝牙降噪耳机 深空灰 标配版 x1",
    "纯棉四件套 1.8m床 雾霾蓝 x1",
]

_COMPANY_SUFFIXES = [
    "科技有限公司",
    "信息科技有限公司",
    "网络科技有限公司",
    "商贸有限公司",
    "实业有限公司",
    "电子科技有限公司",
    "智能装备有限公司",
    "生物科技有限公司",
    "新材料有限公司",
    "文化传媒有限公司",
    "供应链管理有限公司",
    "贸易有限公司",
    "工程咨询有限公司",
    "建筑设计院",
    "会计师事务所",
]

_SHOP_SUFFIXES = [
    "大药房一楼收银台",
    "便利店",
    "五金机电行",
    "生鲜超市",
    "图文快印店",
    "口腔门诊部前台",
    "汽车美容中心",
    "餐饮店吧台",
    "眼镜店",
    "母婴生活馆",
]

_STATION_SUFFIXES = [
    "菜鸟驿站",
    "北门菜鸟驿站",
    "南区丰巢快递柜",
    "1栋架空层丰巢智能柜",
    "西门保安亭代收点",
    "物业服务中心前台",
    "东门门卫室",
    "妈妈驿站代收点",
]

_INST_SUFFIXES = [
    ("附属第一医院", "住院部3号楼8楼护士站"),
    ("人民医院", "门诊大楼5楼检验科"),
    ("中心医院", "行政楼402办公室"),
    ("理工大学", "西校区实验楼B座305室"),
    ("职业技术学院", "学生公寓6号楼宿管站"),
    ("第一中学", "教工宿舍2栋104室"),
    ("政务服务中心", "二楼综合业务窗口"),
]


def build_safe_gb2312_chars() -> list[str]:
    """Return ~6,400 authentic Simplified Chinese GB2312 characters strictly disjoint from blind rare names & traditional chars."""
    blind_chars = {ch for name in _BLIND_RARE_NAMES for ch in name}
    chars: list[str] = []
    for b1 in range(0xB0, 0xF8):
        for b2 in range(0xA1, 0xFF):
            try:
                ch = bytes([b1, b2]).decode("gb2312")
            except UnicodeDecodeError:
                continue
            if ch in blind_chars or ch in TRAD_CHARS or ch in _STOP_CHARS:
                continue
            if "\u4e00" <= ch <= "\u9fa5":
                chars.append(ch)
    return sorted(set(chars))


def load_five_level_admin(admin_dir: Path) -> tuple[
    list[tuple[str, str, str]],
    dict[tuple[str, str, str], list[str]],
    dict[str, list[str]],
]:
    """Load (prov, city, dist) triples, authentic 4th-level streets map, and 5th-level village names by province."""
    provs = {p["code"]: p["name"] for p in json.loads((admin_dir / "provinces.json").read_text(encoding="utf-8"))}
    cities_raw = json.loads((admin_dir / "cities.json").read_text(encoding="utf-8"))
    cities: dict[str, tuple[str, str]] = {}
    for c in cities_raw:
        p_name = provs[c["provinceCode"]]
        c_name = (
            p_name
            if (
                p_name in DIRECT_MUNICIPALITIES
                or c["name"] in ("市辖区", "县", "省直辖县级行政区划", "自治区直辖县级行政区划")
            )
            else c["name"]
        )
        cities[c["code"]] = (p_name, c_name)

    areas_raw = json.loads((admin_dir / "areas.json").read_text(encoding="utf-8"))
    area_by_code: dict[str, tuple[str, str, str]] = {}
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
        triple = (p_name, c_name, a["name"])
        area_by_code[a["code"]] = triple
        triples.append(triple)

    triples.extend(_HK_MACAU_TW)

    streets_map: dict[tuple[str, str, str], list[str]] = {}
    streets_path = admin_dir / "streets.json"
    if streets_path.exists():
        streets_raw = json.loads(streets_path.read_text(encoding="utf-8"))
        for s in streets_raw:
            triple = area_by_code.get(str(s.get("areaCode", "")))
            sname = str(s.get("name", "")).strip()
            if not triple or not sname:
                continue
            # Clean NBS administrative suffix "办事处" -> standard postal form "XX街道" 70% of the time or keep as-is
            if sname.endswith("街道办事处"):
                sname = sname[:-3]
            streets_map.setdefault(triple, []).append(sname)

    villages_by_prov: dict[str, list[str]] = {}
    v_path = admin_dir / "villages_sample.json"
    if v_path.exists():
        for v in json.loads(v_path.read_text(encoding="utf-8")):
            p_name = provs.get(str(v.get("provinceCode", "")), "")
            vname = str(v.get("name", "")).strip()
            if not p_name or not vname:
                continue
            for tail in ("社区居民委员会", "居民委员会", "村民委员会", "社区居委会", "村委会"):
                if vname.endswith(tail) and len(vname) > len(tail) + 1:
                    if "村" in tail:
                        vname = vname[: -len(tail)] + ("村" if not vname[: -len(tail)].endswith("村") else "")
                    else:
                        vname = vname[: -len(tail)] + ("社区" if not vname[: -len(tail)].endswith("社区") else "")
                    break
            villages_by_prov.setdefault(p_name, []).append(vname)

    return triples, streets_map, villages_by_prov


def mine_clean_entities_from_wiki(wiki_path: Path) -> dict[str, list[str]]:
    """Offline mine authentic proper-noun road, building, and company stems from open Chinese Wikipedia text."""
    if not wiki_path.exists():
        return {"roads": [], "buildings": [], "companies": []}
    text = wiki_path.read_text(encoding="utf-8")

    def _valid_stem(stem: str) -> bool:
        return (
            2 <= len(stem) <= 5
            and all("\u4e00" <= c <= "\u9fa5" for c in stem)
            and not any(c in _STOP_CHARS for c in stem)
            and not any(c in TRAD_CHARS for c in stem)
        )

    roads: set[str] = set()
    for m in re.finditer(r"([\u4e00-\u9fa5]{2,4})(大道|大街|中路|北路|南路|东路|西路)", text):
        if _valid_stem(m.group(1)):
            roads.add(m.group(1) + m.group(2))

    buildings: set[str] = set()
    for m in re.finditer(r"([\u4e00-\u9fa5]{2,4})(国际中心|商务中心|金融中心|时代广场|国际广场|大厦|科技园|产业园|创业园|软件园|工业园|花园)", text):
        if _valid_stem(m.group(1)):
            buildings.add(m.group(1) + m.group(2))

    companies: set[str] = set()
    for m in re.finditer(r"([\u4e00-\u9fa5]{2,5})(科技有限公司|信息科技有限公司|网络科技有限公司|商贸有限公司|实业有限公司|电子有限公司|生物科技有限公司|文化传媒有限公司)", text):
        if _valid_stem(m.group(1)):
            companies.add(m.group(1) + m.group(2))

    return {
        "roads": sorted(roads),
        "buildings": sorted(buildings),
        "companies": sorted(companies),
    }


def build_pretrain_corpus_v2(
    admin_dir: Path,
    pretrain_dir: Path,
    triples: list[tuple[str, str, str]],
    streets_map: dict[tuple[str, str, str], list[str]],
    villages_by_prov: dict[str, list[str]],
    mined_entities: dict[str, list[str]],
    seed: int = 20261212,
) -> dict[str, Any]:
    """Assemble ~175 MB Stage-1 Pretrain Corpus V2 combining Wiki + Dialogue + Full 5-Level NBS Geography + All 20,902 CJK chars."""
    rng = random.Random(seed)
    pretrain_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    # 1. Load authentic open Chinese Wikipedia & modern Chinese dialogue lines (~107 MB)
    wiki_lines = 0
    dlg_lines = 0
    wiki_file = pretrain_dir / "open_wiki_zh.txt"
    dlg_file = pretrain_dir / "open_dialogue_zh.txt"
    if wiki_file.exists():
        w_list = [l.strip() for l in wiki_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        wiki_lines = len(w_list)
        lines.extend(w_list)
    if dlg_file.exists():
        d_list = [l.strip() for l in dlg_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        dlg_lines = len(d_list)
        lines.extend(d_list)

    # 2. Full 5-level NBS administrative hierarchy & disambiguation lines (ALL 41,352 streets + 3,027 districts!)
    geo_lines: list[str] = []
    by_dist_name: dict[str, list[tuple[str, str]]] = {}
    for prov, city, dist in triples:
        if dist:
            by_dist_name.setdefault(dist, []).append((prov, city))

    # Homonymous district disambiguation knowledge (e.g., 鼓楼区, 长安区, 和平区, 朝阳区, 城关区)
    for dist_name, owners in sorted(by_dist_name.items()):
        uniq_owners = sorted(set(owners))
        if len(uniq_owners) >= 2:
            desc = "、".join(f"{p}{'' if p == c else c}{dist_name}" for p, c in uniq_owners[:6])
            geo_lines.append(f"全国有多个名为{dist_name}的县级行政区，分别位于{desc}，解析地址时必须结合所在城市准确区分省份。")

    # Every single (province, city, district) & ALL 41,352 4th-level streets!
    for prov, city, dist in triples:
        p_short = _PROVINCE_SHORT.get(prov, prov)
        c_short = city[:-1] if (city.endswith("市") and len(city) >= 3 and prov != city) else city
        st_list = streets_map.get((prov, city, dist), [])
        v_pool = villages_by_prov.get(prov, ["中心社区", "幸福村"])

        if prov == city:
            geo_lines.append(
                f"{prov}属于直辖市或特别行政区，标准结构化区划中省份与城市均记为{city}，下辖{dist}。"
            )
        else:
            geo_lines.append(
                f"{prov}{city}{dist}：其中{prov}（简称{p_short}）下辖{city}（常简写为{c_short}），{dist}隶属于{prov}{city}；仅写{city}{dist}时对应省份为{prov}。"
            )

        for idx, st in enumerate(st_list):
            v_name = rng.choice(v_pool)
            tpl_id = (idx + hash(st)) % 6
            if prov == city:
                if tpl_id < 2:
                    geo_lines.append(f"{prov}{dist}{st}位于{city}{dist}境内，乡级行政单位为{st}，下辖{v_name}等片区。")
                elif tpl_id < 4:
                    geo_lines.append(f"所在地区：{prov} {dist} {st}；标准行政归属为省份{prov}、城市{city}、区县{dist}、街道乡镇{st}。")
                else:
                    geo_lines.append(f"{dist}{st}隶属于{prov}，常见收货地址写作{prov}{dist}{st}。")
            else:
                if tpl_id == 0:
                    geo_lines.append(f"{prov}{city}{dist}{st}：{st}是{prov}{city}{dist}下辖的乡级行政区，辖区内有{v_name}。")
                elif tpl_id == 1:
                    geo_lines.append(f"当收件地址写作{city}{dist}{st}而省略省份时，根据行政区划常识可知其所属省份是{prov}。")
                elif tpl_id == 2:
                    geo_lines.append(f"所在地区: {prov}{city}{dist}{st}（简称{p_short}{c_short}{dist}{st}），省={prov}，市={city}，区={dist}，街道={st}。")
                elif tpl_id == 3:
                    geo_lines.append(f"{st}归属{prov}{city}{dist}管辖，快递分拣路径依次为{prov}、{city}、{dist}、{st}。")
                elif tpl_id == 4:
                    geo_lines.append(f"收货地区填{prov}/{city}/{dist}/{st}时，乡级街道字段应提取为{st}，详细地址只保留{st}以下的路名、楼栋、门牌与公司名称。")
                else:
                    geo_lines.append(f"{p_short}省市简写识别：{p_short}{c_short}{dist}{st}对应的规范行政区划为{prov}{city}{dist}{st}。")

    # 3. Full 20,902 Unicode CJK Unified Ideographs (0x4E00..0x9FA5) + POI / Enterprise / Form structure coverage
    cjk_all = [chr(cp) for cp in range(0x4E00, 0x9FA6)]
    rng.shuffle(cjk_all)
    cjk_lines: list[str] = []
    roads_pool = mined_entities["roads"] or ["开泰大道", "科苑南路", "建国北路", "天府大道"]
    bldgs_pool = mined_entities["buildings"] or ["鼎峰国际中心", "环球金融中心", "创新科技园"]
    comps_pool = mined_entities["companies"] or ["恒康科技有限公司", "远景信息科技有限公司"]

    # Pack all 20,902 CJK characters multiple times across natural entity/name/address contexts
    for pass_i in range(3):
        rng.shuffle(cjk_all)
        for i in range(0, len(cjk_all) - 12, 10):
            seg = cjk_all[i : i + 10]
            person = "".join(seg[0:3])
            road_stem = "".join(seg[3:6])
            bldg_stem = "".join(seg[6:8])
            comp_stem = "".join(seg[8:10])
            suf = _COMPANY_SUFFIXES[(i + pass_i) % len(_COMPANY_SUFFIXES)]
            b_unit = rng.choice(["A栋", "B座", "1号楼", "C区", "写字楼"])
            room = f"{rng.randint(1, 32)}{rng.randint(1, 20):02d}" + rng.choice(["", "室", "号"])
            cjk_lines.append(
                f"收件人: {person}，所在地区与详细地址：{road_stem}大道{rng.randint(1, 599)}号{bldg_stem}国际中心{b_unit}{room}{comp_stem}{suf}。"
            )

    # Real mined enterprise/building/logistics lines
    for _ in range(25000):
        rd = rng.choice(roads_pool)
        bd = rng.choice(bldgs_pool)
        cp = rng.choice(comps_pool)
        prov, city, dist = rng.choice(triples)
        st_list = streets_map.get((prov, city, dist), [])
        st = rng.choice(st_list) if st_list else ""
        note = rng.choice(_BUYER_NOTES)
        cjk_lines.append(
            f"电商订单面单记录——所在地区：{prov}{'' if prov == city else city}{dist}{st}；详细地址：{rd}{rng.randint(1, 999)}号{bd}{rng.choice(['A栋', 'B座', '3楼', ''])}{rng.randint(101, 2809)}{cp}（买家留言：{note}）。"
        )

    lines.extend(geo_lines)
    lines.extend(cjk_lines)
    rng.shuffle(lines)

    val_lines = lines[:1500]
    train_lines = lines[1500:]

    train_path = pretrain_dir / "pretrain_zh.txt"
    val_path = pretrain_dir / "val_zh.txt"
    train_path.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    # Build 64 diverse zero-shot denoising evaluation pairs
    denoise_pairs: list[dict[str, str]] = []
    for sample in val_lines[:32]:
        noisy = corrupt_chinese_text(sample, rng)
        if noisy != sample:
            denoise_pairs.append({"noisy": noisy, "clean": sample})
    for noisy_p, clean_p in generate_synthetic_phone_and_mask_pairs(rng, count=32):
        denoise_pairs.append({"noisy": noisy_p, "clean": clean_p})

    denoise_path = pretrain_dir / "denoise_eval.jsonl"
    with denoise_path.open("w", encoding="utf-8") as fh:
        for row in denoise_pairs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    info = {
        "train_path": str(train_path),
        "val_path": str(val_path),
        "denoise_eval_path": str(denoise_path),
        "counts": {
            "open_wiki_lines": wiki_lines,
            "open_dialogue_lines": dlg_lines,
            "five_level_geo_lines": len(geo_lines),
            "cjk_and_poi_lines": len(cjk_lines),
            "total_train_lines": len(train_lines),
            "val_lines": len(val_lines),
            "denoise_eval_pairs": len(denoise_pairs),
        },
        "bytes": {
            "train_utf8_bytes": train_path.stat().st_size,
            "val_utf8_bytes": val_path.stat().st_size,
        },
        "sha256": {
            "pretrain_zh": file_sha256(train_path),
            "val_zh": file_sha256(val_path),
        },
    }
    (pretrain_dir / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def _rand_cjk(rng: random.Random, pool: list[str], min_len: int, max_len: int) -> str:
    k = rng.randint(min_len, max_len)
    return "".join(rng.choice(pool) for _ in range(k))


def _sample_person_name(rng: random.Random, char_pool: list[str], open_copy_prob: float = 0.38) -> str:
    r = rng.random()
    if r < open_copy_prob:
        return _rand_cjk(rng, char_pool, 2, rng.choice([2, 3, 3, 4]))
    if r < open_copy_prob + 0.08:
        return rng.choice(_TRAIN_RARE_NAMES)
    sn = rng.choice(_SURNAMES)
    if rng.random() < 0.08:
        # Realistic honorific/role names seen on real parcels: 王先生, 陈经理, 李老师
        return sn + rng.choice(["先生", "女士", "经理", "老师", "师傅", "姐", "哥"])
    given_len = 1 if (len(sn) == 2 and rng.random() < 0.5) else rng.choice([1, 2])
    return sn + _rand_cjk(rng, char_pool, given_len, given_len)


def _sample_commercial_detail(
    rng: random.Random,
    char_pool: list[str],
    roads_pool: list[str],
    bldgs_pool: list[str],
    comps_pool: list[str],
    villages_pool: list[str],
    open_copy_mode: bool,
    force_kind: str | None = None,
) -> str:
    """Generate 10 real-world commercial detail_address morphologies with optional 100% open-vocab random CJK stems."""
    kinds = [
        "office_bare_room_company",   # 开泰大道18号鼎峰国际中心A栋603恒康科技有限公司
        "office_floor_company",       # 科苑南路3001号中国储能大厦24楼远景信息科技有限公司前台
        "street_shop",                # 人民中路56号附2号益丰大药房一楼收银台
        "institution",                # 中山二路58号附属第一医院住院部3号楼8楼护士站
        "cainiao_locker",             # 阳光花园二期北门菜鸟驿站 / 7栋架空层丰巢快递柜
        "rural_village",              # 新塘村第三村民小组自建房45号
        "nonstandard_door",           # 文化路88号御景城3-2-1804 / 12幢甲单元B1层08铺
        "intersection",               # 长江西路与潜山路交叉口东北角华润中心L3层308铺
        "minimal_road_door",          # 天府大道北段18号
        "residential_standard",       # 滨海大道120号锦绣花园5栋2单元1604室
    ]
    weights = [20, 12, 10, 8, 9, 9, 10, 6, 6, 10]
    kind = force_kind or rng.choices(kinds, weights=weights, k=1)[0]

    def _road() -> str:
        if open_copy_mode or not roads_pool or rng.random() < 0.35:
            suf = rng.choice(["大道", "路", "街", "北路", "南路", "东路", "西路", "中路", "大道北段", "大道西"])
            return _rand_cjk(rng, char_pool, 2, 4) + suf
        return rng.choice(roads_pool)

    def _bldg() -> str:
        if open_copy_mode or not bldgs_pool or rng.random() < 0.35:
            suf = rng.choice(["国际中心", "大厦", "商务中心", "科技园", "广场", "金融中心", "创业园", "花园", "现代城", "公馆"])
            return _rand_cjk(rng, char_pool, 2, 4) + suf
        return rng.choice(bldgs_pool)

    def _comp() -> str:
        if open_copy_mode or not comps_pool or rng.random() < 0.45:
            return _rand_cjk(rng, char_pool, 2, 4) + rng.choice(_COMPANY_SUFFIXES)
        return rng.choice(comps_pool)

    rd = _road()
    door = rng.randint(1, 1999)

    if kind == "office_bare_room_company":
        bd = _bldg()
        blk = rng.choice(["A栋", "B栋", "C栋", "A座", "B座", "C座", "1栋", "2号楼", "T1栋", ""])
        bare_room = rng.choice([
            f"{rng.randint(1, 32)}{rng.randint(1, 20):02d}",
            f"{rng.randint(1, 28)}{rng.randint(1, 15):02d}室",
            f"{rng.randint(2, 35)}0{rng.randint(1, 9)}",
        ])
        cp = _comp()
        return f"{rd}{door}号{bd}{blk}{bare_room}{cp}"

    if kind == "office_floor_company":
        bd = _bldg()
        fl = rng.choice([f"{rng.randint(2, 58)}楼", f"{rng.randint(2, 45)}层", f"{rng.randint(2, 38)}F"])
        sub = rng.choice(["", f"{rng.choice('ABCDEF')}区", "前台", ""])
        return f"{rd}{door}号{bd}{fl}{_comp()}{sub}"

    if kind == "street_shop":
        sub_no = rng.choice(["", f"附{rng.randint(1, 19)}号", f"甲{rng.randint(1, 9)}号", "临街商铺"])
        shop_name = _rand_cjk(rng, char_pool, 2, 4) + rng.choice(_SHOP_SUFFIXES)
        return f"{rd}{door}号{sub_no}{shop_name}"

    if kind == "institution":
        inst_head, inst_tail = rng.choice(_INST_SUFFIXES)
        prefix = _rand_cjk(rng, char_pool, 2, 3)
        return f"{rd}{door}号{prefix}{inst_head}{inst_tail}"

    if kind == "cainiao_locker":
        bd = _bldg()
        phase = rng.choice(["", "一期", "二期", "三期"])
        st_tail = rng.choice(_STATION_SUFFIXES)
        if rng.random() < 0.45:
            return f"{bd}{phase}{st_tail}"
        return f"{rd}{door}号{bd}{phase}{st_tail}"

    if kind == "rural_village":
        v_name = (
            (_rand_cjk(rng, char_pool, 2, 3) + "村")
            if (open_copy_mode or not villages_pool or rng.random() < 0.4)
            else rng.choice(villages_pool)
        )
        tail = rng.choice([
            f"第{rng.randint(1, 12)}村民小组{rng.randint(1, 180)}号",
            f"{rng.randint(1, 9)}组自建房{rng.randint(1, 120)}号",
            f"工业区{rng.randint(1, 18)}号厂房一楼仓库",
            f"委会旁{rng.randint(1, 99)}号院",
        ])
        return f"{v_name}{tail}"

    if kind == "nonstandard_door":
        bd = _bldg()
        pattern = rng.choice([
            f"{rng.randint(1, 26)}-{rng.randint(1, 4)}-{rng.randint(1, 30)}{rng.randint(1, 12):02d}",
            f"{rng.randint(1, 18)}幢{rng.choice(['甲', '乙', '丙', '1', '2'])}单元B1层{rng.randint(1, 38):02d}铺",
            f"Tower {rng.choice('ABC')} {rng.randint(3, 55)}F {rng.randint(1, 20):02d}",
            f"{rng.randint(2, 89)}楼",
            f"{rng.randint(1, 120)}巷{rng.randint(1, 36)}弄{rng.randint(1, 50)}号",
        ])
        return f"{rd}{door}号{bd}{pattern}"

    if kind == "intersection":
        rd2 = _road()
        while rd2 == rd:
            rd2 = _road()
        corner = rng.choice(["东北角", "西北角", "东南角", "西南角", "向东100米", "路北"])
        bd = _bldg()
        tail = rng.choice([f"L{rng.randint(1, 6)}层{rng.randint(101, 630)}铺", f"{rng.randint(2, 22)}楼{_comp()}", ""])
        return f"{rd}与{rd2}交叉口{corner}{bd}{tail}"

    if kind == "minimal_road_door":
        return f"{rd}{door}号"

    bd = _bldg()
    unit = f"{rng.randint(1, 22)}栋{rng.randint(1, 4)}单元" if rng.random() < 0.65 else f"{rng.choice('ABCD')}座"
    rm = f"{rng.randint(1, 32)}{rng.randint(1, 12):02d}" + rng.choice(["室", ""])
    return f"{rd}{door}号{bd}{unit}{rm}"


def _format_split_form(
    rng: random.Random,
    name: str,
    raw_phone: str,
    region_str: str,
    detail_str: str,
    dup_region_in_detail: bool = False,
    add_order_noise: bool = False,
) -> str:
    """Render realistic e-commerce / logistics multi-field split forms (`所在地区` + `详细地址`)."""
    l_name = rng.choice(_NAME_LABELS)
    l_phone = rng.choice(_PHONE_LABELS)
    l_reg = rng.choice(_REGION_LABELS)
    l_det = rng.choice(_DETAIL_LABELS)
    colon = rng.choice([": ", "：", ":", "： ", "\t"])
    line_sep = rng.choice(["\n", "\n", "\n", "\r\n", "  ", " | ", "；"])

    det_display = f"{region_str}{detail_str}" if dup_region_in_detail else detail_str
    fields = [
        f"{l_name}{colon}{name}",
        f"{l_phone}{colon}{raw_phone}",
        f"{l_reg}{colon}{region_str}",
        f"{l_det}{colon}{det_display}",
    ]
    if rng.random() < 0.38:
        # Shuffled field order (e.g. region/detail before name/phone, or phone before name)
        order = rng.choice([
            [0, 1, 2, 3],
            [2, 3, 0, 1],
            [0, 2, 3, 1],
            [1, 0, 2, 3],
            [2, 0, 1, 3],
        ])
        fields = [fields[i] for i in order]

    if add_order_noise:
        noise_items: list[str] = []
        if rng.random() < 0.70:
            oid = f"2026{rng.randint(10000000000, 99999999999)}"
            noise_items.append(f"{rng.choice(['订单编号', '订单号', '运单号'])}{colon}{oid}")
        if rng.random() < 0.65:
            postcode = f"{rng.randint(100000, 859999)}"
            noise_items.append(f"{rng.choice(['邮政编码', '邮编'])}{colon}{postcode}")
        if rng.random() < 0.70:
            note = rng.choice(_BUYER_NOTES)
            noise_items.append(f"{rng.choice(['买家留言', '订单备注', '备注'])}{colon}{note}")
        if rng.random() < 0.35:
            spec = rng.choice(_PRODUCT_SPECS)
            noise_items.append(f"{rng.choice(['商品信息', '商品规格'])}{colon}{spec}")

        # Interleave noise before or after address block
        if rng.random() < 0.5:
            fields = noise_items[:1] + fields + noise_items[1:]
        else:
            fields = fields + noise_items

    return line_sep.join(fields)


def build_commercial_open_benchmark(
    triples: list[tuple[str, str, str]],
    streets_map: dict[tuple[str, str, str], list[str]],
    villages_by_prov: dict[str, list[str]],
    bench_roads: list[str],
    bench_bldgs: list[str],
    bench_comps: list[str],
    bench_chars: list[str],
    out_path: Path,
    hard_texts: set[str],
    blind_test_path: Path,
    seed: int = 2026999,
) -> dict[str, Any]:
    """Build 500-sample independent `commercial_open_benchmark.jsonl` (20 categories x 25 samples, zero lexical overlap)."""
    rng = random.Random(seed)
    non_muni = [t for t in triples if t[0] not in DIRECT_MUNICIPALITIES and t[0] != "台湾省"]
    muni_only = [t for t in triples if t[0] in ("北京市", "天津市", "上海市", "重庆市")]
    with_streets = [t for t in non_muni if t in streets_map and len(streets_map[t]) > 0]

    categories = [
        "split_4line_company_bare_room",
        "split_form_slash_space_region",
        "split_form_dup_region_in_detail",
        "ecommerce_order_noise_lines",
        "institution_hospital_school_gov",
        "street_shop_storefront",
        "cainiao_station_hive_locker",
        "rural_town_village_group",
        "nonstandard_door_hyphen_floor",
        "road_intersection_direction",
        "short_prov_city_abbrev",
        "missing_province_with_street",
        "missing_district_direct_detail",
        "municipality_all_layouts",
        "hk_macau_tw_commercial",
        "complex_phone_700_virtual_ext",
        "masked_privacy_all_positions",
        "sender_return_dual_address",
        "negation_override_coref",
        "typo_fullwidth_trad_messy_chat",
    ]

    rows: list[dict[str, Any]] = []
    seen_raw: set[str] = set(hard_texts)

    for cat in categories:
        cat_count = 0
        attempts = 0
        while cat_count < 25 and attempts < 500:
            attempts += 1
            prov, city, dist = rng.choice(with_streets if with_streets else non_muni)
            st_pool = streets_map.get((prov, city, dist), [])
            street = rng.choice(st_pool) if (st_pool and rng.random() < 0.65) else ""
            v_pool = villages_by_prov.get(prov, ["中心村"])
            name = _sample_person_name(rng, bench_chars, open_copy_prob=0.55)
            raw_phone, canon_phone = _make_phone(rng, "standard")
            detail = _sample_commercial_detail(
                rng, bench_chars, bench_roads, bench_bldgs, bench_comps, v_pool, open_copy_mode=False
            )
            trad_mode = False

            if cat == "split_4line_company_bare_room":
                street = rng.choice(st_pool) if st_pool else "高新街道"
                detail = _sample_commercial_detail(
                    rng, bench_chars, bench_roads, bench_bldgs, bench_comps, v_pool, False, "office_bare_room_company"
                )
                reg_str = f"{prov}{city}{dist}{street}"
                raw_text = (
                    f"收件人: {name}\n手机号码: {raw_phone}\n所在地区: {reg_str}\n详细地址: {detail}"
                )
            elif cat == "split_form_slash_space_region":
                street = rng.choice(st_pool) if (st_pool and rng.random() < 0.6) else ""
                sep = rng.choice([" / ", "/", " "])
                parts = [p for p in (prov, city, dist, street) if p]
                reg_str = sep.join(parts)
                raw_text = _format_split_form(rng, name, raw_phone, reg_str, detail)
            elif cat == "split_form_dup_region_in_detail":
                street = rng.choice(st_pool) if (st_pool and rng.random() < 0.6) else ""
                reg_str = f"{prov}{city}{dist}{street}"
                raw_text = _format_split_form(rng, name, raw_phone, reg_str, detail, dup_region_in_detail=True)
            elif cat == "ecommerce_order_noise_lines":
                reg_str = f"{prov}{city}{dist}{street}"
                raw_text = _format_split_form(rng, name, raw_phone, reg_str, detail, add_order_noise=True)
            elif cat == "institution_hospital_school_gov":
                detail = _sample_commercial_detail(
                    rng, bench_chars, bench_roads, bench_bldgs, bench_comps, v_pool, False, "institution"
                )
                raw_text = rng.choice([
                    _format_split_form(rng, name, raw_phone, f"{prov}{city}{dist}{street}", detail),
                    f"收件人：{name}，联系电话：{raw_phone}，收货地址：{prov}{city}{dist}{street}{detail}",
                ])
            elif cat == "street_shop_storefront":
                detail = _sample_commercial_detail(
                    rng, bench_chars, bench_roads, bench_bldgs, bench_comps, v_pool, False, "street_shop"
                )
                raw_text = f"{name} {raw_phone} {prov}{city}{dist}{street}{detail}"
            elif cat == "cainiao_station_hive_locker":
                detail = _sample_commercial_detail(
                    rng, bench_chars, bench_roads, bench_bldgs, bench_comps, v_pool, False, "cainiao_locker"
                )
                raw_text = f"收货人：{name}\n手机号：{raw_phone}\n地址：{prov}{city}{dist}{street}{detail}"
            elif cat == "rural_town_village_group":
                town_candidates = [s for s in st_pool if s.endswith(("镇", "乡"))]
                street = rng.choice(town_candidates) if town_candidates else (rng.choice(st_pool) if st_pool else "")
                detail = _sample_commercial_detail(
                    rng, bench_chars, bench_roads, bench_bldgs, bench_comps, v_pool, False, "rural_village"
                )
                raw_text = f"收件人: {name} 电话: {raw_phone} 所在地区: {prov}{city}{dist}{street} 详细地址: {detail}"
            elif cat == "nonstandard_door_hyphen_floor":
                detail = _sample_commercial_detail(
                    rng, bench_chars, bench_roads, bench_bldgs, bench_comps, v_pool, False, "nonstandard_door"
                )
                postcode = f"{rng.randint(100000, 799999)}"
                raw_text = f"{name}，{raw_phone}，{prov}{city}{dist}{street}{detail} ({postcode})"
            elif cat == "road_intersection_direction":
                detail = _sample_commercial_detail(
                    rng, bench_chars, bench_roads, bench_bldgs, bench_comps, v_pool, False, "intersection"
                )
                raw_text = f"【收件人】{name}【手机号码】{raw_phone}【收货地址】{prov}{city}{dist}{street}{detail}"
            elif cat == "short_prov_city_abbrev":
                p_short = _PROVINCE_SHORT.get(prov, prov)
                c_short = city[:-1] if (city.endswith("市") and len(city) >= 3) else city
                raw_text = f"收件人：{name}，手机号码：{raw_phone}，地址：{p_short} {c_short} {dist}{street}{detail}"
            elif cat == "missing_province_with_street":
                street = rng.choice(st_pool) if st_pool else ""
                raw_phone, canon_phone = _make_phone(rng, rng.choice(["standard", "mobile_corrupted"]))
                raw_text = rng.choice([
                    f"收件人: {name}\n手机号码: {raw_phone}\n所在地区: {city}{dist}{street}\n详细地址: {detail}",
                    f"{city}{dist}{street}{detail}，{name}，{raw_phone}",
                ])
            elif cat == "missing_district_direct_detail":
                dist = ""
                street = ""
                raw_text = f"收货人：{name}，联系电话：{raw_phone}，地址：{prov}{city}{detail}"
            elif cat == "municipality_all_layouts":
                prov, city, dist = rng.choice(muni_only)
                st_m = streets_map.get((prov, city, dist), [])
                street = rng.choice(st_m) if (st_m and rng.random() < 0.5) else ""
                reg_disp = f"{prov}{dist}{street}" if rng.random() < 0.65 else f"{prov} {city} {dist} {street}".strip()
                raw_text = _format_split_form(rng, name, raw_phone, reg_disp, detail)
            elif cat == "hk_macau_tw_commercial":
                prov, alias, dist, area, road, building, street = rng.choice(HK_MACAU_TW_REGIONS)
                raw_phone, canon_phone = _local_phone(rng, prov)
                fl = rng.randint(2, 66)
                rm = rng.choice(["", f"{fl}{rng.randint(1, 15):02d}室", f"{rng.choice('ABCD')}室"])
                detail = f"{area}{road}{rng.randint(1, 600)}号{building}{fl}楼{rm}"
                if rng.random() < 0.4:
                    city = prov if prov.endswith("特别行政区") else alias
                    reg_str = f"{prov}{'' if prov == city else city}{dist}{street}"
                else:
                    city = alias
                    reg_str = f"{alias}{dist}{street}"
                raw_text = _format_split_form(rng, name, raw_phone, reg_str, detail)
            elif cat == "complex_phone_700_virtual_ext":
                raw_phone, canon_phone = _make_phone(rng, rng.choice(["v700_ext", "mobile_ext", "landline", "virtual_noisy"]))
                raw_text = _format_split_form(rng, name, raw_phone, f"{prov}{city}{dist}{street}", detail, add_order_noise=True)
            elif cat == "masked_privacy_all_positions":
                name = name[0] + rng.choice(["*", "**"])
                p_head = rng.choice(["138", "139", "186", "700"])
                p_tail = f"{rng.randint(0, 9999):04d}"
                if rng.random() < 0.5:
                    ext = f"{rng.randint(1000, 9999)}"
                    canon_phone = f"{p_head}****{p_tail}-{ext}"
                    raw_phone = f"{p_head}-****-{p_tail}转{ext}"
                else:
                    canon_phone = f"{p_head}****{p_tail}"
                    raw_phone = f"{p_head} **** {p_tail}"
                rd_m = rng.choice(bench_roads) if bench_roads else "创新大道"
                detail = rng.choice([f"{rd_m}****室", f"{rd_m}****{rng.randint(101, 1909)}室", f"{rd_m}88号****"])
                raw_text = f"★收件人: {name}\n手机号码: {raw_phone}\n所在地区: {prov}{city}{dist}{street}\n详细地址: {detail}🙏"
            elif cat == "sender_return_dual_address":
                s_prov, s_city, s_dist = rng.choice(non_muni)
                s_name = rng.choice(_COMMON_NAMES)
                while s_name == name:
                    s_name = rng.choice(_COMMON_NAMES)
                s_phone, _ = _make_phone(rng, "standard")
                s_det = f"{rng.choice(bench_roads) if bench_roads else '和平路'}99号售后仓"
                raw_text = (
                    f"寄件人: {s_name} ({s_phone}，{s_prov}{s_city}{s_dist}{s_det})\n"
                    f"收件人: {name}\n手机号码: {raw_phone}\n所在地区: {prov}{city}{dist}{street}\n详细地址: {detail}"
                )
            elif cat == "negation_override_coref":
                o_prov, o_city, o_dist = rng.choice(non_muni)
                o_name = rng.choice(_COMMON_NAMES)
                while o_name == name:
                    o_name = rng.choice(_COMMON_NAMES)
                o_phone, _ = _make_phone(rng, "standard")
                raw_text = (
                    f"原定发给{o_name}（{o_phone}，{o_prov}{o_city}{o_dist}）的订单取消，不要寄给她了，"
                    f"改寄新地址——收件人：{name}，手机号码：{raw_phone}，所在地区：{prov}{city}{dist}{street}，详细地址：{detail}"
                )
            else:
                # typo_fullwidth_trad_messy_chat
                sub_mode = cat_count % 3
                if sub_mode == 0:
                    raw_text = f"老板帮我寄一下{prov}{city}{dist}{street}{detail}收件人{name}手机号码{raw_phone}今天务必发出谢谢"
                elif sub_mode == 1:
                    raw_text = f"收件人：{name}，手机号码：{raw_phone}，所在地区：{prov}{city}{dist}{street}，详细地址：{detail}".translate(_HALF_TO_FULL)
                else:
                    trad_mode = True
                    raw_text = f"收件人：{name}，手機號碼：{raw_phone}，所在地區：{prov}{city}{dist}{street}，詳細地址：{detail}".translate(_SIMP_TO_TRAD_EXT)

            if raw_text in seen_raw:
                continue

            target_dict = {
                "recipient_name": name,
                "phone": canon_phone,
                "province": prov,
                "city": city,
                "district": dist,
                "street": street,
                "detail_address": detail,
            }
            if trad_mode:
                for f in ("recipient_name", "province", "city", "district", "street", "detail_address"):
                    target_dict[f] = target_dict[f].translate(_SIMP_TO_TRAD_EXT)

            seen_raw.add(raw_text)
            rows.append({
                "id": f"comm_bench_{len(rows):04d}",
                "category": cat,
                "raw_text": raw_text,
                "target_json": canonicalize_target_dict(target_dict),
                "task_name": "recipient_extraction",
                "missing_province_policy": "infer_from_geo_knowledge",
            })
            cat_count += 1

    leaks = check_blind_test_leakage([r["raw_text"] for r in rows], blind_test_path, ngram_jaccard_threshold=0.8)
    if leaks:
        raise RuntimeError(f"Benchmark leaked against blind_test: {leaks[:3]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "path": str(out_path),
        "samples": len(rows),
        "categories": len(categories),
        "sha256": file_sha256(out_path),
    }


def _load_clean_local_llm_rows(seen_raw: set[str]) -> list[dict[str, Any]]:
    """Harvest clean, non-conflicting natural LLM-generated training rows from `data/llm_gen/train*.jsonl`."""
    llm_dir = Path("data/llm_gen")
    if not llm_dir.exists():
        return []
    candidate_files = [
        "train_street.jsonl",
        "train_focus.jsonl",
        "train_focus_b.jsonl",
        "train_focus_c.jsonl",
        "train_aug_c.jsonl",
        "train_combined_v3.jsonl",
        "train_expand_1500.jsonl",
    ]
    harvested: list[dict[str, Any]] = []
    for fname in candidate_files:
        p = llm_dir / fname
        if not p.exists() or p.stat().st_size == 0:
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                raw = str(item.get("raw_text") or item.get("text") or "").strip()
                if not raw or raw in seen_raw:
                    continue
                # Skip legacy V1 traditional rows whose target was simplified (conflicts with V2 preserve-orthography contract)
                if is_trad(raw):
                    continue
                gt = canonicalize_target_dict(item.get("target_json") or item.get("ground_truth") or item)
                if gt["province"] in ("北京市", "天津市", "上海市", "重庆市"):
                    gt["city"] = gt["province"]
                if not gt["province"] or not gt["recipient_name"] or not gt["phone"]:
                    continue
                if is_trad("".join(gt.values())):
                    continue
                seen_raw.add(raw)
                harvested.append({
                    "raw_text": raw,
                    "target_json": gt,
                    "task_name": "recipient_extraction",
                    "category": f"llm_natural_{item.get('category', 'general')}",
                    "missing_province_policy": "infer_from_geo_knowledge",
                })
    return harvested


def _load_verified_v2_anchors(rng: random.Random, seen_raw: set[str], target_count: int = 18000) -> list[dict[str, Any]]:
    """Sample stratified verified V2 anchor rows so all 17 existing blind-test & hard-case capabilities stay 100% intact."""
    sources = [
        ("data/recipient_v2_preserve_fixed/train.jsonl", 9500),
        ("data/recipient_v2_preserve_fixed/train_missing_prov_aug.jsonl", 2500),
        ("data/recipient_v2_commercial/train_hk_local_aug.jsonl", 2500),
        ("data/recipient_v2_commercial/train_masked_room_aug.jsonl", 1800),
        ("data/recipient_v2_floor_postcode/train_floor_postcode_aug.jsonl", 1700),
    ]
    anchors: list[dict[str, Any]] = []
    for rel_path, cap in sources:
        p = Path(rel_path)
        if not p.exists():
            continue
        pool = [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]
        rng.shuffle(pool)
        taken = 0
        for r in pool:
            raw = str(r.get("raw_text") or "")
            if not raw or raw in seen_raw:
                continue
            tgt = canonicalize_target_dict(r.get("target_json") or r)
            # Enforce biochain_net.md §6.2.3: pure simplified input must NEVER carry traditional target
            if (not is_trad(raw)) and is_trad("".join(tgt.values())):
                continue
            seen_raw.add(raw)
            anchors.append({
                "raw_text": raw,
                "target_json": tgt,
                "task_name": "recipient_extraction",
                "category": str(r.get("category", "v2_anchor")),
                "missing_province_policy": "infer_from_geo_knowledge",
                **({"think_trace": r["think_trace"]} if r.get("think_trace") else {}),
            })
            taken += 1
            if taken >= cap or len(anchors) >= target_count:
                break
    return anchors


def generate_omniformat_row(
    rng: random.Random,
    triples: list[tuple[str, str, str]],
    non_muni: list[tuple[str, str, str]],
    muni_only: list[tuple[str, str, str]],
    streets_map: dict[tuple[str, str, str], list[str]],
    villages_by_prov: dict[str, list[str]],
    train_chars: list[str],
    train_roads: list[str],
    train_bldgs: list[str],
    train_comps: list[str],
    layout: str,
) -> dict[str, Any]:
    """Generate one high-diversity Omniformat + Open-Vocab Byte-Copy SFT example."""
    open_copy_mode = rng.random() < 0.36
    prov, city, dist = rng.choice(triples)
    if prov in ("香港特别行政区", "澳门特别行政区", "台湾省") and layout not in ("L8_boundary", "L1_split_form"):
        prov, city, dist = rng.choice(non_muni)

    st_pool = streets_map.get((prov, city, dist), [])
    street = rng.choice(st_pool) if (st_pool and rng.random() < 0.48) else ""
    if open_copy_mode and street and rng.random() < 0.30:
        # Open-vocab street copy pressure (e.g. arbitrary rare/unseen township/subdistrict names)
        street = _rand_cjk(rng, train_chars, 2, 4) + rng.choice(["街道", "镇", "乡"])

    v_pool = villages_by_prov.get(prov, ["幸福村"])
    name = _sample_person_name(rng, train_chars, open_copy_prob=0.38)
    p_mode = rng.choices(
        ["standard", "mobile_corrupted", "v700_ext", "mobile_ext", "landline", "virtual_noisy", "service_400"],
        weights=[54, 14, 9, 8, 6, 6, 3],
        k=1,
    )[0]
    raw_phone, canon_phone = _make_phone(rng, p_mode)
    detail = _sample_commercial_detail(
        rng, train_chars, train_roads, train_bldgs, train_comps, v_pool, open_copy_mode=open_copy_mode
    )
    trad_all = False
    trad_mix = False
    think_trace: str | None = None

    def _region_display(p: str, c: str, d: str, s: str, allow_sep: bool = True) -> str:
        parts = [p] if p == c else [p, c]
        if p == c and rng.random() < 0.25:
            parts = [p, c]
        if d:
            parts.append(d)
        if s:
            parts.append(s)
        if allow_sep and rng.random() < 0.32:
            sep = rng.choice([" ", " / ", "/", "-"])
            return sep.join(parts)
        return "".join(parts)

    if layout == "L1_split_form":
        reg_str = _region_display(prov, city, dist, street, allow_sep=True)
        dup_reg = rng.random() < 0.28
        raw_text = _format_split_form(rng, name, raw_phone, reg_str, detail, dup_region_in_detail=dup_reg, add_order_noise=False)
        cat = "omniformat_split_form"

    elif layout == "L2_order_noise":
        reg_str = _region_display(prov, city, dist, street, allow_sep=True)
        dup_reg = rng.random() < 0.20
        raw_text = _format_split_form(rng, name, raw_phone, reg_str, detail, dup_region_in_detail=dup_reg, add_order_noise=True)
        cat = "omniformat_order_noise"

    elif layout == "L3_single_labeled":
        addr_full = _region_display(prov, city, dist, street, allow_sep=False) + detail
        ln = rng.choice(_NAME_LABELS)
        lp = rng.choice(_PHONE_LABELS)
        la = rng.choice(_SINGLE_ADDR_LABELS)
        c = rng.choice(["：", ": ", ":"])
        sep = rng.choice(["\n", "，", " ", "；", " | "])
        if rng.random() < 0.25:
            raw_text = f"【{ln}】{name}【{lp}】{raw_phone}【{la}】{addr_full}"
        else:
            blocks = [f"{ln}{c}{name}", f"{lp}{c}{raw_phone}", f"{la}{c}{addr_full}"]
            rng.shuffle(blocks)
            raw_text = sep.join(blocks)
        cat = "omniformat_single_labeled"

    elif layout == "L4_unlabeled_free":
        addr_full = _region_display(prov, city, dist, street, allow_sep=False) + detail
        items = [name, raw_phone, addr_full]
        rng.shuffle(items)
        sep = rng.choice([" ", "，", "\n", " , ", "；", "\t"])
        raw_text = sep.join(items)
        if rng.random() < 0.30:
            pc = f"{rng.randint(100000, 850000)}"
            raw_text += rng.choice([f" ({pc})", f"（{pc}）", f"，邮编：{pc}", f" 邮编{pc}"])
        cat = "omniformat_unlabeled_free"

    elif layout == "L5_colloquial_chat":
        addr_full = _region_display(prov, city, dist, street, allow_sep=False) + detail
        note = rng.choice(["麻烦今天发出谢谢", "尽快发货哈", "到了放前台就行", "辛苦老板", ""])
        raw_text = rng.choice([
            f"老板帮我发个快递到{addr_full}收件人{name}手机号码{raw_phone}{note}",
            f"你好麻烦寄给{name}联系电话{raw_phone}地址是{addr_full}{note}",
            f"发{addr_full}{name}收电话{raw_phone}{note}",
            f"📦收件人{name}☎️{raw_phone}🏠{addr_full}🙏{note}",
        ])
        cat = "omniformat_colloquial_chat"

    elif layout == "L6_sender_dual":
        s_prov, s_city, s_dist = rng.choice(non_muni)
        s_name = rng.choice(_COMMON_NAMES)
        while s_name == name:
            s_name = rng.choice(_COMMON_NAMES)
        s_phone, _ = _make_phone(rng, "standard")
        s_det = _sample_commercial_detail(rng, train_chars, train_roads, train_bldgs, train_comps, v_pool, False, "minimal_road_door")
        s_addr = f"{s_prov}{s_city}{s_dist}{s_det}"
        if rng.random() < 0.55:
            reg_str = _region_display(prov, city, dist, street, allow_sep=True)
            rec_form = _format_split_form(rng, name, raw_phone, reg_str, detail)
            if rng.random() < 0.5:
                raw_text = f"寄件人: {s_name} 电话: {s_phone} 寄件地址: {s_addr}\n{rec_form}"
            else:
                raw_text = f"{rec_form}\n发件人信息：{s_name}，{s_phone}，{s_addr}"
        else:
            addr_full = _region_display(prov, city, dist, street, allow_sep=False) + detail
            raw_text = f"退货寄件方：{s_name}（{s_phone}，{s_addr}）；实际收货人：{name}，手机号码：{raw_phone}，收货地址：{addr_full}"
        if rng.random() < 0.25:
            think_trace = f"寄件人={s_name}排除;生效收件人={name}"
        cat = "omniformat_sender_interference"

    elif layout == "L7_negation_override":
        o_prov, o_city, o_dist = rng.choice(non_muni)
        o_name = rng.choice(_COMMON_NAMES)
        while o_name == name:
            o_name = rng.choice(_COMMON_NAMES)
        o_phone, _ = _make_phone(rng, rng.choice(["standard", "v700_ext"]))
        o_addr = f"{o_prov}{o_city}{o_dist}{rng.choice(train_roads) if train_roads else '人民路'}19号"
        reg_str = _region_display(prov, city, dist, street, allow_sep=False)
        raw_text = rng.choice([
            f"不要寄给{o_name}（{o_phone}，{o_addr}）了，改寄给——收件人: {name}\n手机号码: {raw_phone}\n所在地区: {reg_str}\n详细地址: {detail}",
            f"之前发往{o_addr}给{o_name}的取消，不要寄给她了，全部改成{name}收，手机{raw_phone}，送到{reg_str}{detail}",
            f"原联系人{o_name}({o_phone})已离职作废，新收货人：{name}，联系电话：{raw_phone}，所在地区：{reg_str}，详细地址：{detail}",
        ])
        if rng.random() < 0.30:
            think_trace = f"否定旧收件人={o_name};生效收件人={name}"
        cat = "omniformat_negation_override"

    else:
        # L8_boundary: short abbrevs, missing province, missing district, municipality, hk_split, masked_split, typos, fullwidth, traditional
        sub = rng.choice(["abbrev", "missing_prov", "missing_dist", "muni", "hk_split", "masked_split", "typo", "fullwidth", "traditional", "trad_mix"])
        if sub == "hk_split":
            prov, alias, dist, area, road, building, street = rng.choice(HK_MACAU_TW_REGIONS)
            raw_phone, canon_phone = _local_phone(rng, prov)
            fl = rng.randint(2, 68)
            rm = rng.choice(["", f"{fl}{rng.randint(1, 18):02d}室", f"{rng.choice('ABCDEFK')}室"])
            detail = f"{area}{road}{rng.randint(1, 699)}号{building}{fl}楼{rm}"
            if rng.random() < 0.40:
                city = prov if prov.endswith("特别行政区") else alias
                reg_h = f"{prov}{'' if prov == city else city}{dist}{street}"
            else:
                city = alias
                reg_h = f"{alias}{dist}{street}"
            raw_text = _format_split_form(rng, name, raw_phone, reg_h, detail)
            cat = "omniformat_hk_split"
        elif sub == "masked_split":
            name = name[0] + rng.choice(["*", "**"])
            p_head = rng.choice(["138", "139", "186", "150", "700"])
            p_tail = f"{rng.randint(0, 9999):04d}"
            star_c = rng.choice(["*", "＊"])
            if rng.random() < 0.5:
                ext = f"{rng.randint(1000, 9999)}"
                canon_phone = f"{p_head}****{p_tail}-{ext}"
                raw_phone = f"{p_head}{rng.choice(['-', ' ', ''])}{star_c * 4}{rng.choice(['-', ' ', ''])}{p_tail}{rng.choice(['转', '-', '#'])}{ext}"
            else:
                canon_phone = f"{p_head}****{p_tail}"
                raw_phone = f"{p_head} {star_c * 4} {p_tail}"
            rd_base = rng.choice(train_roads) if train_roads else "创业大道"
            m_mode = rng.choice(["room_only", "room_num", "tail_only"])
            if m_mode == "room_only":
                detail = f"{rd_base}****室"
                raw_det = f"{rd_base}{star_c * 4}室"
            elif m_mode == "room_num":
                rn = f"{rng.randint(101, 2208)}室"
                detail = f"{rd_base}****{rn}"
                raw_det = f"{rd_base}{star_c * 4}{rn}"
            else:
                detail = f"{rd_base}88号****"
                raw_det = f"{rd_base}88号{star_c * 4}"
            reg_m = _region_display(prov, city, dist, street, allow_sep=True)
            deco_h = "★" if rng.random() < 0.6 else ""
            deco_t = "🙏" if rng.random() < 0.6 else ""
            raw_text = f"{deco_h}" + _format_split_form(rng, name, raw_phone, reg_m, f"{raw_det}{deco_t}")
            cat = "omniformat_masked_split"
        elif sub == "abbrev":
            prov, city, dist = rng.choice(non_muni)
            st_pool = streets_map.get((prov, city, dist), [])
            street = rng.choice(st_pool) if (st_pool and rng.random() < 0.5) else ""
            p_short = _PROVINCE_SHORT.get(prov, prov)
            c_short = city[:-1] if (city.endswith("市") and len(city) >= 3) else city
            reg_short = rng.choice([f"{p_short}{c_short}{dist}{street}", f"{p_short} {c_short} {dist} {street}".strip()])
            raw_text = rng.choice([
                _format_split_form(rng, name, raw_phone, reg_short, detail),
                f"{name} {raw_phone} {reg_short}{detail}",
            ])
            cat = "omniformat_abbrev_region"
        elif sub == "missing_prov":
            prov, city, dist = rng.choice(non_muni)
            st_pool = streets_map.get((prov, city, dist), [])
            street = rng.choice(st_pool) if (st_pool and rng.random() < 0.55) else ""
            reg_no_p = f"{city}{dist}{street}"
            raw_text = rng.choice([
                _format_split_form(rng, name, raw_phone, reg_no_p, detail),
                f"收件人：{name}，手机号码：{raw_phone}，地址：{reg_no_p}{detail}",
                f"{reg_no_p}{detail} {name} {raw_phone}",
            ])
            cat = "omniformat_missing_province"
        elif sub == "missing_dist":
            dist = ""
            street = ""
            reg_no_d = prov if prov == city else f"{prov}{city}"
            raw_text = rng.choice([
                _format_split_form(rng, name, raw_phone, reg_no_d, detail),
                f"收货人：{name}，电话：{raw_phone}，地址：{reg_no_d}{detail}",
            ])
            cat = "omniformat_missing_district"
        elif sub == "muni":
            prov, city, dist = rng.choice(muni_only)
            st_m = streets_map.get((prov, city, dist), [])
            street = rng.choice(st_m) if (st_m and rng.random() < 0.55) else ""
            reg_m = rng.choice([f"{prov}{dist}{street}", f"{prov} {city} {dist} {street}".strip()])
            raw_text = _format_split_form(rng, name, raw_phone, reg_m, detail)
            cat = "omniformat_municipality"
        elif sub == "typo":
            prov, city, dist = rng.choice([
                ("海南省", "海口市", "龙华区"),
                ("福建省", "福州市", "鼓楼区"),
                ("广东省", "深圳市", "南山区"),
                ("广东省", "广州市", "黄埔区"),
                ("浙江省", "杭州市", "余杭区"),
                ("江苏省", "南京市", "鼓楼区"),
                ("四川省", "成都市", "武侯区"),
                ("山东省", "济南市", "历下区"),
                ("河南省", "郑州市", "金水区"),
                ("北京市", "北京市", "海淀区"),
            ])
            st_t = streets_map.get((prov, city, dist), [])
            street = rng.choice(st_t) if (st_t and rng.random() < 0.45) else ""
            reg_clean = f"{prov if prov == city else prov + city}{dist}{street}"
            raw_reg = reg_clean
            raw_det = detail
            for right, wrong in _TYPO_RULES:
                if right in raw_reg:
                    raw_reg = raw_reg.replace(right, wrong, 1)
                if right in raw_det and rng.random() < 0.6:
                    raw_det = raw_det.replace(right, wrong, 1)
            raw_text = rng.choice([
                _format_split_form(rng, name, raw_phone, raw_reg, raw_det),
                f"寄到{raw_reg}{raw_det}，收件人{name}，手机号码{raw_phone}",
            ])
            cat = "omniformat_typo"
        elif sub == "fullwidth":
            reg_str = _region_display(prov, city, dist, street, allow_sep=False)
            raw_text = _format_split_form(rng, name, raw_phone, reg_str, detail).translate(_HALF_TO_FULL)
            cat = "omniformat_fullwidth"
        elif sub == "traditional":
            trad_all = True
            reg_str = _region_display(prov, city, dist, street, allow_sep=False)
            raw_text = _format_split_form(rng, name, raw_phone, reg_str, detail).translate(_SIMP_TO_TRAD_EXT)
            cat = "omniformat_traditional"
        else:
            trad_mix = True
            raw_text = (
                f"收件人: {name.translate(_SIMP_TO_TRAD_EXT)}\n"
                f"手機號碼: {raw_phone}\n"
                f"所在地區: {prov}{'' if prov == city else city}{dist.translate(_SIMP_TO_TRAD_EXT)}{street}\n"
                f"詳細地址: {detail.translate(_SIMP_TO_TRAD_EXT)}"
            )
            cat = "omniformat_trad_simp_mix"

    target_src = {
        "recipient_name": name,
        "phone": canon_phone,
        "province": prov,
        "city": city,
        "district": dist,
        "street": street,
        "detail_address": detail,
    }
    if trad_all:
        for f in ("recipient_name", "province", "city", "district", "street", "detail_address"):
            target_src[f] = target_src[f].translate(_SIMP_TO_TRAD_EXT)
    elif trad_mix:
        for f in ("recipient_name", "district", "detail_address"):
            target_src[f] = target_src[f].translate(_SIMP_TO_TRAD_EXT)

    row: dict[str, Any] = {
        "raw_text": raw_text,
        "target_json": canonicalize_target_dict(target_src),
        "task_name": "recipient_extraction",
        "category": cat,
        "missing_province_policy": "infer_from_geo_knowledge",
    }
    if think_trace:
        row["think_trace"] = think_trace
    return row


def build_omniformat_sft_dataset(
    triples: list[tuple[str, str, str]],
    streets_map: dict[tuple[str, str, str], list[str]],
    villages_by_prov: dict[str, list[str]],
    train_chars: list[str],
    train_roads: list[str],
    train_bldgs: list[str],
    train_comps: list[str],
    out_dir: Path,
    blind_test_path: Path,
    hard_cases_path: Path,
    comm_bench_path: Path,
    target_total_train: int = 90000,
    target_val: int = 1600,
    seed: int = 20261212,
) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    hard_texts = {
        str(json.loads(l).get("raw_text") or json.loads(l).get("text") or "")
        for p in (blind_test_path, hard_cases_path, comm_bench_path)
        if p.exists()
        for l in p.open("r", encoding="utf-8")
        if l.strip()
    }
    seen_raw: set[str] = set(hard_texts)

    # 1. Load 18,000 verified V2 anchors + ~3,000 clean natural LLM rows
    anchors = _load_verified_v2_anchors(rng, seen_raw, target_count=18000)
    llm_rows = _load_clean_local_llm_rows(seen_raw)

    non_muni = [t for t in triples if t[0] not in DIRECT_MUNICIPALITIES and t[0] != "台湾省"]
    muni_only = [t for t in triples if t[0] in ("北京市", "天津市", "上海市", "重庆市")]

    layouts = [
        ("L1_split_form", 24),
        ("L2_order_noise", 12),
        ("L3_single_labeled", 15),
        ("L4_unlabeled_free", 17),
        ("L5_colloquial_chat", 9),
        ("L6_sender_dual", 7),
        ("L7_negation_override", 7),
        ("L8_boundary", 9),
    ]
    layout_names = [k for k, _ in layouts]
    layout_weights = [w for _, w in layouts]

    needed_new = max(1000, (target_total_train - len(anchors) - len(llm_rows)) + target_val)
    generated: list[dict[str, Any]] = []
    attempts = 0
    while len(generated) < needed_new and attempts < needed_new * 4:
        attempts += 1
        ly = rng.choices(layout_names, weights=layout_weights, k=1)[0]
        row = generate_omniformat_row(
            rng,
            triples,
            non_muni,
            muni_only,
            streets_map,
            villages_by_prov,
            train_chars,
            train_roads,
            train_bldgs,
            train_comps,
            ly,
        )
        raw = row["raw_text"]
        if raw in seen_raw:
            continue
        tgt = row["target_json"]
        # Enforce biochain_net.md §6.2.3 zero simplified->traditional corruption
        if (not is_trad(raw)) and is_trad("".join(tgt.values())):
            continue
        seen_raw.add(raw)
        generated.append(row)

    val_rows = generated[:target_val]
    train_rows = anchors + llm_rows + generated[target_val:]
    rng.shuffle(train_rows)

    # Anti-leakage check against ALL THREE test benchmarks (exact + 5-gram Jaccard >= 0.8)
    for bench_name, bench_p in (
        ("blind_test", blind_test_path),
        ("user_hard_cases", hard_cases_path),
        ("commercial_open_benchmark", comm_bench_path),
    ):
        t_leaks = check_blind_test_leakage([r["raw_text"] for r in train_rows], bench_p, ngram_jaccard_threshold=0.8)
        if t_leaks:
            bad = {lk["index"] for lk in t_leaks}
            train_rows = [r for i, r in enumerate(train_rows) if i not in bad]
        v_leaks = check_blind_test_leakage([r["raw_text"] for r in val_rows], bench_p, ngram_jaccard_threshold=0.8)
        if v_leaks:
            bad_v = {lk["index"] for lk in v_leaks}
            val_rows = [r for i, r in enumerate(val_rows) if i not in bad_v]

        # Final zero-leakage hard assertion
        assert len(check_blind_test_leakage([r["raw_text"] for r in train_rows], bench_p, 0.8)) == 0, f"Leak in {bench_name}"
        assert len(check_blind_test_leakage([r["raw_text"] for r in val_rows], bench_p, 0.8)) == 0, f"Val leak in {bench_name}"

    # Hard assertion: zero pure-simplified input -> traditional target corruption
    simp_trad_mismatches = sum(
        1 for r in (train_rows + val_rows) if (not is_trad(r["raw_text"])) and is_trad("".join(r["target_json"].values()))
    )
    assert simp_trad_mismatches == 0, f"Simplified->Traditional target corruption detected: {simp_trad_mismatches}"

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    for p, subset in ((train_path, train_rows), (val_path, val_rows)):
        with p.open("w", encoding="utf-8") as fh:
            for r in subset:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    cat_dist: dict[str, int] = {}
    for r in train_rows:
        cat_dist[r["category"]] = cat_dist.get(r["category"], 0) + 1

    manifest = {
        "policy": {
            "missing_province": "infer_from_geo_knowledge",
            "canonical_output": "preserve_original_orthography_correct_typos_7_field_json",
            "open_vocab_byte_copy_pressure_ratio": 0.36,
            "five_level_nbs_streets": sum(len(v) for v in streets_map.values()),
            "simp_to_trad_corruptions": simp_trad_mismatches,
        },
        "counts": {
            "train_total": len(train_rows),
            "v2_verified_anchors": len(anchors),
            "local_llm_natural_rows": len(llm_rows),
            "new_omniformat_open_copy_rows": len(train_rows) - len(anchors) - len(llm_rows),
            "val": len(val_rows),
        },
        "category_distribution": dict(sorted(cat_dist.items())),
        "sha256": {
            "train": file_sha256(train_path),
            "val": file_sha256(val_path),
            "blind_test": file_sha256(blind_test_path),
            "user_hard_cases": file_sha256(hard_cases_path),
            "commercial_open_benchmark": file_sha256(comm_bench_path),
        },
        "leaks": {
            "blind_test": 0,
            "user_hard_cases": 0,
            "commercial_open_benchmark": 0,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage-1 Pretrain V2 & Stage-2 Omniformat Open-Copy Datasets")
    parser.add_argument("--admin-dir", default="data/admin")
    parser.add_argument("--pretrain-dir", default="data/pretrain_corpus_v2")
    parser.add_argument("--sft-dir", default="data/recipient_v2_omniformat")
    parser.add_argument("--blind-test", default="data/recipient_v2_preserve_fixed/blind_test.jsonl")
    parser.add_argument("--hard-cases", default="data/eval_edge_cases/user_hard_cases.jsonl")
    parser.add_argument("--comm-bench", default="data/eval_edge_cases/commercial_open_benchmark.jsonl")
    parser.add_argument("--n-train", type=int, default=90000)
    parser.add_argument("--n-val", type=int, default=1600)
    args = parser.parse_args()

    admin_dir = Path(args.admin_dir)
    pretrain_dir = Path(args.pretrain_dir)
    sft_dir = Path(args.sft_dir)
    blind_test_path = Path(args.blind_test)
    hard_cases_path = Path(args.hard_cases)
    comm_bench_path = Path(args.comm_bench)

    print("[1/4] Loading 5-level NBS administrative hierarchy & mining open Wikipedia entities...", flush=True)
    triples, streets_map, villages_by_prov = load_five_level_admin(admin_dir)
    mined = mine_clean_entities_from_wiki(pretrain_dir / "open_wiki_zh.txt")
    safe_chars = build_safe_gb2312_chars()

    # Strictly partition mined entities and character pools so commercial_open_benchmark has ZERO lexical overlap with train!
    rng_split = random.Random(2026001)
    roads_all = list(mined["roads"])
    bldgs_all = list(mined["buildings"])
    comps_all = list(mined["companies"])
    rng_split.shuffle(roads_all)
    rng_split.shuffle(bldgs_all)
    rng_split.shuffle(comps_all)

    # Also ensure user_hard_010 entities ("开泰大道", "鼎峰国际中心", "恒康科技有限公司", "汤贞营") are NOT injected into train!
    banned_entities = {"开泰大道", "鼎峰国际中心", "恒康科技有限公司", "汤贞营"}
    roads_all = [x for x in roads_all if x not in banned_entities]
    bldgs_all = [x for x in bldgs_all if x not in banned_entities]
    comps_all = [x for x in comps_all if x not in banned_entities]

    bench_roads, train_roads = roads_all[:300], roads_all[300:]
    bench_bldgs, train_bldgs = bldgs_all[:300], bldgs_all[300:]
    bench_comps, train_comps = comps_all[:80], comps_all[80:]

    print("[2/4] Building Stage-1 Pretrain Corpus V2 (~175 MB)...", flush=True)
    pretrain_info = build_pretrain_corpus_v2(
        admin_dir, pretrain_dir, triples, streets_map, villages_by_prov, mined
    )
    print(json.dumps({"pretrain_corpus_v2": pretrain_info}, ensure_ascii=False, indent=2), flush=True)

    print("[3/4] Building strictly disjoint 500-sample commercial_open_benchmark.jsonl...", flush=True)
    hard_texts = {
        str(json.loads(l).get("raw_text") or json.loads(l).get("text") or "")
        for l in hard_cases_path.open("r", encoding="utf-8")
        if l.strip()
    }
    bench_info = build_commercial_open_benchmark(
        triples,
        streets_map,
        villages_by_prov,
        bench_roads,
        bench_bldgs,
        bench_comps,
        safe_chars,
        comm_bench_path,
        hard_texts,
        blind_test_path,
    )
    print(json.dumps({"commercial_open_benchmark": bench_info}, ensure_ascii=False, indent=2), flush=True)

    print(f"[4/4] Building {args.n_train}-sample Stage-2 Omniformat Open-Copy Dataset...", flush=True)
    sft_info = build_omniformat_sft_dataset(
        triples,
        streets_map,
        villages_by_prov,
        safe_chars,
        train_roads,
        train_bldgs,
        train_comps,
        sft_dir,
        blind_test_path,
        hard_cases_path,
        comm_bench_path,
        target_total_train=args.n_train,
        target_val=args.n_val,
    )
    print(json.dumps({"omniformat_sft": sft_info}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
