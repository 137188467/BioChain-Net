"""Scratch: exhaustive geo-mapping augmentation + full-enumeration geo probe.

Zero-LLM deterministic composition from data/admin division tree.
Emits NEW files only (never overwrites existing splits):
  - data/recipient_v2_geo_exhaustive/train_geo_aug.jsonl  (常驻不可丢弃层, CONSTRAINTS.md 五)
  - data/eval_geo_probe/geo_probe.jsonl                   (全枚举 P0 探针)

Categories: geo_province_infer / geo_province_fidelity / geo_short_abbrev /
geo_county_city_boundary. All simplified Chinese in/out (omniformat orthography
contract untouched). Exact-overlap leak check vs blind/commercial/user_hard/val.
"""
from __future__ import annotations
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from src.data.build_v2_datasets import (
    DIRECT_MUNICIPALITIES,
    _HALF_TO_FULL,
    _make_detail,
    _make_open_street,
    _make_phone,
    _sample_diverse_name,
)
from src.data.sft_dataset import check_blind_test_leakage

PROV_SHORT = {
    "广西壮族自治区": "广西", "宁夏回族自治区": "宁夏", "内蒙古自治区": "内蒙古",
    "新疆维吾尔自治区": "新疆", "西藏自治区": "西藏",
}


def prov_short(name: str) -> str:
    if name in PROV_SHORT:
        return PROV_SHORT[name]
    return name.rstrip("省市")


def load_admin_tree(admin_dir: Path):
    provs = {p["code"]: p["name"] for p in json.loads((admin_dir / "provinces.json").read_text(encoding="utf-8"))}
    cities_raw = json.loads((admin_dir / "cities.json").read_text(encoding="utf-8"))
    city_of: dict[str, tuple[str, str, str]] = {}  # cityCode -> (prov, city_gold, city_raw_name)
    for c in cities_raw:
        p_name = provs[c["provinceCode"]]
        raw = c["name"]
        gold = p_name if (p_name in DIRECT_MUNICIPALITIES or raw in ("市辖区", "县", "省直辖县级行政区划", "自治区直辖县级行政区划")) else raw
        city_of[c["code"]] = (p_name, gold, raw)
    areas_raw = json.loads((admin_dir / "areas.json").read_text(encoding="utf-8"))
    # areaCode -> (prov, city_gold, district, is_county_city)
    areas: dict[str, tuple[str, str, str, bool]] = {}
    for a in areas_raw:
        info = city_of.get(a["cityCode"])
        if info is None:
            continue
        p_name, c_gold, c_raw = info
        if c_gold == p_name and p_name not in DIRECT_MUNICIPALITIES:
            continue  # 省直辖县级：口径易歧义，跳过
        areas[a["code"]] = (p_name, c_gold, a["name"], a["name"].endswith("市") and c_raw not in ("市辖区",))
    streets_raw = json.loads((admin_dir / "streets.json").read_text(encoding="utf-8"))
    streets_by_area: dict[str, list[str]] = defaultdict(list)
    for s in streets_raw:
        if s["areaCode"] in areas:
            streets_by_area[s["areaCode"]].append(s["name"])
    by_city: dict[str, list[str]] = defaultdict(list)  # city_gold -> [areaCode]
    for code, (_, c_gold, _, _) in areas.items():
        by_city[c_gold].append(code)
    return provs, areas, streets_by_area, by_city


def noisy_phone(raw: str, canon: str, rng: random.Random) -> str:
    level = rng.random()
    p = raw
    if level < 0.15:
        p = p.translate(_HALF_TO_FULL)
    elif level < 0.25:
        p = "＋８６　" + p
    elif level < 0.32 and re.fullmatch(r"1\d{10}", canon):
        p = f"{canon[:3]}--{canon[3:7]}{canon[7:]}"
    if rng.random() < 0.12:
        pos = rng.randrange(2, len(p) - 2)
        p = p[:pos] + rng.choice(["✨", "📱", "★"]) + p[pos:]
    return p


def compose(rng, name, phone, region, detail, style):
    if style == "glued_cn":
        return f"收件人：{name}，手机号码：{phone}，地址：{region}{detail}"
    if style == "multiline":
        return f"收件人: {name}\n手机号码: {phone}\n所在地区: {region}\n详细地址: {detail}"
    if style == "space":
        return f"{name} {phone} {region} {detail}"
    if style == "sendto":
        return f"寄给{name}，{phone}，{region}{detail}"
    if style == "brackets":
        return f"【收货人】{name}【电话】{phone}【地址】{region}{detail}"
    if style == "chatty":
        lead = rng.choice(["老板帮我寄一下", "麻烦发到这个地址", "辛苦发顺丰", "帮我寄个件"])
        tail = rng.choice(["今天务必发出谢谢", "明天能到吗", "收到请回复", "急用，谢谢"])
        return f"{lead}{region}{detail}收件人{name}手机号码{phone}{tail}"
    return f"收件人：{name}，手机：{phone}，{region}{detail}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--admin-dir", default="data/admin")
    ap.add_argument("--blind-test", default="data/recipient_v2_preserve_fixed/blind_test.jsonl")
    ap.add_argument("--out-train", default="data/recipient_v2_geo_exhaustive/train_geo_aug.jsonl")
    ap.add_argument("--out-probe", default="data/eval_geo_probe/geo_probe.jsonl")
    ap.add_argument("--city-reps", type=int, default=4)
    ap.add_argument("--skip-existing", default=None, help="jsonl whose raw_texts are pre-loaded into the dedup set")
    ap.add_argument("--boost-cities", default=None, help="JSON list of city names to emit 3x extra reps")
    ap.add_argument("--no-probe", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    provs, areas, streets_by_area, by_city = load_admin_tree(Path(a.admin_dir))

    def make_row(raw, name, canon, prov, city, dist, street, detail, cat):
        return {
            "raw_text": raw,
            "target_json": {
                "recipient_name": name, "phone": canon, "province": prov, "city": city,
                "district": dist, "street": street, "detail_address": detail,
            },
            "task_name": "recipient_extraction",
            "category": cat,
            "missing_province_policy": "infer_from_geo_knowledge",
        }

    def rand_area(city_gold):
        return rng.choice(by_city[city_gold])

    rows: list[dict] = []
    seen: set[str] = set()
    if a.skip_existing:
        with open(a.skip_existing, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    seen.add(json.loads(line)["raw_text"])
    boost = set(json.loads(Path(a.boost_cities).read_text(encoding="utf-8"))) if a.boost_cities else set()

    def emit(raw, *args):
        if raw in seen:
            return
        seen.add(raw)
        rows.append(make_row(raw, *args))

    cities = sorted(by_city.keys())
    county_cities = [c for c, (p, cg, d, is_cc) in areas.items() if is_cc and d.endswith("市")]

    # A. 342 城市推省穷举（缺省份），每城 N 个区县变体；加权城市再加 3 倍
    for city_gold in cities:
        reps = a.city_reps + (3 * a.city_reps if city_gold in boost else 0)
        for _ in range(reps):
            ac = rand_area(city_gold)
            prov, _, dist, _ = areas[ac]
            st_list = streets_by_area.get(ac, [])
            street = rng.choice(st_list) if st_list and rng.random() < 0.7 else ""
            detail = _make_detail(rng)
            name = _sample_diverse_name(rng, None)
            raw_phone, canon = _make_phone(rng, "standard")
            phone = noisy_phone(raw_phone, canon, rng)
            style = rng.choice(["glued_cn", "multiline", "space", "sendto", "brackets"])
            region = f"{city_gold}{dist}{street}" if style == "multiline" else f"{city_gold}{dist}{street}"
            if style == "space":
                region = f"{city_gold} {dist}" + (f" {street}" if street else "")
            emit(compose(rng, name, phone, region, detail, style), name, canon, prov, city_gold, dist, street, detail, "geo_province_infer")

    # B. 显式省份保真：每城 1 条 + 每省 3 条 chatty 强化（487 形态）
    for city_gold in cities:
        ac = rand_area(city_gold)
        prov, _, dist, _ = areas[ac]
        detail = _make_detail(rng)
        name = _sample_diverse_name(rng, None)
        raw_phone, canon = _make_phone(rng, "standard")
        region = f"{prov}{city_gold}{dist}" if city_gold != prov else f"{prov}{dist}"
        emit(compose(rng, name, raw_phone, region, detail, "glued_cn"), name, canon, prov, city_gold, dist, "", detail, "geo_province_fidelity")
    for prov_name in provs.values():
        prov_cities = [c for c in cities if any(areas[ac][0] == prov_name for ac in by_city[c])]
        for _ in range(3):
            city_gold = rng.choice(prov_cities)
            ac = rand_area(city_gold)
            _, _, dist, _ = areas[ac]
            detail = _make_detail(rng)
            name = _sample_diverse_name(rng, None)
            raw_phone, canon = _make_phone(rng, "standard")
            region = f"{prov_name}{city_gold}{dist}" if city_gold != prov_name else f"{prov_name}{dist}"
            emit(compose(rng, name, raw_phone, region, detail, "chatty"), name, canon, prov_name, city_gold, dist, "", detail, "geo_province_fidelity")

    # C. 县级市 + 镇/街道边界（255/262 形态）
    for ac in county_cities:
        prov, city_gold, dist, _ = areas[ac]
        st_list = streets_by_area.get(ac, [])
        if not st_list:
            continue
        for _ in range(2):
            street = rng.choice(st_list)
            detail = _make_detail(rng)
            name = _sample_diverse_name(rng, None)
            raw_phone, canon = _make_phone(rng, "standard")
            if rng.random() < 0.5:
                region = f"{prov_short(prov)} {prov_short(city_gold) if city_gold.endswith('市') else city_gold} {dist}{street}"
                style = "space"
            else:
                region = f"{city_gold}{dist}{street}"
                style = "glued_cn"
            emit(compose(rng, name, raw_phone, region, detail, style), name, canon, prov, city_gold, dist, street, detail, "geo_county_city_boundary")

    # D. 短省称 + 短城称（short_prov_city_abbrev 形态）
    for prov_name in provs.values():
        prov_cities = [c for c in cities if any(areas[ac][0] == prov_name for ac in by_city[c])]
        for _ in range(6):
            city_gold = rng.choice(prov_cities)
            ac = rand_area(city_gold)
            _, _, dist, _ = areas[ac]
            st_list = streets_by_area.get(ac, [])
            street = rng.choice(st_list) if st_list and rng.random() < 0.5 else ""
            detail = _make_detail(rng)
            name = _sample_diverse_name(rng, None)
            raw_phone, canon = _make_phone(rng, "standard")
            c_short = prov_short(city_gold) if city_gold != prov_name else prov_name
            region = f"{prov_short(prov_name)} {c_short} {dist}{street}"
            emit(compose(rng, name, raw_phone, region, detail, "glued_cn"), name, canon, prov_name, city_gold, dist, street, detail, "geo_short_abbrev")

    # E. 自治州/地区/盟长尾强调（阿勒泰形态），每个 4 条
    special = [c for c in cities if c.endswith(("自治州", "地区", "盟"))]
    for city_gold in special:
        for _ in range(4):
            ac = rand_area(city_gold)
            prov, _, dist, _ = areas[ac]
            st_list = streets_by_area.get(ac, [])
            street = rng.choice(st_list) if st_list and rng.random() < 0.5 else ""
            detail = _make_detail(rng)
            name = _sample_diverse_name(rng, None)
            raw_phone, canon = _make_phone(rng, "standard")
            emit(compose(rng, name, raw_phone, f"{city_gold}{dist}{street}", detail, "sendto"), name, canon, prov, city_gold, dist, street, detail, "geo_province_infer")

    # ---- 探针集：与训练集不同模板措辞、不同随机性 ----
    probe: list[dict] = []
    pseen: set[str] = set()
    if not a.no_probe:
        prng = random.Random(a.seed + 1000)

        def pemit(raw, *args):
            if raw in pseen or raw in seen:
                return
            pseen.add(raw)
            probe.append(make_row(raw, *args))

        # P1: 342 城市推省全枚举（盲测"寄给"句式）
        for city_gold in cities:
            ac = prng.choice(by_city[city_gold])
            prov, _, dist, _ = areas[ac]
            st_list = streets_by_area.get(ac, [])
            street = prng.choice(st_list) if st_list and prng.random() < 0.6 else ""
            detail = _make_detail(prng)
            name = _sample_diverse_name(prng, None)
            raw_phone, canon = _make_phone(prng, "standard")
            pemit(f"寄给{name}，{raw_phone}，{city_gold}{dist}{street}{detail}", name, canon, prov, city_gold, dist, street, detail, "geo_probe_province_infer")
        # P2: 省级保真 31×2
        for prov_name in provs.values():
            prov_cities = [c for c in cities if any(areas[ac][0] == prov_name for ac in by_city[c])]
            for _ in range(2):
                city_gold = prng.choice(prov_cities)
                ac = prng.choice(by_city[city_gold])
                _, _, dist, _ = areas[ac]
                detail = _make_detail(prng)
                name = _sample_diverse_name(prng, None)
                raw_phone, canon = _make_phone(prng, "standard")
                region = f"{prov_name}{city_gold}{dist}" if city_gold != prov_name else f"{prov_name}{dist}"
                pemit(f"帮我寄一下{region}{detail}，收件人{name}，手机{raw_phone}", name, canon, prov_name, city_gold, dist, "", detail, "geo_probe_province_fidelity")
        # P3: 县级市边界抽样 150
        for ac in prng.sample(county_cities, min(150, len(county_cities))):
            prov, city_gold, dist, _ = areas[ac]
            st_list = streets_by_area.get(ac, [])
            if not st_list:
                continue
            street = prng.choice(st_list)
            detail = _make_detail(prng)
            name = _sample_diverse_name(prng, None)
            raw_phone, canon = _make_phone(prng, "standard")
            pemit(f"{name} {raw_phone} {prov_short(prov)} {prov_short(city_gold) if city_gold.endswith('市') else city_gold} {dist}{street}{detail}", name, canon, prov, city_gold, dist, street, detail, "geo_probe_county_boundary")

    # 零泄漏：盲测 + 商业基准 + 高难集 + 训练集互斥
    leaks = check_blind_test_leakage([r["raw_text"] for r in rows + probe], a.blind_test)
    if leaks:
        raise SystemExit(f"blind leakage detected: {len(leaks)} first={leaks[0]}")
    for extra in ["data/eval_edge_cases/commercial_open_benchmark.jsonl", "data/eval_edge_cases/user_hard_cases.jsonl"]:
        extra_texts = set()
        with open(extra, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    extra_texts.add(str(d.get("raw_text") or d.get("text") or ""))
        for r in rows + probe:
            if r["raw_text"] in extra_texts:
                raise SystemExit(f"extra-set leakage in {extra}: {r['raw_text'][:60]}")

    Path(a.out_train).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_train).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    if not a.no_probe:
        Path(a.out_probe).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_probe).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in probe) + "\n", encoding="utf-8")

    from collections import Counter
    print("train:", len(rows), dict(Counter(r["category"] for r in rows)))
    print("probe:", len(probe), dict(Counter(r["category"] for r in probe)))
    print("cities covered:", len(cities), "county-level cities:", len(county_cities))


if __name__ == "__main__":
    main()
