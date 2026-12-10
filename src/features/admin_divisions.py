"""全国行政区划权威词典（含自治区、特别行政区、台湾省）。

大陆省/市/区县三级数据来自公开权威数据集（data/admin/*.json，国家统计局口径），
香港/澳门特别行政区与台湾省手动补全。供收件人识别内核与语料生成器共用。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "admin"

# 直辖市省级码（其“市”级即省级本身，区县直接挂载）
_MUNICIPALITY_CODES = {"11", "12", "31", "50"}


def _load(name: str) -> list:
    return json.loads((_DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))


# 特别行政区与台湾省补全（数据集仅含大陆 31 省级）
_EXTRA_PROVINCES: Dict[str, Dict[str, List[str]]] = {
    "香港特别行政区": {
        "香港特别行政区": [
            "中西区", "湾仔区", "东区", "南区", "油尖旺区", "深水埗区", "九龙城区",
            "黄大仙区", "观塘区", "葵青区", "荃湾区", "屯门区", "元朗区", "北区",
            "大埔区", "沙田区", "西贡区", "离岛区",
        ],
    },
    "澳门特别行政区": {
        "澳门特别行政区": [
            "花地玛堂区", "圣安多尼堂区", "大堂区", "望德堂区", "风顺堂区",
            "嘉模堂区", "圣方济各堂区", "路氹城",
        ],
    },
    "台湾省": {
        "台北市": ["中正区", "大同区", "中山区", "松山区", "大安区", "万华区", "信义区", "士林区", "北投区", "内湖区", "南港区", "文山区"],
        "新北市": ["板桥区", "三重区", "中和区", "永和区", "新庄区", "新店区", "树林区", "莺歌区", "三峡区", "淡水区", "汐止区", "瑞芳区"],
        "桃园市": ["桃园区", "中坜区", "大溪区", "杨梅区", "芦竹区", "大园区", "龟山区", "八德区", "龙潭区", "平镇区"],
        "台中市": ["中区", "东区", "南区", "西区", "北区", "北屯区", "西屯区", "南屯区", "太平区", "大里区", "雾峰区", "乌日区"],
        "台南市": ["中西区", "东区", "南区", "北区", "安平区", "安南区", "永康区", "归仁区", "新化区", "左镇区", "仁德区", "关庙区"],
        "高雄市": ["盐埕区", "鼓山区", "左营区", "楠梓区", "三民区", "新兴区", "前金区", "苓雅区", "前镇区", "旗津区", "小港区", "凤山区"],
        "基隆市": ["仁爱区", "信义区", "中正区", "中山区", "安乐区", "暖暖区", "七堵区"],
        "新竹市": ["东区", "北区", "香山区"],
        "嘉义市": ["东区", "西区"],
    },
}


class AdminDivisions:
    """全国省/市/区县三级行政区划查询结构."""

    def __init__(self) -> None:
        prov_raw = _load("provinces")
        city_raw = _load("cities")
        area_raw = _load("areas")

        self.province_names: List[str] = [p["name"] for p in prov_raw]
        # province -> [city names]；直辖市用省级名作为城市名
        self.province_to_cities: Dict[str, List[str]] = {}
        # city -> [district names]
        self.city_to_districts: Dict[str, List[str]] = {}
        self.city_to_province: Dict[str, str] = {}

        prov_by_code = {p["code"]: p["name"] for p in prov_raw}
        city_by_code: Dict[str, Tuple[str, str]] = {}
        self._area_raw = area_raw
        self._city_by_code = city_by_code
        for c in city_raw:
            pname = prov_by_code[c["provinceCode"]]
            if c["provinceCode"] in _MUNICIPALITY_CODES:
                cname = pname  # 北京市/上海市/天津市/重庆市
            else:
                cname = c["name"]
            city_by_code[c["code"]] = (cname, pname)
            self.province_to_cities.setdefault(pname, [])
            if cname not in self.province_to_cities[pname]:
                self.province_to_cities[pname].append(cname)
            self.city_to_province[cname] = pname

        for a in area_raw:
            cname, pname = city_by_code[a["cityCode"]]
            self.city_to_districts.setdefault(cname, [])
            if a["name"] not in self.city_to_districts[cname]:
                self.city_to_districts[cname].append(a["name"])

        # 补全特别行政区与台湾省
        for pname, cities in _EXTRA_PROVINCES.items():
            self.province_names.append(pname)
            self.province_to_cities[pname] = list(cities.keys())
            for cname, districts in cities.items():
                self.city_to_districts[cname] = list(districts)
                self.city_to_province[cname] = pname

        self.known_provinces: Set[str] = set(self.province_names)
        self.known_cities: Set[str] = set(self.city_to_province.keys())
        self.known_districts: Set[str] = set()
        for ds in self.city_to_districts.values():
            self.known_districts.update(ds)

        # 区县→省/市映射：按行政代码精确归属统计，同名区县跨多省/市时视为歧义不纳入
        district_prov_count: Dict[str, Set[str]] = {}
        district_city_count: Dict[str, Set[str]] = {}
        for a in area_raw:
            cname, pname = city_by_code[a["cityCode"]]
            district_prov_count.setdefault(a["name"], set()).add(pname)
            district_city_count.setdefault(a["name"], set()).add((pname, cname))
        for pname, cities in _EXTRA_PROVINCES.items():
            for cname, districts in cities.items():
                for dname in districts:
                    district_prov_count.setdefault(dname, set()).add(pname)
                    district_city_count.setdefault(dname, set()).add((pname, cname))
        self.district_to_province: Dict[str, str] = {
            d: next(iter(ps)) for d, ps in district_prov_count.items() if len(ps) == 1
        }
        self.district_to_city: Dict[str, str] = {
            d: next(iter(cs))[1] for d, cs in district_city_count.items() if len(cs) == 1
        }
        # 县级市（数据集以“市”结尾却挂在区县层级，如文昌市/白杨市/恩施市）
        self.county_level_cities: Set[str] = {d for d in self.known_districts if d.endswith("市")}

        # 省级前缀（含简称），按长度降序便于最长匹配
        self.province_prefixes: List[str] = sorted(
            set(self.province_names) | {self._short(p) for p in self.province_names},
            key=len, reverse=True,
        )
        self.province_canonical: Dict[str, str] = {}
        for p in self.province_names:
            self.province_canonical[p] = p
            self.province_canonical[self._short(p)] = p

    @staticmethod
    def _short(pname: str) -> str:
        for suffix in ("维吾尔自治区", "壮族自治区", "回族自治区", "特别行政区", "自治区", "省", "市"):
            if pname.endswith(suffix):
                return pname[: -len(suffix)]
        return pname

    def all_city_district_pairs(self) -> List[Tuple[str, str, str]]:
        """返回 (省, 市, 区县) 全量组合，按行政代码精确归属（避免同名市级单位跨省合并）."""
        triples: List[Tuple[str, str, str]] = []
        seen: Set[Tuple[str, str, str]] = set()
        for a in self._area_raw:
            cname, pname = self._city_by_code[a["cityCode"]]
            t = (pname, cname, a["name"])
            if t not in seen:
                seen.add(t)
                triples.append(t)
        for pname, cities in _EXTRA_PROVINCES.items():
            for cname, districts in cities.items():
                for dname in districts:
                    triples.append((pname, cname, dname))
        return triples


ADMIN = AdminDivisions()