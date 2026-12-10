/**
 * National Chinese administrative divisions registry ported from src/features/admin_divisions.py.
 * Loads data/admin/{provinces,cities,areas}.json plus Hong Kong, Macao, and Taiwan.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DATA_DIR = path.resolve(__dirname, "..", "data", "admin");

const MUNICIPALITY_CODES = new Set(["11", "12", "31", "50"]);

interface RawProvince {
  code: string;
  name: string;
}

interface RawCity {
  code: string;
  name: string;
  provinceCode: string;
}

interface RawArea {
  code: string;
  name: string;
  cityCode: string;
  provinceCode: string;
}

const EXTRA_PROVINCES: Record<string, Record<string, string[]>> = {
  香港特别行政区: {
    香港特别行政区: [
      "中西区", "湾仔区", "东区", "南区", "油尖旺区", "深水埗区", "九龙城区",
      "黄大仙区", "观塘区", "葵青区", "荃湾区", "屯门区", "元朗区", "北区",
      "大埔区", "沙田区", "西贡区", "离岛区",
    ],
  },
  澳门特别行政区: {
    澳门特别行政区: [
      "花地玛堂区", "圣安多尼堂区", "大堂区", "望德堂区", "风顺堂区",
      "嘉模堂区", "圣方济各堂区", "路氹城",
    ],
  },
  台湾省: {
    台北市: ["中正区", "大同区", "中山区", "松山区", "大安区", "万华区", "信义区", "士林区", "北投区", "内湖区", "南港区", "文山区"],
    新北市: ["板桥区", "三重区", "中和区", "永和区", "新庄区", "新店区", "树林区", "莺歌区", "三峡区", "淡水区", "汐止区", "瑞芳区"],
    桃园市: ["桃园区", "中坜区", "大溪区", "杨梅区", "芦竹区", "大园区", "龟山区", "八德区", "龙潭区", "平镇区"],
    台中市: ["中区", "东区", "南区", "西区", "北区", "北屯区", "西屯区", "南屯区", "太平区", "大里区", "雾峰区", "乌日区"],
    台南市: ["中西区", "东区", "南区", "北区", "安平区", "安南区", "永康区", "归仁区", "新化区", "左镇区", "仁德区", "关庙区"],
    高雄市: ["盐埕区", "鼓山区", "左营区", "楠梓区", "三民区", "新兴区", "前金区", "苓雅区", "前镇区", "旗津区", "小港区", "凤山区"],
    基隆市: ["仁爱区", "信义区", "中正区", "中山区", "安乐区", "暖暖区", "七堵区"],
    新竹市: ["东区", "北区", "香山区"],
    嘉义市: ["东区", "西区"],
  },
};

function loadJson<T>(name: string): T {
  const filePath = path.join(DATA_DIR, `${name}.json`);
  return JSON.parse(fs.readFileSync(filePath, "utf-8")) as T;
}

export class AdminDivisions {
  readonly provinceNames: string[];
  readonly provinceToCities: Map<string, string[]> = new Map();
  readonly cityToDistricts: Map<string, string[]> = new Map();
  readonly cityToProvince: Map<string, string> = new Map();
  readonly districtToProvince: Map<string, string> = new Map();
  readonly districtToCity: Map<string, string> = new Map();
  readonly knownProvinces: Set<string>;
  readonly knownCities: Set<string>;
  readonly knownDistricts: Set<string> = new Set();
  readonly municipalities: Set<string> = new Set([
    "北京市", "天津市", "上海市", "重庆市", "香港特别行政区", "澳门特别行政区",
  ]);
  readonly provinceSorted: string[];
  readonly citySorted: string[];
  readonly districtSorted: string[];
  readonly provinceCanonical: Map<string, string> = new Map();

  constructor() {
    const provRaw = loadJson<RawProvince[]>("provinces");
    const cityRaw = loadJson<RawCity[]>("cities");
    const areaRaw = loadJson<RawArea[]>("areas");

    this.provinceNames = provRaw.map((p) => p.name);
    const provByCode = new Map<string, string>(provRaw.map((p) => [p.code, p.name]));
    const cityByCode = new Map<string, [string, string]>();

    for (const c of cityRaw) {
      const pname = provByCode.get(c.provinceCode);
      if (!pname) continue;
      const cname = MUNICIPALITY_CODES.has(c.provinceCode) ? pname : c.name;
      cityByCode.set(c.code, [cname, pname]);
      const list = this.provinceToCities.get(pname) ?? [];
      if (!list.includes(cname)) list.push(cname);
      this.provinceToCities.set(pname, list);
      this.cityToProvince.set(cname, pname);
    }

    const districtProvCount = new Map<string, Set<string>>();
    const districtCityCount = new Map<string, Set<string>>();

    for (const a of areaRaw) {
      const pair = cityByCode.get(a.cityCode);
      if (!pair) continue;
      const [cname, pname] = pair;
      const dlist = this.cityToDistricts.get(cname) ?? [];
      if (!dlist.includes(a.name)) dlist.push(a.name);
      this.cityToDistricts.set(cname, dlist);

      const pset = districtProvCount.get(a.name) ?? new Set<string>();
      pset.add(pname);
      districtProvCount.set(a.name, pset);

      const cset = districtCityCount.get(a.name) ?? new Set<string>();
      cset.add(`${pname}|${cname}`);
      districtCityCount.set(a.name, cset);
    }

    for (const [pname, cities] of Object.entries(EXTRA_PROVINCES)) {
      this.provinceNames.push(pname);
      this.provinceToCities.set(pname, Object.keys(cities));
      for (const [cname, districts] of Object.entries(cities)) {
        this.cityToDistricts.set(cname, [...districts]);
        this.cityToProvince.set(cname, pname);
        for (const dname of districts) {
          const pset = districtProvCount.get(dname) ?? new Set<string>();
          pset.add(pname);
          districtProvCount.set(dname, pset);

          const cset = districtCityCount.get(dname) ?? new Set<string>();
          cset.add(`${pname}|${cname}`);
          districtCityCount.set(dname, cset);
        }
      }
    }

    this.knownProvinces = new Set(this.provinceNames);
    this.knownCities = new Set(this.cityToProvince.keys());
    for (const ds of this.cityToDistricts.values()) {
      for (const d of ds) this.knownDistricts.add(d);
    }

    for (const [d, ps] of districtProvCount.entries()) {
      if (ps.size === 1) this.districtToProvince.set(d, [...ps][0]);
    }
    for (const [d, cs] of districtCityCount.entries()) {
      if (cs.size === 1) {
        const pair = [...cs][0];
        this.districtToCity.set(d, pair.split("|")[1]);
      }
    }

    for (const p of this.provinceNames) {
      this.provinceCanonical.set(p, p);
      this.provinceCanonical.set(AdminDivisions.shortName(p), p);
    }

    this.provinceSorted = [...this.knownProvinces].sort((a, b) => b.length - a.length);
    this.citySorted = [...this.knownCities]
      .filter((c) => c !== "省直辖县级行政区划" && c !== "自治区直辖县级行政区划")
      .sort((a, b) => b.length - a.length);
    this.districtSorted = [...this.knownDistricts].sort((a, b) => b.length - a.length);
  }

  static shortName(pname: string): string {
    for (const suffix of [
      "维吾尔自治区", "壮族自治区", "回族自治区", "特别行政区", "自治区", "省", "市",
    ]) {
      if (pname.endsWith(suffix)) {
        return pname.slice(0, -suffix.length);
      }
    }
    return pname;
  }
}

export const ADMIN = new AdminDivisions();
