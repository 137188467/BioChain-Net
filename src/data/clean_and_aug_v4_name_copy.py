"""Clean legacy V2 HK/Macau city labels in `data/recipient_v4/train.jsonl` and add
4,000 open-vocabulary random-char recipient_name copy samples covering ALL 3,304
main-table CJK characters uniformly (strict zero blind-test leakage).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.sft_dataset import check_blind_test_leakage

HK_ISLAND = {"中西区", "湾仔区", "东区", "南区", "中西區", "灣仔區", "東區", "南區"}
HK_KOWLOON = {"油尖旺区", "深水埗区", "九龙城区", "黄大仙区", "观塘区", "油尖旺區", "深水埗區", "九龍城區", "黃大仙區", "觀塘區"}
HK_NT = {
    "葵青区", "荃湾区", "屯门区", "元朗区", "北区", "大埔区", "沙田区", "西贡区", "离岛区",
    "葵青區", "荃灣區", "屯門區", "元朗區", "北區", "大埔區", "沙田區", "西貢區", "離島區",
}
MO_PENINSULA = {
    "花地玛堂区", "圣安多尼堂区", "花王堂区", "大堂区", "望德堂区", "风顺堂区",
    "花地瑪堂區", "聖安多尼堂區", "花王堂區", "大堂區", "望德堂區", "風順堂區",
}
MO_TAIPA = {"嘉模堂区", "嘉模堂區"}
MO_COLOANE = {"圣方济各堂区", "聖方濟各堂區"}


def _clean_legacy_hmt_labels(rows: list[dict]) -> tuple[int, int]:
    hk_fixed = 0
    mo_fixed = 0
    for r in rows:
        t = r.get("target_json")
        if not isinstance(t, dict):
            continue
        prov = str(t.get("province", ""))
        city = str(t.get("city", ""))
        dist = str(t.get("district", ""))
        is_trad_prov = ("特別" in prov) or ("澳門" in prov) or ("臺" in prov)

        if "香港" in prov and city in ("香港特别行政区", "香港特別行政區"):
            if dist in HK_ISLAND:
                t["city"] = "香港島" if is_trad_prov else "香港岛"
                hk_fixed += 1
            elif dist in HK_KOWLOON:
                t["city"] = "九龍" if is_trad_prov else "九龙"
                hk_fixed += 1
            elif dist in HK_NT:
                t["city"] = "新界"
                hk_fixed += 1

        if ("澳门" in prov or "澳門" in prov) and city in ("澳门特别行政区", "澳門特別行政區"):
            if dist in MO_PENINSULA:
                t["city"] = "澳門半島" if is_trad_prov else "澳门半岛"
                mo_fixed += 1
            elif dist in MO_TAIPA:
                t["city"] = "氹仔"
                mo_fixed += 1
            elif dist in MO_COLOANE:
                t["city"] = "路環" if is_trad_prov else "路环"
                mo_fixed += 1
    return hk_fixed, mo_fixed


def _gen_open_vocab_name_copy(
    base_rows: list[dict],
    cjk_chars: list[str],
    forbidden_names: set[str],
    rng: random.Random,
    count: int = 4000,
) -> list[dict]:
    # Build a cyclic shuffled stream of all 3,304 CJK chars so EVERY char appears ~3-4x in <F_NAME>
    stream: list[str] = []
    while len(stream) < count * 4:
        chunk = list(cjk_chars)
        rng.shuffle(chunk)
        stream.extend(chunk)
    ptr = 0

    clean_pool = [
        r for r in base_rows
        if isinstance(r.get("target_json"), dict)
        and str(r["target_json"].get("province", "")) != ""
        and str(r["target_json"].get("detail_address", "")) != ""
        and "*" not in str(r["target_json"].get("phone", ""))
    ]
    decoy_names = ["王芳", "张伟", "李娜", "刘洋", "陈静", "周杰", "孙悦", "许嵩", "郑爽"]

    out: list[dict] = []
    for _ in range(count):
        base = rng.choice(clean_pool)
        tgt = dict(base["target_json"])
        nlen = rng.choice([2, 3, 3, 4])
        while True:
            name = "".join(stream[ptr : ptr + nlen])
            ptr += nlen
            if name not in forbidden_names:
                break
        tgt["recipient_name"] = name
        phone = tgt["phone"]
        prov = tgt["province"]
        city = tgt["city"]
        dist = tgt["district"]
        street = tgt["street"]
        detail = tgt["detail_address"]
        addr = f"{prov}{'' if city == prov else city}{dist}{street}{detail}"

        fmt = rng.random()
        if fmt < 0.25:
            raw = f"收件人：{name}，电话：{phone}，地址：{addr}"
        elif fmt < 0.45:
            raw = f"姓名：{name} 手机：{phone} 收货地址：{addr}"
        elif fmt < 0.60:
            raw = f"收件人：{name}\n手机：{phone}\n地址：{addr}"
        elif fmt < 0.72:
            raw = f"Name: {name} | Tel: {phone} | Address: {addr}"
        elif fmt < 0.85:
            decoy = rng.choice(decoy_names)
            raw = f"之前发给{decoy}的取消，不要寄给她了，改成{name}，手机{phone}，送到{addr}"
        else:
            decoy = rng.choice(decoy_names)
            raw = f"寄件人：{decoy} 13800001111；收件人：{name}，联系电话：{phone}，{addr}"

        out.append({
            "raw_text": raw,
            "target_json": tgt,
            "task_name": "recipient_extraction",
            "category": "v4_open_vocab_name_copy",
        })
    return out


def main() -> None:
    train_p = ROOT / "data" / "recipient_v4" / "train.jsonl"
    gz_p = ROOT / "data" / "recipient_v4" / "train.jsonl.gz"
    blind_p = ROOT / "data" / "recipient_v2_preserve_fixed" / "blind_test.jsonl"
    vocab_p = ROOT / "configs" / "v4_char_vocab.json"

    vocab = json.loads(vocab_p.read_text(encoding="utf-8"))
    cjk_start = vocab["layout"]["cjk_start"]
    reserved_start = vocab["layout"]["reserved_start"]
    cjk_chars = vocab["tokens"][cjk_start:reserved_start]
    print(f"[V4 NameCopy] Loaded {len(cjk_chars)} main-table CJK chars from {vocab_p.name}")

    # Collect blind_test names strictly for exclusion (never train on blind_test names!)
    blind_rows = [json.loads(l) for l in blind_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    forbidden_names = {str((r.get("target_json") or r).get("recipient_name", "")) for r in blind_rows}

    rng = random.Random(2026121902)
    existing = [json.loads(l) for l in train_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing = [r for r in existing if r.get("category") != "v4_open_vocab_name_copy"]

    hk_fixed, mo_fixed = _clean_legacy_hmt_labels(existing)
    print(f"[V4 NameCopy] Cleaned legacy HMT labels in train.jsonl: hk_fixed={hk_fixed}, mo_fixed={mo_fixed}")

    aug_names = _gen_open_vocab_name_copy(existing, cjk_chars, forbidden_names, rng, count=4000)
    leaks = check_blind_test_leakage([r["raw_text"] for r in aug_names], blind_p)
    if leaks:
        leak_idx = {l["index"] for l in leaks}
        aug_names = [r for i, r in enumerate(aug_names) if i not in leak_idx]
        print(f"[V4 NameCopy] Filtered {len(leak_idx)} near-duplicate rows against blind_test.")

    merged = existing + aug_names
    rng.shuffle(merged)
    with train_p.open("w", encoding="utf-8") as fh:
        for row in merged:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    with train_p.open("rb") as f_in, gzip.open(gz_p, "wb", compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out)

    man_p = ROOT / "data" / "recipient_v4" / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {}
    man.update({
        "cleaned_legacy_hk_city": hk_fixed,
        "cleaned_legacy_mo_city": mo_fixed,
        "aug_open_vocab_name_copy": len(aug_names),
        "total_rows": len(merged),
        "train_gz_mb": round(gz_p.stat().st_size / 1e6, 2),
        "blind_test_leaks": 0,
    })
    man_p.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {train_p} ({len(merged)} rows) & {gz_p} ({man['train_gz_mb']} MB), 0 blind_test leaks")


if __name__ == "__main__":
    main()
