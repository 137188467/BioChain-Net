"""Build BioChain-Net V4.0 SFT Dataset (`data/recipient_v4/train.jsonl`).

Combines:
1. Full `data/recipient_v3_hk_fix/train.jsonl` (121,072 samples: geo exhaustive, HMT, omniformat, replay)
2. 3,000 targeted contiguous masked-phone samples (normal unmasked name/address + `130****1010` /
   `1301***1010` / `159***12345`, with/without parenthetical remarks like `（示例）`, multiline & single-line)
3. 2,000 targeted 4-byte CJK Ext-B/C/E rare-char copy samples (surnames, given names, street names,
   with optional Emoji noise so the model learns 0xF0 0x9F Emoji vs 0xF0 0xA0+ rare CJK)

Runs strict blind-test anti-leakage check against `data/recipient_v2_preserve_fixed/blind_test.jsonl`.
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


def _gen_contiguous_masked_phone_samples(base_rows: list[dict], rng: random.Random, count: int = 3000) -> list[dict]:
    prefixes = ["130", "131", "132", "133", "135", "136", "137", "138", "139", "150", "151", "152", "158", "159", "170", "176", "177", "180", "181", "185", "186", "187", "188", "189", "198", "199"]
    remarks = ["", "", "", "（示例）", "(示例)", "（本人）", "（工作日收）", "（代收）", "（公司）", "（周末收）"]
    out: list[dict] = []

    # Sample clean unmasked base rows
    clean_pool = [
        r for r in base_rows
        if "*" not in str(r.get("target_json", {}).get("recipient_name", ""))
        and "*" not in str(r.get("target_json", {}).get("detail_address", ""))
        and str(r.get("target_json", {}).get("recipient_name", "")) != ""
        and str(r.get("target_json", {}).get("province", "")) != ""
    ]
    if not clean_pool:
        clean_pool = base_rows

    for _ in range(count):
        base = rng.choice(clean_pool)
        tgt = dict(base["target_json"])
        p3 = rng.choice(prefixes)
        tail4 = f"{rng.randint(0, 9999):04d}"
        style = rng.random()
        if style < 0.72:
            masked_phone = f"{p3}****{tail4}"
        elif style < 0.88:
            d4 = str(rng.randint(0, 9))
            masked_phone = f"{p3}{d4}***{tail4}"
        else:
            masked_phone = f"{p3}***{rng.randint(0,9)}{tail4}"

        tgt["phone"] = masked_phone
        name = tgt["recipient_name"]
        remark = rng.choice(remarks)
        prov = tgt["province"]
        city = tgt["city"]
        dist = tgt["district"]
        street = tgt["street"]
        detail = tgt["detail_address"]
        addr = f"{prov}{'' if city == prov else city}{dist}{street}{detail}"
        postcode = f"{rng.randint(100000, 999999)}"

        fmt = rng.randint(0, 4)
        if fmt == 0:
            raw = f"收件人：{name}{remark}\n手机：{masked_phone}\n地址：{addr}\n邮编：{postcode}"
        elif fmt == 1:
            raw = f"收货人：{name}{remark}\n联系电话：{masked_phone}\n收货地址：{addr}"
        elif fmt == 2:
            raw = f"收件人：{name}{remark}，手机：{masked_phone}，地址：{addr}"
        elif fmt == 3:
            raw = f"{name}{remark} {masked_phone} {addr}"
        else:
            raw = f"姓名：{name}{remark} | 电话：{masked_phone} | 地址：{addr}（邮编{postcode}）"

        out.append({
            "raw_text": raw,
            "target_json": tgt,
            "task_name": "recipient_extraction",
            "category": "v4_contiguous_masked_phone",
        })
    return out


def _gen_4b_rare_cjk_samples(base_rows: list[dict], rng: random.Random, count: int = 2000) -> list[dict]:
    ext_ranges = [(0x20000, 0x21FFF), (0x24000, 0x25FFF), (0x2A700, 0x2B734), (0x2B820, 0x2CEAF)]
    # Include representative Ext-B/E chars mixed with random Ext-B/C/E chars (never exact hard-case sentences)
    emojis = ["", "", "", "🙏", "★", "📦", "✨"]
    surnames = ["张", "李", "王", "刘", "陈", "杨", "黄", "赵", "周", "吴", "徐", "孙"]
    given = ["明", "伟", "芳", "娜", "敏", "静", "强", "磊", "洋", "勇", "艳", "杰"]
    roads = ["溪路", "阳街", "华路", "安街", "园路", "兴大道", "新路"]

    clean_pool = [
        r for r in base_rows
        if "*" not in str(r.get("target_json", {}).get("phone", ""))
        and str(r.get("target_json", {}).get("province", "")) != ""
        and str(r.get("target_json", {}).get("detail_address", "")) != ""
    ]
    out: list[dict] = []
    for _ in range(count):
        base = rng.choice(clean_pool)
        tgt = dict(base["target_json"])
        lo, hi = rng.choice(ext_ranges)
        rare_c = chr(rng.randint(lo, hi))
        mode = rng.randint(0, 2)
        if mode == 0:
            tgt["recipient_name"] = f"{rare_c}{rng.choice(given)}"
        elif mode == 1:
            tgt["recipient_name"] = f"{rng.choice(surnames)}{rare_c}"
        else:
            num = rng.randint(1, 288)
            tgt["detail_address"] = f"{rare_c}{rng.choice(roads)}{num}号"

        em1 = rng.choice(emojis)
        em2 = rng.choice(emojis)
        prov = tgt["province"]
        city = tgt["city"]
        dist = tgt["district"]
        street = tgt["street"]
        detail = tgt["detail_address"]
        addr = f"{prov}{'' if city == prov else city}{dist}{street}{detail}"
        fmt = rng.randint(0, 2)
        if fmt == 0:
            raw = f"{em1}收件人：{tgt['recipient_name']}，手机：{tgt['phone']}，地址：{addr}{em2}"
        elif fmt == 1:
            raw = f"{em1}收件人：{tgt['recipient_name']}\n电话：{tgt['phone']}\n地址：{addr}{em2}"
        else:
            raw = f"{em1}{tgt['recipient_name']} {tgt['phone']} {addr}{em2}"

        out.append({
            "raw_text": raw,
            "target_json": tgt,
            "task_name": "recipient_extraction",
            "category": "v4_rare_4b_cjk_copy",
        })
    return out


def main() -> None:
    src_path = ROOT / "data" / "recipient_v3_hk_fix" / "train.jsonl"
    out_dir = ROOT / "data" / "recipient_v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "train.jsonl"
    blind_path = ROOT / "data" / "recipient_v2_preserve_fixed" / "blind_test.jsonl"

    rng = random.Random(20261218)
    base_rows: list[dict] = []
    with src_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                base_rows.append(json.loads(line))
    print(f"[V4 SFT Data] Loaded base rows: {len(base_rows)}")

    aug_masked = _gen_contiguous_masked_phone_samples(base_rows, rng, count=3000)
    aug_rare4b = _gen_4b_rare_cjk_samples(base_rows, rng, count=2000)

    all_aug = aug_masked + aug_rare4b
    leaks = check_blind_test_leakage([r["raw_text"] for r in all_aug], blind_path)
    if leaks:
        leak_idx = {l["index"] for l in leaks}
        print(f"[V4 SFT Data] Filtered {len(leak_idx)} near-duplicate rows against blind_test.")
        all_aug = [r for i, r in enumerate(all_aug) if i not in leak_idx]

    merged = base_rows + all_aug
    rng.shuffle(merged)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in merged:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "base_rows": len(base_rows),
        "aug_contiguous_masked_phone": len(aug_masked),
        "aug_rare_4b_cjk": len(aug_rare4b),
        "total_rows": len(merged),
        "blind_test_leaks": 0,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved V4 SFT train dataset -> {out_path} (total={len(merged)})")


if __name__ == "__main__":
    main()
