"""Targeted traditional x fullwidth-digit/Latin x typo augmentation (preserve-traditional targets)."""
from __future__ import annotations
import argparse
import json
import random
import re
from pathlib import Path
from src.data.build_v2_datasets import _HALF_TO_FULL, generate_sft_example, load_admin_triples
from src.data.sft_dataset import check_blind_test_leakage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--admin-dir", default="data/admin")
    ap.add_argument("--blind-test", default="data/recipient_v2_preserve/blind_test.jsonl")
    ap.add_argument("--out", default="data/recipient_v2_preserve/train_trad_fullwidth_aug.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    triples = load_admin_triples(Path(a.admin_dir))
    rows, seen = [], set()
    while len(rows) < a.n:
        cat = rng.choice(["traditional", "trad_simp_mix", "typo"])
        row = generate_sft_example(rng, triples, cat, None)
        detail = row["target_json"]["detail_address"]
        suffix = ""
        if not re.search(r"[A-D]座", detail):
            if rng.random() < 0.45:
                continue
            suffix = rng.choice(["A座", "B座", "C座", "A栋", "B栋"])
            row["target_json"]["detail_address"] = detail + suffix
        raw = (row["raw_text"] + suffix).translate(_HALF_TO_FULL)
        if raw in seen:
            continue
        seen.add(raw)
        row["raw_text"] = raw
        row["category"] = "trad_fullwidth_aug"
        rows.append(row)
    leaks = check_blind_test_leakage([r["raw_text"] for r in rows], a.blind_test)
    if leaks:
        raise SystemExit(f"leakage {len(leaks)} first={leaks[0]}")
    Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    with_a = sum(1 for r in rows if re.search(r"[Ａ-Ｄ]座", r["raw_text"]))
    print(f"wrote {len(rows)} -> {a.out}; leaks=0; fullwidth-latin-座 rows={with_a}")


if __name__ == "__main__":
    main()