"""Migrate existing splits to traditional-preserving targets without changing raw_text."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from src.data.build_v2_datasets import _SIMP_TO_TRAD_EXT
from src.data.sft_dataset import file_sha256

TRAD_CHARS = {chr(v) for k, v in _SIMP_TO_TRAD_EXT.items() if k != v}
ALL_FIELDS = ("recipient_name", "province", "city", "district", "street", "detail_address")


def is_trad(text: str) -> bool:
    return any(c in TRAD_CHARS for c in text)


def migrate_row(row: dict) -> dict:
    cat = row.get("category")
    if cat == "traditional" or (cat == "typo" and is_trad(row["raw_text"])):
        fields = ALL_FIELDS
    elif cat == "trad_simp_mix":
        fields = ("recipient_name", "district", "detail_address")
    elif cat == "missing_prov_aug" and is_trad(row["raw_text"]):
        fields = ALL_FIELDS
    else:
        fields = ()
    tgt = dict(row["target_json"])
    for f in fields:
        tgt[f] = tgt[f].translate(_SIMP_TO_TRAD_EXT)
    row["target_json"] = tgt
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/recipient_v2")
    parser.add_argument("--out", default="data/recipient_v2_preserve_fixed")
    args = parser.parse_args()
    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(exist_ok=False)
    names = ("train.jsonl", "val.jsonl", "blind_test.jsonl", "train_missing_prov_aug.jsonl")
    counts = {}
    for name in names:
        rows = [json.loads(l) for l in (src / name).open(encoding="utf-8") if l.strip()]
        rows = [migrate_row(r) for r in rows]
        with (out / name).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[name] = len(rows)
    manifest = {
        "policy": {
            "missing_province": "infer_from_geo_knowledge",
            "canonical_output": "preserve_original_orthography_correct_typos_7_field_json",
            "phone_extension_format": "<main>-<ext>",
        },
        "counts": {
            "train": counts["train.jsonl"],
            "val": counts["val.jsonl"],
            "blind_test": counts["blind_test.jsonl"],
            "train_missing_prov_aug": counts["train_missing_prov_aug.jsonl"],
        },
        "sha256": {name: file_sha256(out / name) for name in names},
        "raw_unchanged_from": str(src),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(counts)
    print(manifest["sha256"])


if __name__ == "__main__":
    main()