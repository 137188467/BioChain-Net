import json
from src.pipeline.infer import load_model_from_config
from src.pipeline.evaluate import infer_batch, canonicalize_target_dict, CANONICAL_FIELDS

model, dm = load_model_from_config("configs/model_v2_base.yaml", "checkpoints/sft_v2_base_omniformat.pt", optimize_for_inference=True)
device = dm.info.device

rows = []
with open("data/eval_edge_cases/commercial_open_benchmark.jsonl", encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            row = json.loads(line)
            rows.append(row)

preds = infer_batch(
    model,
    [(str(r.get("raw_text") or ""), str(r.get("task_name") or "recipient_extraction")) for r in rows],
    device=device,
    batch_size=64,
    max_new_bytes=256,
)

out = open("data/comm_bench_error_analysis.txt", "w", encoding="utf-8")

out.write("=== 1. JSON 不合法样本 ===\n")
for row, pred_out in zip(rows, preds):
    if not pred_out["json_valid"]:
        out.write(f"\n--- {row['id']} [{row['category']}]\n")
        out.write(f"INPUT: {row['raw_text']!r}\n")
        out.write(f"RAW_OUT: {pred_out['raw_json']!r}\n")

out.write("\n=== 2. missing_province_with_street 桶逐字段差异 ===\n")
for row, pred_out in zip(rows, preds):
    if row["category"] != "missing_province_with_street":
        continue
    gold = canonicalize_target_dict(row.get("target_json") or row)
    pred = pred_out["fields"]
    diffs = {f: (gold.get(f), pred.get(f)) for f in CANONICAL_FIELDS if gold.get(f) != pred.get(f)}
    if diffs:
        out.write(f"\n--- {row['id']} json_valid={pred_out['json_valid']}\n")
        out.write(f"INPUT: {row['raw_text']!r}\n")
        for f, (g, p) in diffs.items():
            out.write(f"  {f}: GOLD={g!r}  PRED={p!r}\n")

out.close()
print("done")
