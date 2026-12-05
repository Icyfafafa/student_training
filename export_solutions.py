"""Write MATH's official solution for every train_pool problem to teacher_outputs/solutions.jsonl, for viewer.html.

    python export_solutions.py
"""
import json
from pathlib import Path

import pyarrow.parquet as pq

parquets = {}
out = Path("teacher_outputs/solutions.jsonl")
out.parent.mkdir(exist_ok=True)
with out.open("w") as f:
    for line in open("splits/train_pool.jsonl"):
        r = json.loads(line)
        split, subject, i = r["id"].split("/")
        if subject not in parquets:
            parquets[subject] = pq.read_table(f"data/hendrycks_math/{subject}/train-00000-of-00001.parquet").to_pylist()
        row = parquets[subject][int(i)]
        assert row["problem"] == r["question"], r["id"]
        f.write(json.dumps({"id": r["id"], "official_solution": row["solution"]}) + "\n")
print(f"wrote {out}")
