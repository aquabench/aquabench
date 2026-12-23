"""Re-partition the AQUABENCH `deepfish` config into the habitat-level split.

Rows (image + mask bytes) are reused unchanged; only their split assignment
changes. Each row is checked against the sha256 in the mapping file before it
is written.

Usage:
    python rebuild_aquabench_deepfish.py <AQUABENCH_root> <out_root> [mapping.csv]

    <AQUABENCH_root>  local copy of the HF dataset (contains deepfish/ and _metadata/)
    <out_root>        where the new deepfish/{train,validation,test}/00000.parquet
                      and _metadata/deepfish.json are written (can be the same root)
"""
import sys, os, json, hashlib
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SPLITS = ["train", "validation", "test"]
src, out = sys.argv[1], sys.argv[2]
mapping_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "aquabench_deepfish_mapping.csv")
m = pd.read_csv(mapping_path)

# load all current rows
tables, rows = {}, {}
for s in SPLITS:
    t = pq.read_table(os.path.join(src, "deepfish", s, "00000.parquet"))
    tables[s] = t
    for i, r in enumerate(t.to_pylist()):
        rows[(s, i)] = r
assert len(rows) == len(m) == 620, f"expected 620 rows, got {len(rows)} / mapping {len(m)}"

# verify every row is the image/mask the mapping says it is
for r in m.itertuples():
    row = rows[(r.aqb_split, r.aqb_row)]
    if hashlib.sha256(row["image"]["bytes"]).hexdigest() != r.image_sha256 or \
       hashlib.sha256(row["mask"]["bytes"]).hexdigest() != r.mask_sha256:
        sys.exit(f"hash mismatch at {r.aqb_split}[{r.aqb_row}] ({r.deepfish_id}); source files changed?")

schema = tables["train"].schema  # keeps the HF `features` metadata (Image types)
counts = {}
for s in SPLITS:
    sel = m[m.new_split == s].sort_values("deepfish_id")      # deterministic row order
    new_rows = [rows[(a, b)] for a, b in zip(sel.aqb_split, sel.aqb_row)]
    d = os.path.join(out, "deepfish", s); os.makedirs(d, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(new_rows, schema=schema), os.path.join(d, "00000.parquet"))
    counts[s] = len(new_rows)
    print(f"{s}: {len(new_rows)} rows, {int(sel.has_fish.sum())} with fish, habitats {sorted(sel.habitat.unique())}")

meta_src = os.path.join(src, "_metadata", "deepfish.json")
meta = json.load(open(meta_src))
meta["splits"] = counts
meta["split_policy"] = "habitat-level (no habitat shared between splits); see deepfish_habitat_split/split_info.json"
os.makedirs(os.path.join(out, "_metadata"), exist_ok=True)
json.dump(meta, open(os.path.join(out, "_metadata", "deepfish.json"), "w"), indent=2)
print("metadata:", meta["splits"])
