"""Move the DeepFish config on the Hugging Face hub to the habitat-level split.

    python scripts/deepfish_habitat_split/upload.py WORK_DIR           # dry run: build and check only
    python scripts/deepfish_habitat_split/upload.py WORK_DIR --push    # tag v1.0, then upload

Needs internet (login node), `pip install 'aquabench[download]'` and, for --push, a token with write
access (HF_TOKEN or `hf auth login`). Everything is uploaded in one commit on top of BASE. If the hub
has moved on since BASE, the script stops.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

REPO = "TorbenGl/AQUABENCH"
BASE = "f02e8c96b56d56b1bf053247880b3430a1cf582c"  # the v1.0 data
HERE = Path(__file__).resolve().parent
COUNTS = {"train": 302, "validation": 125, "test": 193}
FILES = [f"deepfish/{s}/00000.parquet" for s in COUNTS] + ["_metadata/deepfish.json"]

README_EDITS = [
    ("|   310 |   124 |   186 |    2 | 576×1024   | MIT ", "|   302 |   125 |   193 |    2 | 576×1024   | MIT "),
    ("| **34,097** | **5,301** | **8,063** |", "| **34,089** | **5,302** | **8,070** |"),
    ("- **Evaluation:** mIoU over all foreground classes, **excluding background**.",
     "- **Evaluation (v1.1):** mIoU over all classes, **including background**. v1.0 excluded background."),
    ("   correlated frames. `liaci`",
     "   correlated frames. DeepFish is re-split at the **habitat level** since v1.1 for the\n"
     "   same reason: its official split shuffles single video frames, so test frames were\n"
     "   near-copies of train frames (see `deepfish/split_info.json`). DeepFish results on\n"
     "   v1.0 (310/124/186) are not comparable. `liaci`"),
]


def edit_readme(text):
    for old, new in README_EDITS:
        if text.count(old) != 1:
            sys.exit(f"README: expected exactly one match for {old!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


def check(out):
    """Compare the written files with the mapping, independently of the rebuild script."""
    import hashlib
    sha = lambda b: hashlib.sha256(b).hexdigest()
    mapping = pd.read_csv(HERE / "aquabench_deepfish_mapping.csv")
    seen = {}
    for split, n in COUNTS.items():
        rows = pq.read_table(out / "deepfish" / split / "00000.parquet").to_pylist()
        got = [(sha(r["image"]["bytes"]), sha(r["mask"]["bytes"])) for r in rows]
        want = mapping[mapping.new_split == split]
        assert len(got) == n and sorted(got) == sorted(zip(want.image_sha256, want.mask_sha256)), split
        seen[split] = set(want.habitat)
    assert sum(map(len, seen.values())) == len(set.union(*seen.values())), "a habitat is in two splits"
    assert json.loads((out / "_metadata/deepfish.json").read_text())["splits"] == COUNTS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work_dir", type=Path, help="scratch folder, about 1 GB")
    ap.add_argument("--push", action="store_true", help="tag v1.0 and upload; without it nothing is changed")
    args = ap.parse_args()
    src, out = args.work_dir / "v1.0", args.work_dir / "v1.1"

    snapshot_download(REPO, repo_type="dataset", revision=BASE, local_dir=src, allow_patterns=FILES + ["README.md"])
    subprocess.run([sys.executable, HERE / "rebuild_aquabench_deepfish.py", src, out], check=True)
    meta_path = out / "_metadata/deepfish.json"
    meta = json.loads(meta_path.read_text())
    meta["split_policy"] = "habitat-level (no habitat shared between splits); see deepfish/split_info.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    (out / "README.md").write_text(edit_readme((src / "README.md").read_text(encoding="utf-8")), encoding="utf-8")
    check(out)
    print(f"Checked: {COUNTS}, every row unchanged, no habitat in two splits. Files are in {out}")

    api = HfApi()
    head = api.dataset_info(REPO).sha
    if head != BASE:
        sys.exit(f"The hub is at {head}, not at {BASE}: already uploaded, or changed by someone else. Stopping.")
    uploads = {f: out / f for f in FILES + ["README.md"]} | {"deepfish/split_info.json": HERE / "split_info.json"}
    if not args.push:
        print("Dry run. --push would tag the current version as v1.0 and upload:", *uploads, sep="\n  ")
        return
    tags = {t.name: t.target_commit for t in api.list_repo_refs(REPO, repo_type="dataset").tags}
    if "v1.0" not in tags:
        api.create_tag(REPO, repo_type="dataset", tag="v1.0", revision=BASE)
    commit = api.create_commit(
        REPO, repo_type="dataset", parent_commit=BASE, commit_message="DeepFish: habitat-level split (302/125/193)",
        operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v)) for k, v in uploads.items()])
    print(f"Uploaded. New revision: {commit.oid}")


if __name__ == "__main__":
    main()
