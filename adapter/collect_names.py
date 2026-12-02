"""Collect the context names ("dictionary" field) of the dev and test splits.

Only the dictionary column is read; transcripts and audio are never loaded.
Writes adapter/data/names_{dev,test}.json: sorted unique names per split.

Usage: python adapter/collect_names.py
"""

import json
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).parent / "data"


def collect(split):
    ds = load_dataset("argmaxinc/contextual-earnings22", split=split).select_columns(["dictionary"])
    names = {n.strip() for row in ds["dictionary"] for n in row if n.strip()}
    return sorted(names)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    by_split = {s: collect(s) for s in ("dev", "test")}
    for split, names in by_split.items():
        (OUT / f"names_{split}.json").write_text(json.dumps(names, ensure_ascii=False, indent=1))
        print(f"{split}: {len(names)} unique names -> {OUT / f'names_{split}.json'}")
    overlap = set(by_split["dev"]) & set(by_split["test"])
    print(f"in both splits: {len(overlap)}")
