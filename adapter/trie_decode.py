"""Decode with my trie (context_biasing/trie_fusion.py) instead of NeMo's boosting tree.

Settings are the earlier project's final trie, as in evaluate_sched_test.py (README row "my trie
(final schedule) + fuzzy"): TrieFusionModel(bonus=1.0, schedule="nemo"), fusion weight alpha 2.0,
beam 4 (malsd_batch), then fuzzy_fix (with the possessive fix). Nothing is tuned here.
The trie replaces NeMo's GPUBoostingTreeModel through the same patch as evaluate_sched_test.py;
decoding otherwise goes through evaluate_adapter.decode_all, as for the NeMo-boosted runs.

Models: base, and each --adapter (same checkpoints as eval_test_test_final.json).
Checks: greedy output of every model equals the saved evaluate_adapter.py run (--eval);
on test, the base trie output is compared clip by clip with preds_own_test3.json (reported,
not asserted; the fresh decode is the one used).

Writes adapter/data/runs/trie_<split><name>.json with keys "base+boost+fuzzy" and
"<tag>+boost+fuzzy" (my trie, despite the key name), so combine_outputs.py can read it.
Runs in ./venv on CPU.
Usage: python adapter/trie_decode.py --split test --eval adapter/data/runs/eval_test_test_final.json \
           --adapter lintest_ep9=<pt> --adapter linA_ep9=<pt>
       (smoke test: --split dev --limit 5 --eval adapter/data/runs/eval_dev_linA_ep9.json)
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "adapter"))

import nemo.collections.asr.parts.submodules.rnnt_decoding as rd  # noqa: E402
from datasets import load_dataset  # noqa: E402

from context_biasing.text_utils import fuzzy_fix  # noqa: E402
from context_biasing.trie_fusion import TrieFusionModel  # noqa: E402
from evaluate_adapter import decode_all, load_model  # noqa: E402

C0, ALPHA = 1.0, 2.0  # earlier project's final trie settings, fixed on dev; do not change


class TrieShim:
    calls, tok = 0, None

    @classmethod
    def from_config(cls, cfg, tokenizer=None):
        cls.calls += 1
        tok = tokenizer if tokenizer is not None else cls.tok
        phrases = getattr(cfg, "key_phrases_list", None) or cfg["key_phrases_list"]
        return TrieFusionModel(list(phrases), tok, tok.vocab_size, bonus=C0, schedule="nemo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--eval", type=Path, required=True, help="evaluate_adapter.py result for this split")
    ap.add_argument("--adapter", action="append", default=[], help="tag=path")
    ap.add_argument("--limit", type=int, help="first N clips only (smoke test, dev only)")
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    assert not (args.limit and args.split == "test"), "smoke tests run on dev"
    t0 = time.time()

    ev = json.load(open(args.eval))
    assert ev["split"] == args.split
    adapters = dict(a.split("=", 1) for a in args.adapter)
    for tag, path in adapters.items():
        assert ev.get("adapters", {}).get(tag, path) == path, f"{tag}: not the checkpoint used in {args.eval}"
    saved = json.load(open(REPO / f"preds_{args.split}.json"))
    n = args.limit or len(saved["refs"])
    dicts = saved["dicts"][:n]
    ds = load_dataset("argmaxinc/contextual-earnings22", split=args.split)
    audios = [ds[i]["audio"].get_all_samples().data.squeeze() for i in range(n)]
    model = load_model(adapters, 32)
    assert model.tokenizer.vocab_size == 1024
    TrieShim.tok = model.tokenizer
    rd.GPUBoostingTreeModel = TrieShim

    out = {"split": args.split, "clips": n, "decoder": "trie_fusion schedule=nemo bonus=1.0",
           "alpha": ALPHA, "beam": 4, "adapters": adapters, "checks": {}}
    for tag in [None, *adapters]:
        key = tag or "base"
        print(f"decoding {key}", flush=True)
        t1 = time.time()
        calls = TrieShim.calls
        g, b = decode_all(model, audios, dicts, tag, alpha=ALPHA)
        assert TrieShim.calls - calls == sum(1 for d in dicts if d), "trie was not used for every clip"
        assert g == ev[key][:n], f"{key}: greedy output differs from {args.eval}"
        out[key] = g
        out[f"{key}+boost"] = b
        out[f"{key}+boost+fuzzy"] = [fuzzy_fix(p, d) for p, d in zip(b, dicts)]
        out[f"{key}_minutes"] = (time.time() - t1) / 60
        out["checks"][f"{key}: boosted != greedy"] = sum(x != y for x, y in zip(b, g))
        print(f"  {key}: {out[key + '_minutes']:.1f} min, boosted differs from greedy on "
              f"{out['checks'][key + ': boosted != greedy']}/{n} clips", flush=True)
    if args.split == "test":
        old = json.load(open(REPO / "preds_own_test3.json"))["own"]
        same = sum(x == y for x, y in zip(out["base+boost"], old))
        out["checks"]["base trie == preds_own_test3.json"] = same
        print(f"base trie output identical to preds_own_test3.json on {same}/{n} clips")
    out["minutes"] = (time.time() - t0) / 60
    dest = REPO / "adapter" / "data" / "runs" / f"trie_{args.split}{args.name}.json"
    json.dump(out, open(dest, "w"), indent=1)
    print(f"saved {dest} | {out['minutes']:.1f} min")


if __name__ == "__main__":
    main()
