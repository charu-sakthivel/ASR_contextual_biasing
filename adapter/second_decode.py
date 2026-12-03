"""Second decode from the base model only: NeMo boosting with a different fusion weight.

Control for the combination result: is the adapter needed, or does any second decode
that makes different mistakes give a similar gain when spliced with base + boost + fuzzy?
Same pipeline as evaluate_adapter.py (beam 4, context_score 1.0, depth_scaling 2.0,
fuzzy correction); only alpha changes. No adapter.

Writes adapter/data/runs/second_<split>.json with keys "alpha<a>+boost+fuzzy" (and
"base+boost+fuzzy" copied from the evaluate_adapter.py result, for combine_outputs.py).
Runs in ./venv on CPU.
Usage: python adapter/second_decode.py --split dev --alpha 1.0 --alpha 3.0 --alpha 4.0 \
           --eval adapter/data/runs/eval_dev_linA_ep9.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "adapter"))

from datasets import load_dataset  # noqa: E402

from context_biasing.text_utils import fuzzy_fix  # noqa: E402
from evaluate_adapter import decode_all, load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--alpha", type=float, action="append", required=True)
    ap.add_argument("--eval", type=Path, required=True, help="evaluate_adapter.py result for this split")
    args = ap.parse_args()
    assert args.split != "test" or len(args.alpha) == 1, "on test, run exactly one (pre-selected) alpha"
    t0 = time.time()

    ev = json.load(open(args.eval))
    assert ev["split"] == args.split
    saved = json.load(open(REPO / f"preds_{args.split}.json"))
    dicts = saved["dicts"]
    ds = load_dataset("argmaxinc/contextual-earnings22", split=args.split)
    audios = [ds[i]["audio"].get_all_samples().data.squeeze() for i in range(len(ds))]
    model = load_model({}, 32)

    out = {"split": args.split, "alphas": args.alpha, "base+boost+fuzzy": ev["base+boost+fuzzy"]}
    for a in args.alpha:
        print(f"decoding alpha {a}", flush=True)
        g, b = decode_all(model, audios, dicts, None, alpha=a)
        assert g == ev["base"], "greedy output differs from the saved base run"
        out[f"alpha{a:g}+boost"] = b
        out[f"alpha{a:g}+boost+fuzzy"] = [fuzzy_fix(p, d) for p, d in zip(b, dicts)]
    out["minutes"] = (time.time() - t0) / 60
    tag = "_".join(f"{a:g}" for a in args.alpha)
    dest = REPO / "adapter" / "data" / "runs" / f"second_{args.split}_alpha{tag}.json"
    json.dump(out, open(dest, "w"), indent=1)
    print(f"saved {dest} | {out['minutes']:.1f} min")


if __name__ == "__main__":
    main()
