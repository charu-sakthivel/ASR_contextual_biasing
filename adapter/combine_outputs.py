"""Combine base + boost + fuzzy and adapter + boost + fuzzy outputs with a fixed text rule.

Uses only the two systems' outputs and each clip's name list (never the reference).
Rules (fixed before running on dev; see RESULTS.md):
  clip_names         per clip, take the base output if it contains strictly more listed names
                     than the adapter output, otherwise the adapter output.
  splice_to_adapter  start from the adapter output; align it word by word with the base output
                     (difflib); for each region where they differ, take the base words if swapping
                     that region alone (all other regions as in the adapter output) adds at least one
                     listed name to the output and removes none. Otherwise keep the adapter words.
  splice_to_base     the same with the roles swapped (start from the base output).

Scoring as in evaluate_adapter.py (name recall, WER, 2,000 bootstrap resamples, seed 0,
paired differences). Runs in ./venv. On test, exactly one rule may be given.
Usage: python adapter/combine_outputs.py --eval adapter/data/runs/eval_dev_linA_ep9.json --adapter-key adapter \
           --rule clip_names --rule splice_to_adapter --rule splice_to_base
"""

import argparse
import difflib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "adapter"))

from context_biasing.text_utils import norm, present  # noqa: E402
from evaluate_adapter import agg, ci, clip_stats  # noqa: E402

def n_names(text, d):
    return sum(present(text, n) for n in d)


def clip_names(base, adapter, d):
    return base if n_names(base, d) > n_names(adapter, d) else adapter


def splice(default, other, d):
    dt, ot = default.split(), other.split()
    sm = difflib.SequenceMatcher(None, [norm(t) for t in dt], [norm(t) for t in ot], autojunk=False)
    ops = sm.get_opcodes()
    have = {n for n in d if present(default, n)}
    out = []
    for k, (op, i1, i2, j1, j2) in enumerate(ops):
        if op == "equal":
            out += dt[i1:i2]
            continue
        # this region swapped, every other region as in the default output
        cand = " ".join(dt[:i1] + ot[j1:j2] + dt[i2:])
        cand_names = {n for n in d if present(cand, n)}
        out += ot[j1:j2] if (cand_names - have) and not (have - cand_names) else dt[i1:i2]
    return " ".join(out)


RULES = {
    "clip_names": clip_names,
    "splice_to_adapter": lambda b, a, d: splice(a, b, d),
    "splice_to_base": lambda b, a, d: splice(b, a, d),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True,
                    help="file with 'base+boost+fuzzy' and '<key>+boost+fuzzy' (evaluate_adapter.py or second_decode.py)")
    ap.add_argument("--adapter-key", required=True,
                    help="second system in that file, e.g. lintest_ep9 or alpha3 (plays the 'adapter' role in the rules)")
    ap.add_argument("--rule", action="append", required=True, choices=list(RULES))
    ap.add_argument("--vs", type=Path, action="append", default=[],
                    help="earlier combine_*.json result(s) with one rule each, added to the paired comparisons")
    ap.add_argument("--name", default="", help="suffix for the output file name")
    args = ap.parse_args()

    ev = json.load(open(args.eval))
    split = ev["split"]
    assert split != "test" or len(args.rule) == 1, "on test, run exactly one (pre-selected) rule"
    saved = json.load(open(REPO / f"preds_{split}.json"))
    refs, dicts = saved["refs"], saved["dicts"]
    base, adapter = ev["base+boost+fuzzy"], ev[f"{args.adapter_key}+boost+fuzzy"]

    second = f"{args.adapter_key}+boost+fuzzy"
    systems = {"base+boost+fuzzy": base, second: adapter}
    changed = {}
    for r in args.rule:
        systems[r] = [RULES[r](b, a, d) for b, a, d in zip(base, adapter, dicts)]
        changed[r] = {"from_base": sum(x != b for x, b in zip(systems[r], base)),
                      "from_adapter": sum(x != a for x, a in zip(systems[r], adapter))}
    earlier = []
    for f in args.vs:
        prev = json.load(open(f))
        assert prev["split"] == split and len(prev["rules"]) == 1
        k = f"{prev['rules'][0]} ({prev['adapter_key']})"
        systems[k] = prev["outputs"][prev["rules"][0]]
        earlier.append(k)

    stats = {k: clip_stats(v, refs, dicts) for k, v in systems.items()}
    n = len(stats["base+boost+fuzzy"])
    pairs = [(r, y) for r in args.rule for y in ["base+boost+fuzzy", second] + earlier]
    random.seed(0)
    boot = {k: ([], []) for k in systems}
    diffs = {p: ([], []) for p in pairs}
    for _ in range(2000):
        idx = [random.randrange(n) for _ in range(n)]
        res = {k: agg(stats[k], idx) for k in systems}
        for k, (w, rc) in res.items():
            boot[k][0].append(w); boot[k][1].append(rc)
        for x, y in pairs:
            diffs[(x, y)][0].append(res[x][0] - res[y][0])
            diffs[(x, y)][1].append(res[x][1] - res[y][1])

    full = list(range(n))
    out = {"split": split, "eval": str(args.eval), "adapter_key": args.adapter_key, "rules": args.rule,
           "changed_clips": changed, "table": {}, "paired": {}, "outputs": {r: systems[r] for r in args.rule}}
    print(f"split={split} clips={n}")
    for k in systems:
        w, rc = agg(stats[k], full)
        hits, tot = sum(s[2] for s in stats[k]), sum(s[3] for s in stats[k])
        (wl, wh), (rl, rh) = ci(boot[k][0]), ci(boot[k][1])
        out["table"][k] = {"hits": hits, "names": tot, "recall": rc, "recall_ci": [rl, rh], "wer": w, "wer_ci": [wl, wh]}
        print(f"  {k:34s} recall {hits}/{tot} = {100*rc:5.1f}% [{100*rl:.1f}, {100*rh:.1f}] | "
              f"WER {100*w:5.2f}% [{100*wl:.2f}, {100*wh:.2f}]")
    print("  paired differences (first minus second), 95% CI:")
    for x, y in pairs:
        (wl, wh), (rl, rh) = ci(diffs[(x, y)][0]), ci(diffs[(x, y)][1])
        dw = agg(stats[x], full)[0] - agg(stats[y], full)[0]
        dr = agg(stats[x], full)[1] - agg(stats[y], full)[1]
        out["paired"][f"{x} - {y}"] = {"recall": [dr, rl, rh], "wer": [dw, wl, wh]}
        print(f"    {x:18s} - {y:34s} recall {100*dr:+5.1f} [{100*rl:+.1f}, {100*rh:+.1f}] | "
              f"WER {100*dw:+5.2f} [{100*wl:+.2f}, {100*wh:+.2f}]")
    print("  clips changed:", changed)
    dest = REPO / "adapter" / "data" / "runs" / f"combine_{split}_{'_'.join(args.rule)}{args.name}.json"
    json.dump(out, open(dest, "w"), indent=1)
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
