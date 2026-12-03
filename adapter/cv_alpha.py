"""5-fold cross-validation over the test clips to choose NeMo's boosting alpha.

Motivation: the 100-clip dev split could not separate alpha 2.0 and 3.0. This is
cross-validation on test, reported next to (not instead of) the dev-tuned alpha 2.0 result.

Selection rule (fixed in RESULTS.md before running): folds from random.Random(0) shuffling the
772 clip indices, fold k = shuffled positions with position % 5 == k. For each fold, on the
other 4 folds: eligible alphas have WER at most 0.30 points above alpha 2.0 and no more false
names than alpha 2.0; pick the highest name recall; ties go to the lower WER, then the alpha
nearest 2.0, then the lower alpha. The held-out fold takes the chosen alpha's outputs.
False name = a listed name present in the output but not in the reference (per clip and name).

Inputs (all boost + fuzzy, base model): alpha 2.0 from the evaluate_adapter.py test result,
the others from second_decode.py. Runs in ./venv.
"""

import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "adapter"))

from context_biasing.text_utils import present  # noqa: E402
from evaluate_adapter import agg, ci, clip_stats  # noqa: E402

RUNS = REPO / "adapter" / "data" / "runs"
ALPHAS = [1.0, 2.0, 3.0, 4.0]
K, WER_MARGIN = 5, 0.003


def load_outputs():
    out = {2.0: json.load(open(RUNS / "eval_test_test_final.json"))["base+boost+fuzzy"]}
    for a in (1.0, 3.0, 4.0):
        out[a] = json.load(open(RUNS / f"second_test_alpha{a:g}.json"))[f"alpha{a:g}+boost+fuzzy"]
    return out


def false_names(preds, refs, dicts, idx):
    return sum(1 for i in idx for n in dicts[i] if present(preds[i], n) and not present(refs[i], n))


def main():
    saved = json.load(open(REPO / "preds_test.json"))
    refs, dicts = saved["refs"], saved["dicts"]
    outs = load_outputs()
    n = len(refs)
    assert all(len(v) == n for v in outs.values())
    # clip_stats skips clips with an empty reference; keep the clip index of each stats row
    from context_biasing.text_utils import norm
    keep = [i for i in range(n) if norm(refs[i])]
    pos = {c: j for j, c in enumerate(keep)}
    stats = {a: clip_stats(outs[a], refs, dicts) for a in ALPHAS}

    order = list(range(n))
    random.Random(0).shuffle(order)
    folds = [[c for p, c in enumerate(order) if p % K == k] for k in range(K)]

    chosen, cv = [], [None] * n
    for k, held in enumerate(folds):
        train = [pos[c] for f in range(K) if f != k for c in folds[f] if c in pos]
        train_clips = [c for f in range(K) if f != k for c in folds[f]]
        res = {}
        for a in ALPHAS:
            w, r = agg(stats[a], train)
            res[a] = {"wer": w, "recall": r, "hits": sum(stats[a][j][2] for j in train),
                      "false": false_names(outs[a], refs, dicts, train_clips)}
        ref = res[2.0]
        ok = [a for a in ALPHAS if res[a]["wer"] <= ref["wer"] + WER_MARGIN and res[a]["false"] <= ref["false"]]
        pick = sorted(ok, key=lambda a: (-res[a]["hits"], res[a]["wer"], abs(a - 2.0), a))[0]
        chosen.append({"fold": k, "clips": len(held), "alpha": pick, "eligible": ok,
                       "train": {str(a): v for a, v in res.items()}})
        for c in held:
            cv[c] = outs[pick][c]
        print(f"fold {k}: {len(held)} clips | picked alpha {pick} | eligible {ok} | train recall "
              + ", ".join(f"{a:g}: {res[a]['hits']} ({100*res[a]['recall']:.1f}%) WER {100*res[a]['wer']:.2f} "
                          f"false {res[a]['false']}" for a in ALPHAS))

    systems = {"alpha 2.0 (dev-tuned)": outs[2.0], "cross-validated alpha": cv}
    systems.update({f"alpha {a:g} (all folds)": outs[a] for a in ALPHAS if a != 2.0})
    st = {k: clip_stats(v, refs, dicts) for k, v in systems.items()}
    m = len(st["alpha 2.0 (dev-tuned)"])
    random.seed(0)
    boot = {k: ([], []) for k in st}
    diff = ([], [])
    for _ in range(2000):
        idx = [random.randrange(m) for _ in range(m)]
        res = {k: agg(st[k], idx) for k in st}
        for k, (w, r) in res.items():
            boot[k][0].append(w); boot[k][1].append(r)
        diff[0].append(res["cross-validated alpha"][0] - res["alpha 2.0 (dev-tuned)"][0])
        diff[1].append(res["cross-validated alpha"][1] - res["alpha 2.0 (dev-tuned)"][1])
    full = list(range(m))
    table = {}
    print(f"\nRESULTS test, {m} clips (held-out folds combined for the cross-validated row):")
    for k in st:
        w, r = agg(st[k], full)
        hits, tot = sum(s[2] for s in st[k]), sum(s[3] for s in st[k])
        (wl, wh), (rl, rh) = ci(boot[k][0]), ci(boot[k][1])
        fa = false_names(systems[k], refs, dicts, range(n))
        table[k] = {"hits": hits, "names": tot, "recall": r, "recall_ci": [rl, rh], "wer": w, "wer_ci": [wl, wh],
                    "false_names": fa}
        print(f"  {k:24s} recall {hits}/{tot} = {100*r:5.1f}% [{100*rl:.1f}, {100*rh:.1f}] | "
              f"WER {100*w:5.2f}% [{100*wl:.2f}, {100*wh:.2f}] | false names {fa}")
    (wl, wh), (rl, rh) = ci(diff[0]), ci(diff[1])
    dw = table["cross-validated alpha"]["wer"] - table["alpha 2.0 (dev-tuned)"]["wer"]
    dr = table["cross-validated alpha"]["recall"] - table["alpha 2.0 (dev-tuned)"]["recall"]
    print(f"  paired: cross-validated - alpha 2.0: recall {100*dr:+.1f} [{100*rl:+.1f}, {100*rh:+.1f}] | "
          f"WER {100*dw:+.2f} [{100*wl:+.2f}, {100*wh:+.2f}]")
    dest = RUNS / "cv_alpha_test.json"
    json.dump({"folds": chosen, "table": table, "paired": {"recall": [dr, rl, rh], "wer": [dw, wl, wh]},
               "outputs": cv}, open(dest, "w"), indent=1)
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
