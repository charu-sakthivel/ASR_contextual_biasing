"""How much does the fuzzy step's possessive handling matter?

The possessive handling was added after seeing an error in test clip 55.
This compares fuzzy correction with and without it, on dev (not used to
design the rule) and on test, from saved predictions. No model run.

Usage:
    python possessive_ablation.py
"""

import json
import re

from jiwer import wer

from context_biasing.text_utils import lev, norm, present

WITH_POSSESSIVE = r"^(\W*)(.*?)((?:['’]s)?\W*)$"
WITHOUT_POSSESSIVE = r"^(\W*)(.*?)(\W*)$"


def fuzzy(pred, phrases, pattern):
    names = sorted({re.sub(r"['’]s$", "", p) for p in phrases if " " not in p})
    out = []
    for w in pred.split(" "):
        pre, core, post = re.match(pattern, w).groups()
        if core and core[0].isupper():
            best = None
            for n in names:
                if core.lower() == n.lower():
                    best = None
                    break
                d = lev(core.lower(), n.lower())
                limit = 1 if len(n) <= 5 else 2
                if d <= limit and (best is None or d < best[0]):
                    best = (d, n)
            if best:
                core = best[1]
        out.append(pre + core + post)
    return " ".join(out)


def score(preds, refs, dicts):
    hits = sum(
        1
        for p, r, d in zip(preds, refs, dicts)
        for n in d
        if present(r, n) and present(p, n)
    )
    total = sum(1 for r, d in zip(refs, dicts) for n in d if present(r, n))
    return hits, total, wer([norm(r) for r in refs], [norm(p) for p in preds])


for split in ["dev", "test"]:
    d = json.load(open(f"preds_{split}.json"))
    refs, dicts = d["refs"], d["dicts"]
    for key, label in [("baseline", "baseline"), ("boosted_2.0", "NeMo boosting")]:
        src = d[key]
        a = [fuzzy(p, n, WITHOUT_POSSESSIVE) for p, n in zip(src, dicts)]
        b = [fuzzy(p, n, WITH_POSSESSIVE) for p, n in zip(src, dicts)]
        ha, t, wa = score(a, refs, dicts)
        hb, _, wb = score(b, refs, dicts)
        changed = sum(x != y for x, y in zip(a, b))
        print(
            f"RESULT {split:4s} {label:14s} without possessive: {ha}/{t} WER {wa:.4f} | "
            f"with: {hb}/{t} WER {wb:.4f} | clips that differ: {changed}"
        )
