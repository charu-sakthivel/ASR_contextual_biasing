"""Oracle n-best check with an adapter: are names still missed after boosting + fuzzy proposed at all?

Same method as oracle_nbest.py (beam 16, no biasing, a name counts as proposed if it appears
in any n-best hypothesis), with the encoder adapter enabled. Missed names are taken from the
adapter's boost + fuzzy output in an evaluate_adapter.py result file.

Also reports, for the names the base model never proposed (oracle_nbest_test_beam16.json),
how many the adapter system now gets right or at least proposes.

Runs in ./venv on CPU.
Usage: python adapter/oracle_nbest_adapter.py --eval adapter/data/runs/eval_test_<tag>.json \
           --adapter lintest_ep9=<adapter_epoch9.pt>
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "adapter"))

from datasets import load_dataset  # noqa: E402
from omegaconf import open_dict  # noqa: E402

from context_biasing.text_utils import present  # noqa: E402
from evaluate_adapter import load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--adapter", required=True, help="tag=path")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--dim", type=int, default=32)
    args = ap.parse_args()
    tag, path = args.adapter.split("=", 1)
    t_start = time.time()

    ev = json.load(open(args.eval))
    assert ev["split"] == "test"
    saved = json.load(open(REPO / "preds_test.json"))
    refs, dicts = saved["refs"], saved["dicts"]
    best = ev[f"{tag}+boost+fuzzy"]
    missed = {i: [n for n in d if present(r, n) and not present(p, n)]
              for i, (p, r, d) in enumerate(zip(best, refs, dicts))}
    missed = {i: m for i, m in missed.items() if m}

    base_rows = json.load(open(REPO / f"oracle_nbest_test_beam{args.beam}.json"))
    base_absent = [(x["clip"], x["name"]) for x in base_rows if not x["in_nbest"]]

    clips = sorted(set(missed) | {c for c, _ in base_absent})
    print(f"adapter {tag}: {sum(map(len, missed.values()))} names missed after boost + fuzzy "
          f"in {len(missed)} clips; decoding {len(clips)} clips with beam {args.beam}", flush=True)

    ds = load_dataset("argmaxinc/contextual-earnings22", split="test")
    model = load_model({tag: path}, args.dim)
    model.set_enabled_adapters(name=f"encoder:{tag}", enabled=True)
    cfg = copy.deepcopy(model.cfg.decoding)
    with open_dict(cfg):
        cfg.strategy = "malsd_batch"
        cfg.beam.beam_size = args.beam
        cfg.beam.allow_cuda_graphs = False
        cfg.beam.return_best_hypothesis = False
    model.change_decoding_strategy(cfg, verbose=False)

    nbest = {}
    for k, i in enumerate(clips):
        audio = ds[i]["audio"].get_all_samples().data.squeeze()
        out = model.transcribe([audio], verbose=False)[0]
        hyps = out.n_best_hypotheses if hasattr(out, "n_best_hypotheses") else out
        nbest[i] = [h.text for h in hyps] if isinstance(hyps, list) else [hyps.text]
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(clips)}", flush=True)

    rows = [{"clip": i, "name": n, "in_nbest": any(present(t, n) for t in nbest[i]), "n_best": len(nbest[i])}
            for i, m in missed.items() for n in m]
    absent = sum(not r["in_nbest"] for r in rows)
    print(f"RESULT after (adapter {tag}): names missed after boost + fuzzy: {len(rows)}; "
          f"in no beam-{args.beam} candidate: {absent}/{len(rows)} ({100 * absent / max(1, len(rows)):.1f}%)")
    b_abs = sum(1 for _ in base_absent)
    print(f"RESULT before (base, saved): names missed after boost + fuzzy: {len(base_rows)}; "
          f"in no beam-{args.beam} candidate: {b_abs}/{len(base_rows)} ({100 * b_abs / len(base_rows):.1f}%)")

    fixed = sum(1 for c, n in base_absent if present(best[c], n))
    proposed = sum(1 for c, n in base_absent if not present(best[c], n) and any(present(t, n) for t in nbest[c]))
    still = len(base_absent) - fixed - proposed
    print(f"RESULT of the {len(base_absent)} names the base model never proposed: now correct with adapter "
          f"+ boost + fuzzy {fixed}; not output but in the adapter's n-best {proposed}; still never proposed {still}")

    result = {"tag": tag, "beam": args.beam, "after_rows": rows,
              "base_never_proposed": {"total": len(base_absent), "now_correct": fixed,
                                      "now_proposed": proposed, "still_absent": still},
              "minutes": (time.time() - t_start) / 60}
    dest = REPO / "adapter" / "data" / "runs" / f"oracle_nbest_test_beam{args.beam}_{tag}.json"
    json.dump(result, open(dest, "w"), indent=1)
    print(f"saved {dest} | {result['minutes']:.1f} min")


if __name__ == "__main__":
    main()
