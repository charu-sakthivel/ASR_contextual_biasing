"""Are the still-missed names anywhere in the beam's top candidates?

For every test clip where a spoken name is still missing after NeMo boosting
+ fuzzy correction, decode again with a wide beam (no biasing) and check
whether each missing name appears in ANY of the n-best hypotheses.

A name that is in no hypothesis was never proposed within this beam: no
rescoring of the beam's candidates can recover it. (A wider beam or a
different decoder might still find it, so this is a limit of the beam, not
proof the name is unrecoverable.)

Usage:
    python oracle_nbest.py --beam 16
"""

import argparse
import copy
import json

import nemo.collections.asr as nemo_asr
from datasets import load_dataset
from omegaconf import open_dict

from context_biasing.text_utils import fuzzy_fix, present

ap = argparse.ArgumentParser()
ap.add_argument("--beam", type=int, default=16)
args = ap.parse_args()

d = json.load(open("preds_test.json"))
refs, dicts = d["refs"], d["dicts"]
best = [fuzzy_fix(p, n) for p, n in zip(d["boosted_2.0"], dicts)]

todo = []
for i, (p, r, names) in enumerate(zip(best, refs, dicts)):
    missing = [n for n in names if present(r, n) and not present(p, n)]
    if missing:
        todo.append((i, missing))
print(
    f"RESULT clips with a missed name: {len(todo)}, missed names: {sum(len(m) for _, m in todo)}"
)

dataset = load_dataset("argmaxinc/contextual-earnings22", split="test")
model = nemo_asr.models.ASRModel.from_pretrained(
    model_name="nvidia/parakeet-tdt-0.6b-v2"
)
cfg = copy.deepcopy(model.cfg.decoding)
with open_dict(cfg):
    cfg.strategy = "malsd_batch"
    cfg.beam.beam_size = args.beam
    cfg.beam.allow_cuda_graphs = False
    cfg.beam.return_best_hypothesis = False
model.change_decoding_strategy(cfg)

found = absent = 0
rows = []
for k, (i, missing) in enumerate(todo):
    print(f"clip {k + 1}/{len(todo)}")
    audio = dataset[i]["audio"].get_all_samples().data.squeeze()
    out = model.transcribe([audio], verbose=False)[0]
    hyps = out.n_best_hypotheses if hasattr(out, "n_best_hypotheses") else out
    texts = [h.text for h in hyps] if isinstance(hyps, list) else [hyps.text]
    for name in missing:
        hit = any(present(t, name) for t in texts)
        found += hit
        absent += not hit
        rows.append({"clip": i, "name": name, "in_nbest": hit, "n_best": len(texts)})

json.dump(rows, open(f"oracle_nbest_test_beam{args.beam}.json", "w"), indent=1)
total = found + absent
print(
    f"RESULT beam {args.beam}: missed names found somewhere in the n-best: {found}/{total} ({found / total:.1%}); "
    f"in no candidate: {absent}/{total} ({absent / total:.1%})"
)
