"""Evaluate Parakeet-TDT with a trained encoder adapter, with and without boosting + fuzzy correction.

Same pipeline and metrics as the earlier project:
  - greedy decoding;
  - beam 4 + NeMo phrase boosting with the clip's name list (alpha 2.0, context_score 1.0,
    depth_scaling 2.0), as in evaluate.py; clips with an empty list keep the greedy output;
  - fuzzy correction (context_biasing.text_utils.fuzzy_fix), as in recompute_final.py;
  - name recall and WER (norm/present from text_utils) with 95% bootstrap intervals over
    clips (2,000 resamples, seed 0) and paired differences.

The base model is re-run (adapter disabled) and checked against the saved predictions
in preds_<split>.json, so base and adapter systems come from the same code.

Runs in ./venv on CPU. Writes adapter/data/runs/eval_<split>_<tag>.json.
Usage: python adapter/evaluate_adapter.py --split dev --adapter <adapter_epochN.pt> --tag linA_ep9
"""

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # the local NeMo install imports context_biasing

import jiwer  # noqa: E402
import torch  # noqa: E402
import nemo.collections.asr as nemo_asr  # noqa: E402
from datasets import load_dataset  # noqa: E402
from nemo.collections.common.parts.adapter_modules import LinearAdapterConfig  # noqa: E402
from nemo.core import adapter_mixins  # noqa: E402
from omegaconf import open_dict  # noqa: E402

from context_biasing.text_utils import fuzzy_fix, norm, present  # noqa: E402

MODEL = "nvidia/parakeet-tdt-0.6b-v2"
ALPHA, BEAM = 2.0, 4
ADAPTER_NAME = "encoder:lin"


def load_model(adapter_path, dim):
    cfg = nemo_asr.models.ASRModel.from_pretrained(MODEL, return_config=True)
    with open_dict(cfg):
        cfg.encoder._target_ = adapter_mixins.get_registered_adapter(cfg.encoder._target_).adapter_class_path
    model = nemo_asr.models.ASRModel.from_pretrained(MODEL, override_config_path=cfg)
    model.add_adapter(name=ADAPTER_NAME, cfg=LinearAdapterConfig(in_features=cfg.encoder.d_model, dim=dim))
    sd = torch.load(adapter_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    adapter_keys = {k for k in model.state_dict() if ".adapter_layer." in k}
    assert not unexpected and adapter_keys == set(sd), "adapter checkpoint does not match the model"
    assert not (adapter_keys & set(missing))
    model.eval()
    return model


def decode_all(model, audios, dicts, adapter_on):
    """Greedy and boosted outputs for every clip."""
    model.set_enabled_adapters(name=ADAPTER_NAME, enabled=adapter_on)
    greedy_cfg = copy.deepcopy(model.cfg.decoding)
    model.change_decoding_strategy(greedy_cfg, verbose=False)
    greedy, boosted = [], []
    for i, a in enumerate(audios):
        greedy.append(first_text(model.transcribe([a], verbose=False)))
    for i, (a, d) in enumerate(zip(audios, dicts)):
        if not d:
            boosted.append(greedy[i])
            continue
        cfg = copy.deepcopy(greedy_cfg)
        with open_dict(cfg):
            cfg.strategy = "malsd_batch"
            cfg.beam.beam_size = BEAM
            cfg.beam.allow_cuda_graphs = False
            cfg.beam.boosting_tree = {"key_phrases_list": d, "context_score": 1.0, "depth_scaling": 2.0}
            cfg.beam.boosting_tree_alpha = ALPHA
        model.change_decoding_strategy(cfg, verbose=False)
        boosted.append(first_text(model.transcribe([a], verbose=False)))
        if (i + 1) % 25 == 0:
            print(f"  boosted {i + 1}/{len(audios)}", flush=True)
    model.change_decoding_strategy(greedy_cfg, verbose=False)
    model.eval()
    return greedy, boosted


def first_text(out):
    h = out[0]
    h = h[0] if isinstance(h, list) else h
    return h.text


def clip_stats(preds, refs_raw, dicts):
    rows = []
    for p, ref_raw, d in zip(preds, refs_raw, dicts):
        ref = norm(ref_raw)
        if not ref:
            continue
        nref = len(ref.split())
        hyp = norm(p)
        if hyp:
            o = jiwer.process_words(ref, hyp)
            errs = o.substitutions + o.deletions + o.insertions
        else:
            errs = nref
        tot = sum(1 for ph in d if present(ref_raw, ph))
        hits = sum(1 for ph in d if present(ref_raw, ph) and present(p, ph))
        rows.append((errs, nref, hits, tot))
    return rows


def agg(rows, idx):
    r = [rows[j] for j in idx]
    return sum(x[0] for x in r) / sum(x[1] for x in r), sum(x[2] for x in r) / sum(x[3] for x in r)


def ci(v):
    v = sorted(v)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dim", type=int, default=32)
    args = ap.parse_args()
    t_start = time.time()

    saved = json.load(open(REPO / f"preds_{args.split}.json"))
    assert saved["beam"] == BEAM
    refs_raw, dicts = saved["refs"], saved["dicts"]
    ds = load_dataset("argmaxinc/contextual-earnings22", split=args.split)
    assert [x["text"] for x in ds] == refs_raw
    audios = [ds[i]["audio"].get_all_samples().data.squeeze() for i in range(len(ds))]
    print(f"split={args.split} clips={len(audios)}", flush=True)

    model = load_model(args.adapter, args.dim)
    out = {"split": args.split, "adapter": str(args.adapter), "tag": args.tag, "alpha": ALPHA, "beam": BEAM}
    for name, on in [("base", False), ("adapter", True)]:
        t0 = time.time()
        print(f"decoding: {name}", flush=True)
        g, b = decode_all(model, audios, dicts, on)
        out[name] = g
        out[f"{name}+boost"] = b
        out[f"{name}_minutes"] = (time.time() - t0) / 60
    for name in ("base", "adapter"):
        out[f"{name}+fuzzy"] = [fuzzy_fix(p, d) for p, d in zip(out[name], dicts)]
        out[f"{name}+boost+fuzzy"] = [fuzzy_fix(p, d) for p, d in zip(out[f"{name}+boost"], dicts)]

    # The re-run base must reproduce the earlier project's saved predictions.
    same_g = sum(a == b for a, b in zip(out["base"], saved["baseline"]))
    same_b = sum(a == b for a, b in zip(out["base+boost"], saved[f"boosted_{ALPHA}"]))
    print(f"CHECK base greedy identical to saved: {same_g}/{len(audios)} | base+boost identical: {same_b}/{len(audios)}")
    out["check_identical"] = {"greedy": same_g, "boost": same_b, "n": len(audios)}

    systems = ["base", "base+fuzzy", "base+boost", "base+boost+fuzzy",
               "adapter", "adapter+fuzzy", "adapter+boost", "adapter+boost+fuzzy"]
    pairs = [("adapter", "base"), ("adapter+fuzzy", "base+fuzzy"), ("adapter+boost", "base+boost"),
             ("adapter+boost+fuzzy", "base+boost+fuzzy"), ("adapter", "base+boost+fuzzy")]
    stats = {k: clip_stats(out[k], refs_raw, dicts) for k in systems}
    n = len(stats["base"])
    random.seed(0)
    boot = {k: ([], []) for k in systems}
    diffs = {p: ([], []) for p in pairs}
    for _ in range(2000):
        idx = [random.randrange(n) for _ in range(n)]
        res = {k: agg(stats[k], idx) for k in systems}
        for k, (w, r) in res.items():
            boot[k][0].append(w); boot[k][1].append(r)
        for x, y in pairs:
            diffs[(x, y)][0].append(res[x][0] - res[y][0])
            diffs[(x, y)][1].append(res[x][1] - res[y][1])

    full = list(range(n))
    total = sum(s[3] for s in stats["base"])
    table = {}
    print(f"\nRESULTS split={args.split} adapter={args.tag} (clips with a non-empty reference: {n}; names: {total})")
    for k in systems:
        w, r = agg(stats[k], full)
        hits = sum(s[2] for s in stats[k])
        (wl, wh), (rl, rh) = ci(boot[k][0]), ci(boot[k][1])
        table[k] = {"recall": r, "hits": hits, "names": total, "recall_ci": [rl, rh], "wer": w, "wer_ci": [wl, wh]}
        print(f"  {k:22s} recall {hits}/{total} = {100*r:5.1f}% [{100*rl:.1f}, {100*rh:.1f}] | "
              f"WER {100*w:5.2f}% [{100*wl:.2f}, {100*wh:.2f}]")
    print("Paired differences (first minus second), 95% CI:")
    out["paired"] = {}
    for x, y in pairs:
        (wl, wh), (rl, rh) = ci(diffs[(x, y)][0]), ci(diffs[(x, y)][1])
        dw = agg(stats[x], full)[0] - agg(stats[y], full)[0]
        dr = agg(stats[x], full)[1] - agg(stats[y], full)[1]
        out["paired"][f"{x} - {y}"] = {"recall": [dr, rl, rh], "wer": [dw, wl, wh]}
        print(f"  {x:22s} - {y:18s} recall {100*dr:+5.1f} [{100*rl:+.1f}, {100*rh:+.1f}] | "
              f"WER {100*dw:+5.2f} [{100*wl:+.2f}, {100*wh:+.2f}]")
    out["table"] = table
    out["minutes_total"] = (time.time() - t_start) / 60
    dest = REPO / "adapter" / "data" / "runs" / f"eval_{args.split}_{args.tag}.json"
    json.dump(out, open(dest, "w"), indent=1)
    print(f"\nsaved {dest} | {out['minutes_total']:.1f} min")


if __name__ == "__main__":
    main()
