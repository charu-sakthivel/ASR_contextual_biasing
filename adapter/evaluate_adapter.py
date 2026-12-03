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

Several adapters can be evaluated in one run (base decoded once). With --known-names, name
recall is also reported separately for names in that list (e.g. dev names, for a model trained
on them) and for all other names.

Runs in ./venv on CPU. Writes adapter/data/runs/eval_<split>_<tag>.json.
Usage: python adapter/evaluate_adapter.py --split dev --adapter linA_ep9=<adapter_epoch9.pt> --tag linA_ep9
       python adapter/evaluate_adapter.py --split test --adapter lintest_ep9=<...pt> --adapter linA_ep9=<...pt> \
              --known-names adapter/data/names_dev.json --tag test_final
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


def load_model(adapters, dim):
    """adapters: {tag: checkpoint path}; each becomes adapter 'encoder:<tag>' (all disabled)."""
    cfg = nemo_asr.models.ASRModel.from_pretrained(MODEL, return_config=True)
    with open_dict(cfg):
        cfg.encoder._target_ = adapter_mixins.get_registered_adapter(cfg.encoder._target_).adapter_class_path
    model = nemo_asr.models.ASRModel.from_pretrained(MODEL, override_config_path=cfg)
    for tag, path in adapters.items():
        model.add_adapter(name=f"encoder:{tag}", cfg=LinearAdapterConfig(in_features=cfg.encoder.d_model, dim=dim))
        # checkpoints were saved with the training notebook's adapter name "lin"
        sd = {k.replace(".adapter_layer.lin.", f".adapter_layer.{tag}."): v
              for k, v in torch.load(path, map_location="cpu").items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        mine = {k for k in model.state_dict() if f".adapter_layer.{tag}." in k}
        assert not unexpected and mine == set(sd) and not (mine & set(missing)), f"checkpoint {path} does not match"
    if adapters:
        model.set_enabled_adapters(enabled=False)
    model.eval()
    return model


def decode_all(model, audios, dicts, tag, alpha=ALPHA):
    """Greedy and boosted outputs for every clip, with adapter <tag> enabled (None: base model)."""
    if "adapters" in model.cfg:  # NeMo errors on these calls when no adapter was ever added
        model.set_enabled_adapters(enabled=False)
        if tag is not None:
            model.set_enabled_adapters(name=f"encoder:{tag}", enabled=True)
        assert model.get_enabled_adapters() == ([tag] if tag else [])
    else:
        assert tag is None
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
            cfg.beam.boosting_tree_alpha = alpha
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


def clip_stats(preds, refs_raw, dicts, keep=None):
    """Per clip: (word errors, ref words, name hits, names). keep(name) restricts the names counted."""
    rows = []
    for p, ref_raw, d in zip(preds, refs_raw, dicts):
        d = [ph for ph in d if keep is None or keep(ph)]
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
    ap.add_argument("--adapter", action="append", required=True, help="tag=path; repeatable")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--known-names", type=Path, help="JSON list; recall also reported for names in / not in it")
    args = ap.parse_args()
    adapters = dict(a.split("=", 1) for a in args.adapter)
    t_start = time.time()

    saved = json.load(open(REPO / f"preds_{args.split}.json"))
    assert saved["beam"] == BEAM
    refs_raw, dicts = saved["refs"], saved["dicts"]
    ds = load_dataset("argmaxinc/contextual-earnings22", split=args.split)
    assert [x["text"] for x in ds] == refs_raw
    audios = [ds[i]["audio"].get_all_samples().data.squeeze() for i in range(len(ds))]
    print(f"split={args.split} clips={len(audios)}", flush=True)

    model = load_model(adapters, args.dim)
    out = {"split": args.split, "adapters": adapters, "tag": args.tag, "alpha": ALPHA, "beam": BEAM}
    models = ["base"] + list(adapters)
    for name in models:
        t0 = time.time()
        print(f"decoding: {name}", flush=True)
        g, b = decode_all(model, audios, dicts, None if name == "base" else name)
        out[name] = g
        out[f"{name}+boost"] = b
        out[f"{name}_minutes"] = (time.time() - t0) / 60
    for name in models:
        out[f"{name}+fuzzy"] = [fuzzy_fix(p, d) for p, d in zip(out[name], dicts)]
        out[f"{name}+boost+fuzzy"] = [fuzzy_fix(p, d) for p, d in zip(out[f"{name}+boost"], dicts)]

    # The re-run base must reproduce the earlier project's saved predictions.
    same_g = sum(a == b for a, b in zip(out["base"], saved["baseline"]))
    same_b = sum(a == b for a, b in zip(out["base+boost"], saved[f"boosted_{ALPHA}"]))
    print(f"CHECK base greedy identical to saved: {same_g}/{len(audios)} | base+boost identical: {same_b}/{len(audios)}")
    out["check_identical"] = {"greedy": same_g, "boost": same_b, "n": len(audios)}

    levels = ["", "+fuzzy", "+boost", "+boost+fuzzy"]
    systems = [m + lv for m in models for lv in levels]
    pairs = []
    for a in adapters:
        pairs += [(a + lv, "base" + lv) for lv in levels] + [(a, "base+boost+fuzzy")]
    tags = list(adapters)
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            pairs += [(tags[i] + lv, tags[j] + lv) for lv in ("", "+boost+fuzzy")]

    subsets = {"all": None}
    if args.known_names:
        known = {n.lower() for n in json.load(open(args.known_names))}
        subsets[f"in {args.known_names.stem}"] = lambda ph: ph.lower() in known
        subsets[f"not in {args.known_names.stem}"] = lambda ph: ph.lower() not in known
    out["paired"], table = {}, {}
    for sname, keep in subsets.items():
        stats = {k: clip_stats(out[k], refs_raw, dicts, keep) for k in systems}
        n = len(stats["base"])
        total = sum(s_[3] for s_ in stats["base"])
        distinct = len({ph.lower() for r, d in zip(refs_raw, dicts) for ph in d
                        if present(r, ph) and (keep is None or keep(ph))})
        random.seed(0)
        boot = {k: ([], []) for k in systems}
        diffs = {p_: ([], []) for p_ in pairs}
        for _ in range(2000):
            idx = [random.randrange(n) for _ in range(n)]
            res = {k: agg(stats[k], idx) for k in systems}
            for k, (w, r) in res.items():
                boot[k][0].append(w); boot[k][1].append(r)
            for x, y in pairs:
                diffs[(x, y)][0].append(res[x][0] - res[y][0])
                diffs[(x, y)][1].append(res[x][1] - res[y][1])
        full = list(range(n))
        print(f"\nRESULTS split={args.split} names={sname}: {total} spoken name occurrences "
              f"({distinct} distinct names), {n} clips")
        table[sname] = {}
        for k in systems:
            w, r = agg(stats[k], full)
            hits = sum(s_[2] for s_ in stats[k])
            (wl, wh), (rl, rh) = ci(boot[k][0]), ci(boot[k][1])
            table[sname][k] = {"recall": r, "hits": hits, "names": total, "recall_ci": [rl, rh],
                               "wer": w, "wer_ci": [wl, wh]}
            wer_txt = f" | WER {100*w:5.2f}% [{100*wl:.2f}, {100*wh:.2f}]" if keep is None else ""
            print(f"  {k:26s} recall {hits}/{total} = {100*r:5.1f}% [{100*rl:.1f}, {100*rh:.1f}]{wer_txt}")
        print("  paired differences (first minus second), 95% CI:")
        out["paired"][sname] = {}
        for x, y in pairs:
            (wl, wh), (rl, rh) = ci(diffs[(x, y)][0]), ci(diffs[(x, y)][1])
            dw = agg(stats[x], full)[0] - agg(stats[y], full)[0]
            dr = agg(stats[x], full)[1] - agg(stats[y], full)[1]
            out["paired"][sname][f"{x} - {y}"] = {"recall": [dr, rl, rh], "wer": [dw, wl, wh]}
            wer_txt = f" | WER {100*dw:+5.2f} [{100*wl:+.2f}, {100*wh:+.2f}]" if keep is None else ""
            print(f"    {x:24s} - {y:20s} recall {100*dr:+5.1f} [{100*rl:+.1f}, {100*rh:+.1f}]{wer_txt}")
    out["table"] = table
    out["minutes_total"] = (time.time() - t_start) / 60
    dest = REPO / "adapter" / "data" / "runs" / f"eval_{args.split}_{args.tag}.json"
    json.dump(out, open(dest, "w"), indent=1)
    print(f"\nsaved {dest} | {out['minutes_total']:.1f} min")


if __name__ == "__main__":
    main()
