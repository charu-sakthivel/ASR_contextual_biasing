"""Decoding time on CPU: greedy, beam search, NeMo boosting, my trie.

Times are per clip on this machine, with the model already loaded and one
warm-up clip discarded. Setup time (building the boosting tree or my trie's
lookup tables for each clip) is measured separately from decoding.
Real-time factor (RTF) = processing time / audio duration; lower is faster.

Usage:
    python latency.py --n 30
"""

import argparse
import copy
import time

import nemo.collections.asr as nemo_asr
import nemo.collections.asr.parts.submodules.rnnt_decoding as rd
from datasets import load_dataset
from omegaconf import open_dict

from context_biasing.trie_fusion import TrieFusionModel

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30)
args = ap.parse_args()

dataset = load_dataset("argmaxinc/contextual-earnings22", split="dev")
model = nemo_asr.models.ASRModel.from_pretrained(
    model_name="nvidia/parakeet-tdt-0.6b-v2"
)
orig_cfg = copy.deepcopy(model.cfg.decoding)
real_cls = rd.GPUBoostingTreeModel

clips = []
for i in range(len(dataset)):
    if dataset[i]["dictionary"]:
        a = dataset[i]["audio"].get_all_samples().data.squeeze()
        clips.append((a, list(dataset[i]["dictionary"])))
    if len(clips) == args.n + 1:
        break
audio_secs = sum(len(a) for a, _ in clips[1:]) / 16000


class TrieShim:
    @classmethod
    def from_config(cls, cfg, tokenizer=None):
        tok = tokenizer if tokenizer is not None else model.tokenizer
        phrases = getattr(cfg, "key_phrases_list", None) or cfg["key_phrases_list"]
        return TrieFusionModel(
            list(phrases), tok, tok.vocab_size, bonus=1.0, schedule="nemo"
        )


def make_cfg(kind, phrases):
    if kind == "greedy":
        return copy.deepcopy(orig_cfg)
    cfg = copy.deepcopy(orig_cfg)
    with open_dict(cfg):
        cfg.strategy = "malsd_batch"
        cfg.beam.beam_size = 4
        cfg.beam.allow_cuda_graphs = False
        if kind != "beam":
            cfg.beam.boosting_tree = {
                "key_phrases_list": phrases,
                "context_score": 1.0,
                "depth_scaling": 2.0,
            }
            cfg.beam.boosting_tree_alpha = 2.0
    return cfg


for kind in ["greedy", "beam", "nemo", "own"]:
    rd.GPUBoostingTreeModel = TrieShim if kind == "own" else real_cls
    setup = decode = 0.0
    for j, (audio, phrases) in enumerate(clips):
        t0 = time.perf_counter()
        model.change_decoding_strategy(make_cfg(kind, phrases))
        t1 = time.perf_counter()
        model.transcribe([audio], verbose=False)
        t2 = time.perf_counter()
        if j == 0:
            continue  # warm-up
        setup += t1 - t0
        decode += t2 - t1
    n = len(clips) - 1
    print(
        f"RESULT {kind:6s} setup {1000 * setup / n:7.1f} ms/clip  decode {1000 * decode / n:7.1f} ms/clip  "
        f"RTF {decode / audio_secs:.3f}"
    )

rd.GPUBoostingTreeModel = real_cls
print(f"RESULT {args.n} dev clips, {audio_secs:.0f} s of audio")
