"""Download a small amount of ordinary (non-TTS) English speech.

Sources (both CC BY 4.0, see README.md for credits):
  - AMI meeting corpus, individual headset mics (edinburghcstr/ami, config ihm)
  - LibriSpeech (openslr/librispeech_asr)

Training sets (mixed into adapter training, about 2 h AMI + 1 h LibriSpeech) are
sampled at random from several parquet shards for speaker variety. Test sets
(about 300 clips each, never trained on) come from the official test splits.
Only clips of 2 to 20 s are kept. The raw parquet shards are deleted afterwards.

Writes adapter/data/general/<set>/wav/*.wav and <set>/manifest.jsonl with the
corpus reference text in "ref_text". Training targets are added later by
pseudo_label.py (base Parakeet's own transcripts).

Runs in ./venv. Usage: python adapter/download_general.py
"""

import io
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

OUT = Path(__file__).parent / "data" / "general"
RAW = OUT / "_raw"
SR = 16000
MIN_S, MAX_S = 2.0, 20.0

SETS = {
    # name: (repo, shard paths, budget)
    "ami_train": ("edinburghcstr/ami",
                  [f"ihm/train-{i:05d}-of-00042.parquet" for i in (0, 14, 28, 41)],
                  {"hours": 2.0}),
    "libri_train": ("openslr/librispeech_asr",
                    [f"all/train.clean.100/{i:04d}.parquet" for i in (0, 7)],
                    {"hours": 1.0}),
    "ami_test": ("edinburghcstr/ami",
                 [f"ihm/test-{i:05d}-of-00004.parquet" for i in (0, 2)],
                 {"clips": 300}),
    "libri_test": ("openslr/librispeech_asr", ["all/test.clean/0000.parquet"], {"clips": 300}),
}


def rows(repo, path):
    local = hf_hub_download(repo, path, repo_type="dataset", local_dir=RAW)
    cols = ["audio", "text"] + (["speaker_id", "meeting_id"] if "ami" in repo else ["speaker_id", "id"])
    t = pq.read_table(local, columns=cols).to_pylist()
    for r in t:
        r["_shard"] = path
    return t


def decode(audio):
    arr, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(1)
    assert sr == SR, f"unexpected sample rate {sr}"
    return arr


def build(name, repo, shards, budget, rng):
    pool = [r for s in shards for r in rows(repo, s)]
    rng.shuffle(pool)
    d = OUT / name
    (d / "wav").mkdir(parents=True, exist_ok=True)
    total, n = 0.0, 0
    with open(d / "manifest.jsonl", "w") as f:
        for r in pool:
            if "hours" in budget and total >= budget["hours"] * 3600:
                break
            if "clips" in budget and n >= budget["clips"]:
                break
            text = (r["text"] or "").strip()
            if not text:
                continue
            audio = decode(r["audio"])
            dur = len(audio) / SR
            if not MIN_S <= dur <= MAX_S:
                continue
            uid = f"{name}_{n:05d}"
            sf.write(d / "wav" / f"{uid}.wav", audio, SR, subtype="PCM_16")
            f.write(json.dumps({
                "audio_filepath": f"wav/{uid}.wav",
                "duration": round(dur, 3),
                "ref_text": text,
                "speaker": str(r["speaker_id"]),
                "source": repo,
                "group": str(r.get("meeting_id") or r.get("id", "").rsplit("-", 1)[0]),
                "shard": r["_shard"],
            }) + "\n")
            total += dur
            n += 1
    speakers = len({json.loads(l)["speaker"] for l in open(d / "manifest.jsonl")})
    print(f"{name}: {n} clips, {total / 3600:.2f} h, {speakers} speakers")


if __name__ == "__main__":
    rng = random.Random(0)
    for name, (repo, shards, budget) in SETS.items():
        build(name, repo, shards, budget, rng)
    shutil.rmtree(RAW, ignore_errors=True)
