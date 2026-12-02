"""Generate TTS training sentences: generic templates x context names x Kokoro voices.

Runs in venv-tts (not ./venv). Text comes only from adapter/templates.py and the
names in adapter/data/names_<split>.json (see collect_names.py); transcripts are
never used. Audio is clean 16 kHz mono PCM16; phone-quality augmentation is a
later step.

Writes <out>/wav/<id>.wav and <out>/manifest.jsonl (NeMo-style; audio_filepath
is relative to the manifest's folder).

Each name gets --per-name clips, each with a different voice and a different
template (so --per-name <= 11). {name2} slots are filled with another random
name from the same split.

Usage: venv-tts/bin/python adapter/generate_tts.py --split dev --per-name 10 --out adapter/data/tts_dev
"""

import argparse
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from templates import TEMPLATES

warnings.filterwarnings("ignore")

DATA = Path(__file__).parent / "data"
KOKORO_SR, OUT_SR = 24000, 16000

# English Kokoro voices with acceptable quality ratings, balanced by accent and gender.
# First letter = accent (a: American, b: British), second = gender (f/m).
VOICES = [
    "af_heart", "af_bella", "af_nicole", "af_sarah",
    "am_michael", "am_fenrir", "am_puck",
    "bf_emma", "bf_isabella",
    "bm_george", "bm_fable",
]
SPEED_RANGE = (0.9, 1.1)


def build_items(names, per_name, rng):
    """(text, names_used, template_id, voice) items: per_name per name, distinct voices and templates."""
    items = []
    for name in names:
        for tid, voice in zip(rng.sample(range(len(TEMPLATES)), per_name), rng.sample(VOICES, per_name)):
            tpl = TEMPLATES[tid]
            used = [name]
            fill = {"name": name}
            if "{name2}" in tpl:
                fill["name2"] = rng.choice([x for x in names if x != name])
                used.append(fill["name2"])
            items.append((tpl.format(**fill), used, tid, voice))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--per-name", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from kokoro import KPipeline  # slow import; after arg parsing

    rng = random.Random(args.seed)
    names = json.loads((DATA / f"names_{args.split}.json").read_text())
    assert 1 <= args.per_name <= len(VOICES), "--per-name must be between 1 and the number of voices"
    items = build_items(names, args.per_name, rng)
    t0 = time.time()

    pipes = {lang: KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M") for lang in "ab"}
    (args.out / "wav").mkdir(parents=True, exist_ok=True)

    with open(args.out / "manifest.jsonl", "w") as f:
        for i, (text, used, tid, voice) in enumerate(items):
            speed = round(rng.uniform(*SPEED_RANGE), 2)
            chunks = list(pipes[voice[0]](text, voice=voice, speed=speed))
            audio = np.concatenate([c.audio.numpy() for c in chunks])
            audio = resample_poly(audio, OUT_SR, KOKORO_SR).astype(np.float32)
            uid = f"{args.split}_{i:06d}"
            sf.write(args.out / "wav" / f"{uid}.wav", audio, OUT_SR, subtype="PCM_16")
            rec = {
                "audio_filepath": f"wav/{uid}.wav",
                "duration": round(len(audio) / OUT_SR, 3),
                "text": text,
                "names": used,
                "voice": voice,
                "speed": speed,
                "template_id": tid,
                "split": args.split,
                "phonemes": " ".join(c.phonemes for c in chunks),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0 or i + 1 == len(items):
                print(f"{i + 1}/{len(items)}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
