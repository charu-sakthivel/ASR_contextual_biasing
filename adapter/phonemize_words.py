"""Convert words to IPA phonemes with espeak-ng (en-us), for phonetic fuzzy correction.

Runs in venv-tts (espeak-ng comes from espeakng_loader, installed with Kokoro); ./venv only
reads the resulting JSON. Words are lowercased and stripped of punctuation by the caller;
each word is phonemized on its own (no sentence context). Stress and length marks are removed.
Existing entries in the output file are kept, so it works as a cache.

Usage: venv-tts/bin/python adapter/phonemize_words.py words.txt adapter/data/phonemes_en-us.json
"""

import json
import sys
from pathlib import Path

import espeakng_loader
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper

STRIP = str.maketrans("", "", "ˈˌːˑ‿")


def main(words_file, out_file):
    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    backend = EspeakBackend("en-us", preserve_punctuation=False, with_stress=False)
    out = Path(out_file)
    cache = json.load(open(out)) if out.exists() else {}
    words = sorted({w.strip() for w in open(words_file) if w.strip()} - set(cache))
    if words:
        phones = backend.phonemize(words, strip=True, njobs=1)
        for w, p in zip(words, phones):
            cache[w] = p.replace(" ", "").translate(STRIP)
    json.dump(cache, open(out, "w"), ensure_ascii=False, indent=0, sort_keys=True)
    print(f"{len(words)} new words phonemized; {len(cache)} in {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
