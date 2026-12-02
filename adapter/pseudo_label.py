"""Set training targets for the ordinary-speech sets to base Parakeet's own transcripts.

Corpus references are uppercase without punctuation; Parakeet writes cased,
punctuated text. Training on base-model output keeps that style and anchors the
adapted model to the base model. The corpus reference stays in "ref_text"; the
WER of the pseudo-labels against it is printed as a sanity check. Clips with
an empty transcript are dropped.

Runs in ./venv. Usage: python adapter/pseudo_label.py ami_train libri_train
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # the local NeMo install imports context_biasing

import nemo.collections.asr as nemo_asr  # noqa: E402
from jiwer import wer  # noqa: E402

from context_biasing.text_utils import norm  # noqa: E402

GENERAL = REPO / "adapter" / "data" / "general"


def main(names):
    model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2")
    model.eval()
    for name in names:
        path = GENERAL / name / "manifest.jsonl"
        recs = [json.loads(l) for l in open(path)]
        hyps = model.transcribe([str(GENERAL / name / r["audio_filepath"]) for r in recs],
                                batch_size=8, verbose=False)
        kept = []
        for r, h in zip(recs, hyps):
            r["text"] = h.text.strip()
            if r["text"]:
                kept.append(r)
        with open(path, "w") as f:
            for r in kept:
                f.write(json.dumps(r) + "\n")
        w = wer([norm(r["ref_text"]) for r in kept], [norm(r["text"]) for r in kept])
        print(f"{name}: {len(kept)}/{len(recs)} clips kept, pseudo-label WER vs reference {100 * w:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1:])
