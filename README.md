# Contextual Biasing for Parakeet-TDT: Recognizing Rare Names

Independent project by Charu Netra Sakthivel.

Speech recognizers handle everyday speech well but often get rare names
wrong. On the **contextual-earnings22** benchmark (earnings-call audio, where
each clip comes with a short list of names that may appear in it), NVIDIA's
**Parakeet-TDT-0.6B-v2** writes only about half of the spoken names
correctly. This project studies how to use each clip's name list to fix
that, on a CPU-only laptop (MacBook Air, NeMo 3.0.0, Python 3.11).

## Key findings (772 test clips)

- **Best system: 93.2% name recall and 15.40% WER.** Combining the output
  of my trie + fuzzy correction with the output of a TTS-trained encoder
  adapter reaches 93.2% name recall [91.7, 94.6] and 15.40% WER
  [14.61, 16.20], vs. 89.7% and 17.48% for trie + fuzzy alone: +3.5 points
  recall and −2.07 points WER, both significant. NeMo's boosting in place of
  my trie gives the same result (93.2%). A base-only combination (second
  decode with stronger NeMo boosting) reaches 92.6%, so the recall gain does
  not need the adapter; the adapter's own contribution is the lower WER.
  *Test-time adaptation: the adapter is trained on TTS audio of the test
  clips' name lists (never their audio or transcripts).* Without test-time
  adaptation (adapter trained on dev names only), the same combination with
  my trie reaches 91.6% [89.9, 93.2] recall and 15.36% WER: +1.9 recall and
  −2.12 WER, both significant.
- **A from-scratch trie matches NVIDIA's boosting.** Re-implementing the
  phrase-boosting trie from the TurboBias paper and plugging it into
  Parakeet-TDT's beam search gives name recall 87.8% vs. 87.5% for NeMo's
  built-in tree (difference −0.2 to +0.9 points, 95% CI), at no measurable
  speed cost on CPU. A first version trailed by 2.5 to 5 points; after ruling
  out four other causes, the gap was traced to the reward schedule.
- **A simple fuzzy correction step helps on any recognizer.** On its own it
  raises name recall from 49.0% to 64.8%, and it adds 1.3 to 2.7 points on top
  of boosting (both intervals exclude zero).
- **Most remaining errors are acoustic, not decoding.** 97% of the names still
  missed after boosting + fuzzy correction never appear among the top 16
  candidates of the beam search, so better decoding alone cannot fix them.
- **Exploratory:** a small language model recovered names in 21 of the 29
  clips it changed (4 got worse), lowering WER slightly; it needs a guard
  against putting names in the wrong place.

## Methods

**1. NeMo phrase boosting (baseline method).** NeMo's built-in boosting tree,
used inside TDT beam search (beam size 4, fusion weight alpha = 2.0, chosen on
the dev split).

**2. My trie decoder** (`context_biasing/trie_fusion.py`). The phrase-boosting
idea described in Andrusenko et al., "TurboBias" (arXiv:2508.07014),
re-implemented from scratch in Python with no GPU code. Every name on the
clip's list is split into the model's word pieces and stored in a trie. While
the beam search decodes, each hypothesis tracks its place in the trie: a word
piece that continues a name earns a bonus, and if the match breaks off, the
bonus it earned is taken back. For each clip, the trie is precomputed into two
lookup tables (score change and next state, for every state and word piece),
and it plugs into NeMo's TDT beam search through the same `fusion_models`
interface that NeMo uses for its own tree, so the model and decoder are
otherwise unchanged. It was checked against a plain, one-token-at-a-time
reference trie (`context_biasing/trie.py`): 0 mismatches over 60,000 random
steps.

The reward schedule matters. My first schedule (a smooth power curve in
match depth) trailed NeMo. The final version gives the first word piece of a
name a small reward (1) and each later piece a larger one (2 plus the natural
log of its position: about 2.7 for the second piece, 3.1 for the third),
following the schedule described in the paper; all scores are multiplied by a
fusion weight of 2.0.

**3. Fuzzy correction** (`context_biasing/text_utils.py`). A model-agnostic
step that runs after decoding: a capitalized word within a small edit
distance of a single-word name on the clip's list (1 edit for names of 5
characters or fewer, 2 for longer names) is replaced by that name, for
example "Crip.com" → "Trip.com". Possessives are handled.

**4. Language-model recovery (exploratory)** (`llm_fix.py`). A small local
language model (qwen2.5:3b via Ollama) is given the transcript and the names
that are still missing, and proposes replacements of the form
"misheard words → name". A replacement is applied only if the name comes from
the clip's list, the quoted words (1 to 3) appear exactly in the transcript,
and no correctly written listed name is overwritten.

## Results (full test split, 772 clips)

Name recall counts dictionary names that are spoken in the reference and also
appear in the output. Intervals are 95% bootstrap confidence intervals over
clips (2,000 resamples). All settings were chosen on the 100-clip dev split.

| System | Name recall | WER |
|---|---|---|
| Parakeet-TDT baseline | 49.0% [46.1, 51.9] | 19.61% [18.75, 20.50] |
| + fuzzy correction only | 64.8% [62.0, 67.7] | 18.81% [17.94, 19.72] |
| + NeMo boosting | 87.5% [85.5, 89.4] | 17.57% [16.69, 18.49] |
| + NeMo boosting + fuzzy | 89.4% [87.6, 91.2] | 17.49% [16.60, 18.41] |
| + my trie (first schedule) | 83.6% [81.4, 85.8] | 17.65% [16.78, 18.60] |
| + my trie (final schedule) | 87.8% [85.8, 89.7] | 17.56% [16.69, 18.54] |
| + my trie (final schedule) + fuzzy | 89.7% [87.9, 91.4] | 17.48% [16.60, 18.46] |
| + NeMo boosting + fuzzy, combined with the TTS adapter's output | 93.2% [91.6, 94.6] | 15.42% [14.64, 16.21] |
| **+ my trie + fuzzy, combined with the TTS adapter's output** | **93.2% [91.7, 94.6]** | **15.40% [14.61, 16.20]** |

The biasing pipeline alone gives 89.4% (NeMo boosting + fuzzy) or 89.7% (my
trie + fuzzy). The last two rows are test-time adaptation: their adapter is
trained on TTS audio of the test clips' name lists (never their audio or
transcripts). The combination rule and its controls are described in the
adapter section below; full logs are in [RESULTS.md](RESULTS.md).

**Paired comparisons (95% CI of the difference):**

| Comparison | Name recall | WER |
|---|---|---|
| Fuzzy only vs. baseline | +13.6 to +18.0 points | −0.93 to −0.68 points |
| NeMo boosting vs. baseline | +35.6 to +41.4 points | −2.43 to −1.68 points |
| NeMo + fuzzy vs. NeMo | +1.3 to +2.7 points | −0.12 to −0.04 points |
| My trie (final) vs. NeMo | −0.2 to +0.9 points | −0.15 to +0.20 points |
| My trie (final) + fuzzy vs. NeMo + fuzzy | −0.3 to +0.9 points | −0.15 to +0.19 points |

**Summary.**
- Fuzzy correction improves name recall on its own (49.0% → 64.8%) without
  touching the decoder, and adds a further 1.3 to 2.7 points on top of NeMo's
  boosting. Both intervals exclude zero.
- My trie with the final schedule scored slightly higher than NeMo's boosting
  in this evaluation (87.8% vs. 87.5% recall, 17.56% vs. 17.57% WER), but the
  differences are within the confidence intervals, so the two perform the
  same. With the first schedule, it trailed NeMo by 2.5 to 5 points of recall.
- Stronger boosting alone trades WER for recall: choosing NeMo's fusion weight
  by 5-fold cross-validation on the test clips gives 91.1% recall at +0.32
  points WER, while the adapter combination improves both (+3.8 recall, −2.06
  WER).

### Speed (CPU only, MacBook Air)

Measured on 30 dev clips (450 s of audio), one run, model loaded, first clip
discarded as warm-up. Setup = building the boosting tree or my trie's lookup
tables for each clip.

| Method | Setup (ms/clip) | Decode (ms/clip) | Real-time factor |
|---|---|---|---|
| Greedy decoding | 14.1 | 562.5 | 0.037 |
| Beam search (beam 4), no biasing | 17.2 | 663.8 | 0.044 |
| + NeMo boosting | 15.0 | 656.8 | 0.044 |
| + my trie | 13.9 | 638.3 | 0.043 |

Biasing adds no measurable time over plain beam search; the cost comes from
beam search itself (about 15-18% over greedy). The differences between NeMo's
tree and my trie are within run-to-run noise. NeMo's tree is designed for GPU,
so this is a CPU-only comparison.

### Language-model recovery (exploratory)

Starting from NeMo boosting + fuzzy correction, one run on the test split:

| | Name recall | WER |
|---|---|---|
| Before (NeMo + fuzzy) | 89.4% (1162/1300) | 17.49% |
| After language-model recovery | 91.6% (1191/1300) | 17.42% |
| Paired difference (95% CI) | +1.5 to +3.1 points* | −0.12 to −0.01 points |

The model changed 29 clips. Comparing each clip's word errors before and after
(`check_swaps.py`): **21 improved, 4 got worse, 4 were unchanged.** The 4 that
got worse replaced correct words with a name that was spoken elsewhere in the
clip (for example, "flavored" → "Qinfeng").

*The recall metric checks only that a name appears somewhere in the clip, not
at the right position, so it counts those 4 as hits; the recall gain is an
upper bound. WER does check positions, and its improvement is small but its
interval excludes zero. A guard against misplaced names (for example,
requiring the replaced words to resemble the name) is the next step and has
not been tested.

## Analysis: why do names still get missed?

On the test split, the first version of my trie (without fuzzy correction)
missed 213 spoken names; 149 of them were also missed by NeMo's boosting, so
most remaining errors are not caused by the trie.

| Type of miss (213 names) | Share |
|---|---|
| No trace of the name in the output | 46% |
| Near-miss (spelling variant) | 25% |
| Multi-word or punctuated name* | 16% |
| Start right, end wrong | 7% |
| Start wrong, end right | 6% |

*Partly an artifact of my text normalizer, which treats "." as a separator.
Categories come from simple text-similarity rules, so treat them as
approximate. This analysis was run before the final schedule; the shares may
differ for the final system.

### How many remaining misses could a decoder fix?

For every spoken name still missed after NeMo boosting + fuzzy correction
(138 names in 121 test clips), I re-decoded the clip with an unbiased beam
search (beam 16; 7 to 16 candidates returned per clip, 12.8 on average) and
checked whether the name appeared in any of them. **134 of 138 (97.1%)
appeared in none**; only 4 (2.9%) did. Almost all remaining errors are names
the acoustic model does not propose within this beam, so rescoring its
candidates cannot recover them. (A wider beam or a different decoder might
still find some, so this is a limit of the beam, not proof that a name is
unrecoverable.)

**Explanations tested for the gap between my first trie and NeMo:**
- Matching from the middle of a name: not supported (only 6% of misses had a
  wrong start and correct end).
- Name length: the gap was similar for names of 2 to 6+ word pieces.
- Fallback after a broken match (Aho-Corasick fail arcs): the lookup tables
  were identical for 0 of 100 dev clips' name lists, so results did not change.
- NeMo's blank-token weighting: zero-bonus controls showed that the weighting
  alone does not improve recall or WER, and running my trie with NeMo's fusion
  weight gave the same test result (recall 83.7%, WER 17.63%).
- **Cause found:** the reward schedule. Switching to the schedule described in
  the TurboBias paper closed the gap.

**Other ideas tested, with no measurable effect:**
- Phonetic (Metaphone) correction on top of fuzzy correction: no change in
  recall or WER on the test split.
- NeMo's word-piece variant option (`use_bpe_dropout`, 5 variants): recall
  +0.3 points (CI −0.3 to +1.0), WER +0.05 points (CI −0.06 to +0.17); recall
  also varied by 2 names across identical dev runs.
- Names that are prefixes of other names: affects only 4 of 1,300 spoken
  names, so it was not pursued.

## Caveats

- My trie was run on the test split in three configurations, in this order,
  each after dev results: first schedule with fusion weight 1.0; first
  schedule with fusion weight 2.0; final schedule with fusion weight 2.0. The
  last one's settings were fixed on dev before its single test run. My trie had
  more settings tried on dev (about 20) than NeMo's fusion weight (4).
- The fuzzy rule's thresholds were fixed before evaluation, but its possessive
  handling was added after seeing an error in test clip 55. Its effect is small
  and holds up on the dev split, which was not used to design it: without it,
  recall is 125/168 vs. 127/168 on dev (fuzzy alone) and 1161/1300 vs.
  1162/1300 on test (NeMo + fuzzy). The largest effect is on fuzzy alone on
  test (830 vs. 842 of 1300), where recall still rises from 49.0% to 63.8%
  without it. A bug with possessive dictionary entries was fixed before the
  final numbers were computed. On fuzzy correction alone, 219 of 225 swaps put a name that
  appears in the clip's reference; this checks presence, not position.
- The language-model prompt was adjusted once after a dev run, to require
  names copied exactly from the list. The test split was then run once.
- Fuzzy correction only handles single-word names.
- Results are from one dataset and one ASR model.

## Files

- `context_biasing/trie.py`: plain, one-token-at-a-time reference trie.
- `context_biasing/trie_fusion.py`: table-based trie used inside the beam search.
- `context_biasing/text_utils.py`: text normalization and fuzzy correction.
- `evaluate.py`: baseline and NeMo boosting (dev sweep or one test run).
- `evaluate_own.py`, `evaluate_own_test.py`, `evaluate_alpha_dev.py`,
  `evaluate_alpha_test.py`, `evaluate_sched_dev.py`, `evaluate_sched_test.py`:
  my trie on dev and test.
- `oracle_nbest.py`: checks whether missed names appear in the beam's top
  candidates.
- `latency.py`: decoding time per clip on CPU.
- `possessive_ablation.py`: fuzzy correction with and without possessive
  handling.
- `bootstrap.py`, `bootstrap_compare.py`, `recompute_final.py`: confidence
  intervals and paired comparisons.
- `llm_fix.py`, `check_swaps.py`: language-model recovery and the per-clip
  check of its swaps.
- Analysis and negative-result scripts: `failure_analysis.py`,
  `failure_by_length.py`, `check_fallback.py`, `check_prefix_overlap.py`,
  `phonetic_dev.py`, `phonetic_test.py`, `bpe_dev.py`, `evaluate_bpe_test.py`,
  `fuzzy_alone_test.py`.

## Reproducing

Prediction files (`preds_*.json`) are not in the repository. Generate them
first; the other scripts read them.

```
python evaluate.py --split dev                 # tunes alpha on dev
python evaluate.py --split test --alphas 2.0   # writes preds_test.json
python evaluate_sched_test.py                  # my trie, final schedule
python recompute_final.py                      # final tables and intervals
python llm_fix.py --split test --model qwen2.5:3b --bootstrap   # needs Ollama
```

CPU only. A full test-split pass takes roughly 20 to 30 minutes on a MacBook Air.

## TTS-trained encoder adapter (work in progress, `adapter/`)

**Summary.** The adapter does not make the model hear the missed names: on its
own it adds no name recall beyond boosting + fuzzy correction. Combining its
output with the base system's does raise recall (89.4% → 93.2%). But a second
decode from the base model alone, combined the same way, gets 92.6%, which is
not distinguishable from that. So the recall gain does not need the adapter.
What the adapter does add is lower WER (about 2 points), and that gain comes
from non-name words. It most likely reflects adaptation to earnings-call audio
rather than name learning.

### Setup

A small adapter (1.6M parameters, 0.26% of the model) is trained in Parakeet's
encoder, with the base model frozen. The training audio is synthetic speech
(Kokoro TTS, 11 voices, phone-quality augmentation) of the clips' name lists
in generic earnings-call sentences, mixed with ordinary speech (AMI,
LibriSpeech). Settings were chosen on dev (5 runs). Each test configuration
was run once. Every run, its GPU time and the rules fixed before each test run
are logged in [RESULTS.md](RESULTS.md).

**Test-time adaptation.** The main test model is trained on the test clips'
name lists (never their audio or transcripts). This is adaptation to a known
list of names, the same information NeMo boosting uses, and results must be
read that way. A second model, trained on dev-split names only, is evaluated on
test separately for the 651 spoken names it never saw and the 23 names shared
with dev.

### Adapter results (test split: 772 clips, 1,300 spoken names)

95% bootstrap CIs. Differences are paired, against the base model at the same
level.

| System | Name recall | WER |
|---|---|---|
| Base + boosting + fuzzy | 89.4% [87.6, 91.2] | 17.49% [16.60, 18.41] |
| Test-name adapter (no boosting) | 56.0% (+7.0 [+4.9, +9.3] vs. base) | 17.53% (−2.09 [−2.66, −1.54]) |
| Test-name adapter + boosting + fuzzy | 89.2% (−0.2 [−1.8, +1.4]) | 15.67% (−1.82 [−2.43, −1.26]) |
| Dev-name adapter + boosting + fuzzy, 651 unseen names | 86.4% (−3.0 [−4.5, −1.6]) | |
| Dev-name adapter + boosting + fuzzy, 23 shared names (54 occurrences) | 90.7% (+1.9 [−3.9, +8.7]) | |

- **No recall gain on top of boosting + fuzzy.** Without boosting, the
  test-name adapter adds 7 points (on dev, the matching model added 20). With
  boosting + fuzzy, it adds nothing.
- **No transfer to unseen names.** The dev-name adapter lowers recall on names
  it never saw, by 3.0 points with boosting + fuzzy.
- **Remaining misses are still acoustic.** Of the names still missed after
  boosting + fuzzy, 139 of 141 (98.6%) appear in none of the 16 beam
  candidates, vs. 134 of 138 (97.1%) for the base model. The adapter fixes 50
  of the base system's misses but misses 53 names the base system found: it
  changes which names are missed, not how many.
- **The WER gain comes from non-name words.** With boosting + fuzzy on, the
  test-name adapter removes 495 word errors: non-name words −397,
  insertions −99, name words +1. The dev-name adapter, which saw none of the
  test names, lowers WER by about as much (−1.87 points). The same pattern
  showed on dev. Adaptation to earnings-call / phone-quality audio is the
  likely cause. This has not been tested directly; a control trained without
  names is planned but not run.
- **General speech:** AMI and LibriSpeech test WER stay within the limits set
  before training (test-name model: AMI 10.64% vs. 10.62% base, LibriSpeech
  2.18% vs. 1.90%).

### Combining two decodes

The base and adapter systems miss largely different names (only 88 of their
138 and 141 misses are shared). If the better system could be picked for each
name, recall would be 93.2%. A rule that uses only the two outputs and the
clip's name list (never the reference) does this. It starts from one output,
and wherever the two disagree, takes the other's words if that adds a listed
name and removes none. As a control, the same rule was applied with a second
decode from the base model alone (NeMo boosting at alpha 3.0, chosen on dev
from 1.0, 3.0 and 4.0) in place of the adapter.

| System (test) | Name recall | WER |
|---|---|---|
| Base + boosting + fuzzy (alpha 2.0) | 89.4% [87.6, 91.2] | 17.49% [16.60, 18.41] |
| Base + boosting + fuzzy, alpha 3.0 alone | 92.5% [90.8, 94.1] | 17.73% [16.86, 18.67] |
| Combination: base + base at alpha 3.0 | 92.6% [91.0, 94.2] | 17.73% [16.85, 18.66] |
| Combination: base + test-name adapter | 93.2% [91.6, 94.6] | 15.42% [14.64, 16.21] |
| Combination: base + dev-name adapter (no test-time adaptation) | 91.2% [89.5, 92.8] | 15.38% [14.59, 16.21] |
| Combination with my trie in place of NeMo boosting: base + test-name adapter | 93.2% [91.7, 94.6] | 15.40% [14.61, 16.20] |
| Combination with my trie in place of NeMo boosting: base + dev-name adapter (no test-time adaptation) | 91.6% [89.9, 93.2] | 15.36% [14.56, 16.18] |

| Paired comparison (test) | Recall | WER |
|---|---|---|
| Adapter combination − base + boosting + fuzzy | +3.8 [+2.7, +4.9] | −2.06 [−2.67, −1.52] |
| Base-only combination − base + boosting + fuzzy | +3.2 [+2.2, +4.3] | +0.24 [−0.06, +0.53] |
| Base-only combination − adapter combination | −0.5 [−1.7, +0.6] | +2.30 [+1.73, +2.90] |

- **The adapter is not needed for the recall gain.** The base-only combination
  is within 0.5 points of the adapter combination, and the difference is not
  significant. The adapter combination's advantage is its WER, which comes from
  the adapter's non-name WER gain above.
- **Most of the base-only gain is just stronger boosting.** Alpha 3.0 alone
  reaches 92.5% on test, vs. 89.4% at the earlier project's alpha 2.0, with no
  more false names. On the 100-clip dev split, alpha 3.0 alone was no better
  than 2.0 (160/168 both), which is why 2.0 was chosen. This suggests the dev
  split was too small to tune alpha well. It is an observation on test, and the
  earlier project's settings were not re-tuned on it.
- **False names do not increase.** Listed names that appear in an output but
  are not spoken: 8 for the base system and 8 for each combination.

Caveats:
- Dev could not separate the combination rules. All three reached the dev
  upper bound, and the chosen rule won an exact tie by a tie-break added after
  seeing dev (logged before the test run). A whole-clip variant gives nearly
  the same test result (93.1%, WER 15.56%).
- A combination decodes each clip twice.
- Name recall checks that a name appears in the output, not its position.
  Spot checks show the swapped words land in the right place.
- One seed per configuration; one adapter type (a linear bottleneck adapter,
  not LoRA); synthetic training voices only.

## References

- A. Andrusenko, V. Bataev, L. Grigoryan, V. Lavrukhin, B. Ginsburg.
  "TurboBias: Universal ASR Context-Biasing powered by GPU-accelerated
  Phrase-Boosting Tree." arXiv:2508.07014, 2025.
- H. Xu, F. Jia, S. Majumdar, H. Huang, S. Watanabe, B. Ginsburg. "Efficient
  Sequence Transduction by Jointly Predicting Tokens and Durations." ICML 2023
  (arXiv:2304.06795).
- NVIDIA NeMo toolkit: https://github.com/NVIDIA/NeMo
- Model: `nvidia/parakeet-tdt-0.6b-v2`
- Dataset: `argmaxinc/contextual-earnings22`

## Data sources and licenses (TTS adapter work, `adapter/`)

The adapter experiments train on synthetic speech plus a small amount of
ordinary speech. Third-party data and models used:

- **AMI Meeting Corpus** (individual headset mics, via `edinburghcstr/ami` on
  Hugging Face). License: Creative Commons Attribution 4.0 International
  (CC BY 4.0). Credit: the AMI Consortium; J. Carletta et al., "The AMI
  Meeting Corpus: A Pre-announcement," Machine Learning for Multimodal
  Interaction (MLMI), 2005. About 2 hours of the train split are mixed into
  adapter training; about 300 clips of the test split are used only to check
  that general speech recognition does not get worse.
- **LibriSpeech** (via `openslr/librispeech_asr` on Hugging Face). License:
  CC BY 4.0. Credit: V. Panayotov, G. Chen, D. Povey, S. Khudanpur,
  "Librispeech: an ASR corpus based on public domain audio books," ICASSP
  2015. About 1 hour of `train.clean.100` is mixed into adapter training;
  about 300 clips of `test.clean` are used only for evaluation.
- **Kokoro-82M** TTS model (`hexgrad/Kokoro-82M`), Apache License 2.0, used to
  synthesize the training sentences. Sentence text comes only from the
  dataset's name lists and generic templates written for this project; no
  reference transcripts are used.

For the AMI and LibriSpeech training clips, the training targets are base
Parakeet's own transcripts, not the corpus transcripts (which are uppercase
and unpunctuated); the corpus transcripts are used for evaluation. Both
corpora (or similar ones) may be part of Parakeet's original training data;
evaluation uses their test splits only.
