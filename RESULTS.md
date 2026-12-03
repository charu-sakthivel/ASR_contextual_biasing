# Results log: TTS-trained encoder adapter

Every run is logged here, including its GPU time. Test-split configurations are
run once each; each test run gets its own row, whatever its outcome.

Metrics: name recall = dictionary names spoken in the reference that also
appear in the output (`present()` in `context_biasing/text_utils.py`); WER on
`norm()`-normalised text. AMI and LibriSpeech test WER compare against the
corpus transcripts.

## Base model, greedy decoding (reference for the selection thresholds)

| Setting | Dev name recall | Dev WER | AMI test WER | LibriSpeech test WER |
|---|---|---|---|---|
| Base, Mac CPU (earlier project, `preds_dev.json`) | 91/168 (54.2%) | 19.19% | not run | not run |
| Base, Kaggle T4 (timing run, 2026-12-01) | 91/168 (54.2%) | 19.19% | 10.62% | 1.90% |

Kaggle and Mac base outputs agree on dev. Thresholds from the Kaggle row:
AMI test WER ≤ 11.12%, LibriSpeech test WER ≤ 2.40%, dev WER ≤ 19.19%.

Selection rule for dev runs, fixed before the grid: highest dev name recall
(greedy), subject to AMI and LibriSpeech test WER each no more than 0.5 points
(absolute) above the Kaggle base row, and dev WER not above it. Ties go to the
earlier epoch. The test-name model then uses exactly the chosen number of
epochs and all other settings unchanged.

## Run log

| Date | Run | Data | Settings | GPU | Train time | Session time | Outcome |
|---|---|---|---|---|---|---|---|
| 2026-12-01 | timing | dev-name TTS + AMI/LibriSpeech | lr 1e-3, TTS share 0.5, aug on, SpecAugment on, dim 32, 200 steps (3.6 epochs) | Kaggle T4 | 4.3 min | 22.5 min | 98x real time, peak GPU memory 4.9 GB, mean loss per epoch 0.243, 0.198, 0.204, 0.187; not evaluated (timing only) |
| 2026-12-01 | A: lin_dev_lr0.001_share0.5_aug1_dim32_s0 | dev-name TTS + AMI/LibriSpeech | lr 1e-3, TTS share 0.5, aug on, SpecAugment on, dim 32, 10 epochs (55 steps each) | Kaggle T4 | 10.8 min | 20.7 min | Best epoch 9: dev recall 125/168 (74.4%), dev WER 17.05%, AMI 10.33%, LibriSpeech 1.98%. Epochs 1-3 fail the AMI threshold (11.22, 11.13, 11.31%); epochs 4-10 pass all. Per-epoch dev recall: 103, 112, 109, 113, 112, 114, 117, 121, 125, 118 /168 |
| 2026-12-01 | B: lin_dev_lr0.001_share0.7_aug1_dim32_s0 | dev-name TTS + AMI/LibriSpeech | lr 1e-3, TTS share 0.7, aug on, SpecAugment on, dim 32, 10 epochs (~39 steps each) | Kaggle T4 | 7.5 min | 17.4 min | Best epoch 10: dev recall 120/168 (71.4%), dev WER 17.42%, AMI 10.64%, LibriSpeech 1.98%. Epoch 1 fails the AMI threshold (11.38%); epochs 2-10 pass all. Per-epoch dev recall: 104, 102, 108, 114, 119, 118, 117, 115, 119, 120 /168 |
| 2026-12-01 | C: lin_dev_lr0.0003_share0.5_aug1_dim32_s0 | dev-name TTS + AMI/LibriSpeech | lr 3e-4, TTS share 0.5, aug on, SpecAugment on, dim 32, 10 epochs (55 steps each) | Kaggle T4 | 11.0 min | 20.9 min | Best epoch 8: dev recall 119/168 (70.8%), dev WER 17.36%, AMI 10.57%, LibriSpeech 2.09%. Epoch 1 fails the AMI threshold (11.42%); epochs 2-10 pass all. Per-epoch dev recall: 97, 106, 108, 109, 112, 112, 114, 119, 111, 112 /168 |
| 2026-12-01 | D: lin_dev_lr0.0003_share0.7_aug1_dim32_s0 | dev-name TTS + AMI/LibriSpeech | lr 3e-4, TTS share 0.7, aug on, SpecAugment on, dim 32, 10 epochs (~39 steps each) | Kaggle T4 | 7.7 min | 17.7 min | Best epoch 10: dev recall 120/168 (71.4%), dev WER 17.56%, AMI 11.06%, LibriSpeech 1.87%. Epoch 1 fails the AMI threshold (11.55%); epochs 2-10 pass all. Per-epoch dev recall: 99, 103, 106, 109, 117, 116, 115, 118, 115, 120 /168 |
| 2026-12-01 | A again (unintended rerun): lin_dev_lr0.001_share0.5_aug1_dim32_s0 | same as A | same as A | Kaggle T4 | 11.0 min | 20.9 min | Meant to be run E, but cell 2 contained a second `AUG = True` line that overrode `AUG = False`, so A's settings ran again and overwrote A's output folder. Identical to run A at every epoch (dev recall, dev WER, AMI, LibriSpeech, loss), with different timings (11.0 vs 10.8 min): training is reproducible with a fixed seed. |
| 2026-12-02 | E: lin_dev_lr0.001_share0.5_aug0_dim32_s0 | dev-name TTS + AMI/LibriSpeech | as A, but phone-quality augmentation off; 10 epochs (55 steps each) | Kaggle T4 | 10.7 min | 24.1 min (incl. an interruption during epoch 10's evaluation, which was then completed in the same session) | Best epoch 9: dev recall 117/168 (69.6%), dev WER 17.62%, AMI 10.66%, LibriSpeech 1.98%. All epochs pass all thresholds. Per-epoch dev recall: 106, 111, 110, 108, 110, 112, 113, 107, 117, 116 /168 |

## Selection (dev grid A-E, rule above)

Chosen: **run A, epoch 9** (lr 1e-3, TTS share 0.5, phone-quality augmentation on,
SpecAugment on, adapter dim 32): dev recall 125/168 (74.4%) vs base 91/168
(54.2%); dev WER 17.05% vs 19.19%; AMI 10.33% vs 10.62%; LibriSpeech 1.98% vs
1.90%. All five runs improved dev recall by 26 to 34 names at their best epoch.
Differences between settings (at most 8 names) are about the size of the
epoch-to-epoch variation within a run, so the choice among them is weakly
determined; the best-of-50-checkpoints dev number is optimistic. A vs E
(augmentation on vs off): A higher at 8 of 10 epochs, mean 114.4 vs 111.0
names; one seed each, so not claimed as a finding.

The test-name model uses exactly these settings with 9 epochs.

## Test-name model (training run)

| Date | Run | Data | Settings | GPU | Train time | Session time | Outcome |
|---|---|---|---|---|---|---|---|
| 2026-12-02 | lin_test_lr0.001_share0.5_aug1_dim32_s0 (Kaggle Version 1, Save & Run All) | test-name TTS (6,880 clips, 6.79 h) + AMI/LibriSpeech | as run A: lr 1e-3, TTS share 0.5, aug on, SpecAugment on, dim 32, seed 0; 9 epochs (395 steps each, fixed in advance from the dev selection) | Kaggle T4 | 72.6 min | 85.5 min | Epoch 9 (the only checkpoint used): AMI 10.64% (limit 11.12%), LibriSpeech 2.18% (limit 2.40%), dev WER 18.79% (limit 19.19%): passes all three. Dev recall 89/168 (53.0%) vs base 91/168; this model was not trained on dev names (apart from the 23 shared with test), so dev recall is not its target. Other epochs, for the record only: epoch 3 would fail AMI (11.18%), epoch 6 would fail LibriSpeech (2.46%). Per-epoch dev recall: 92, 93, 97, 93, 95, 95, 90, 87, 89 /168 |

Notes: `log.json` holds epoch 9 twice, with identical values, and the output
folder has an extra `dev_preds_epoch10.json`. This is probably the manual
evaluation cell added to the Kaggle notebook during run E, which ran again at
the end; it does not affect the checkpoint. Safari unpacked the downloaded
`adapter_epoch9.pt`, since a .pt file is a zip archive. It was repacked from
the unpacked files with torch's own archive writer. It loads into the model
with all 96 adapter tensors matched (1,622,016 parameters, all finite,
different from run A's) and decodes normally.

## Dev evaluation, full pipeline (Mac CPU, `adapter/evaluate_adapter.py`)

2026-12-02. Adapter: run A, epoch 9 (trained on dev-name TTS, so this is
test-time adaptation on dev). Same pipeline as the earlier project: greedy;
beam 4 + NeMo boosting (alpha 2.0) with the clip's name list; fuzzy correction
(`text_utils.fuzzy_fix`). 100 clips, 168 spoken names. 95% bootstrap intervals
over clips (2,000 resamples). Run time 4.4 min (CPU).

Checks: the re-run base model is identical to the saved `preds_dev.json` on all
100 clips (greedy, boosted, boosted + fuzzy). The adapter's greedy output on
the Mac gives the same 125/168 as on Kaggle.

| System | Name recall | WER |
|---|---|---|
| Base | 91/168 = 54.2% [45.6, 63.4] | 19.19% [17.09, 21.16] |
| Base + fuzzy | 127/168 = 75.6% [68.9, 82.2] | 18.19% [16.14, 20.20] |
| Base + boost | 156/168 = 92.9% [88.8, 96.9] | 17.13% [15.10, 19.22] |
| Base + boost + fuzzy | 160/168 = 95.2% [91.4, 98.7] | 17.08% [15.03, 19.18] |
| Adapter | 125/168 = 74.4% [66.7, 81.8] | 17.05% [15.21, 19.06] |
| Adapter + fuzzy | 143/168 = 85.1% [79.5, 90.5] | 16.56% [14.72, 18.56] |
| Adapter + boost | 160/168 = 95.2% [91.9, 98.2] | 16.30% [14.47, 18.25] |
| Adapter + boost + fuzzy | 163/168 = 97.0% [94.5, 99.4] | 16.28% [14.45, 18.27] |

Paired differences (percentage points, 95% CI):

| Comparison | Recall | WER |
|---|---|---|
| Adapter − base | +20.2 [+13.5, +27.0] | −2.14 [−3.66, −0.90] |
| Adapter + fuzzy − base + fuzzy | +9.5 [+5.0, +14.1] | −1.63 [−3.04, −0.49] |
| Adapter + boost − base + boost | +2.4 [−0.6, +5.9] | −0.83 [−1.83, +0.14] |
| Adapter + boost + fuzzy − base + boost + fuzzy | +1.8 [−1.1, +4.9] | −0.80 [−1.79, +0.17] |
| Adapter − base + boost + fuzzy | −20.8 [−28.7, −13.1] | −0.03 [−1.17, +1.06] |

Reading: without boosting, the adapter clearly helps on dev (greedy: 34 names
fixed, 0 broken). On top of boosting + fuzzy correction, the gain (+1.8 points
recall, −0.80 WER) is not distinguishable from zero on dev: base + boost +
fuzzy already finds 160 of 168 names, leaving 8 misses. Of those, the adapter
system recovers 4 (Citi, Yoon, Young, Zulhelfi) and loses 1 (Ririek); 4 are
missed by both (George, Hyoung-il, SA Druggists, Zen). The adapter alone does
not reach boosting + fuzzy on recall (−20.8 points) but matches its WER. The
dev numbers are selected (best of 50 checkpoints) and therefore optimistic.

## Test evaluation, full pipeline (Mac CPU, run once)

2026-12-02. `adapter/evaluate_adapter.py --split test --adapter lintest_ep9=… --adapter linA_ep9=… --known-names adapter/data/names_dev.json --tag test_final`.
Run time 48.5 min (CPU). Output: `adapter/data/runs/eval_test_test_final.json`. Same pipeline and
metrics as the dev evaluation. 772 clips; 1,300 spoken name occurrences (674 distinct names).

Adapters: **test-name** = `lin_test_…` epoch 9, trained on TTS of the test name lists, so this
is test-time adaptation to a known list (never test audio or transcripts). **Run A** = `lin_dev_…`
epoch 9, trained on dev names only. Of the test spoken names, 23 distinct (54 occurrences) are
also in the dev lists ("shared"), and 651 distinct (1,246 occurrences) are not ("unseen"). 665
test-list names are not in the dev lists, and 651 of them are spoken in the references.

Check: the re-run base is identical to the saved `preds_test.json` on all 772 clips (greedy
and boosted).

| System | Name recall | WER |
|---|---|---|
| Base | 637/1300 = 49.0% [46.1, 51.9] | 19.61% [18.75, 20.50] |
| Base + fuzzy | 842/1300 = 64.8% [62.0, 67.7] | 18.81% [17.94, 19.72] |
| Base + boost | 1137/1300 = 87.5% [85.5, 89.4] | 17.57% [16.69, 18.49] |
| Base + boost + fuzzy | 1162/1300 = 89.4% [87.6, 91.2] | 17.49% [16.60, 18.41] |
| Test-name adapter | 728/1300 = 56.0% [52.9, 58.8] | 17.53% [16.73, 18.32] |
| Test-name adapter + fuzzy | 882/1300 = 67.8% [65.1, 70.5] | 16.98% [16.18, 17.77] |
| Test-name adapter + boost | 1130/1300 = 86.9% [84.7, 88.9] | 15.75% [14.97, 16.54] |
| Test-name adapter + boost + fuzzy | 1159/1300 = 89.2% [87.3, 91.0] | 15.67% [14.88, 16.46] |
| Run A | 608/1300 = 46.8% [43.9, 49.6] | 18.05% [17.26, 18.85] |
| Run A + fuzzy | 822/1300 = 63.2% [60.5, 66.0] | 17.23% [16.42, 18.03] |
| Run A + boost | 1081/1300 = 83.2% [80.8, 85.3] | 15.79% [15.00, 16.62] |
| Run A + boost + fuzzy | 1125/1300 = 86.5% [84.4, 88.5] | 15.62% [14.82, 16.45] |

Paired differences, all names (percentage points, 95% CI):

| Comparison | Recall | WER |
|---|---|---|
| Test-name − base | +7.0 [+4.9, +9.3] | −2.09 [−2.66, −1.54] |
| Test-name + fuzzy − base + fuzzy | +3.1 [+1.0, +5.3] | −1.84 [−2.42, −1.28] |
| Test-name + boost − base + boost | −0.5 [−2.2, +1.1] | −1.82 [−2.43, −1.27] |
| Test-name + boost + fuzzy − base + boost + fuzzy | −0.2 [−1.8, +1.4] | −1.82 [−2.43, −1.26] |
| Test-name − base + boost + fuzzy | −33.4 [−36.4, −30.4] | +0.04 [−0.59, +0.66] |
| Run A − base | −2.2 [−3.9, −0.4] | −1.56 [−2.07, −1.11] |
| Run A + fuzzy − base + fuzzy | −1.5 [−3.4, +0.5] | −1.58 [−2.10, −1.13] |
| Run A + boost − base + boost | −4.3 [−5.9, −2.8] | −1.78 [−2.33, −1.30] |
| Run A + boost + fuzzy − base + boost + fuzzy | −2.8 [−4.3, −1.4] | −1.87 [−2.43, −1.39] |
| Run A − base + boost + fuzzy | −42.6 [−45.5, −39.7] | +0.57 [−0.01, +1.09] |
| Test-name − run A | +9.2 [+6.9, +11.5] | −0.53 [−0.91, −0.13] |
| Test-name + boost + fuzzy − run A + boost + fuzzy | +2.6 [+1.0, +4.2] | +0.05 [−0.36, +0.44] |

Name recall by subset (paired difference vs the base system at the same level, 95% CI):

| System | Unseen by run A (1,246) | vs base | Shared with dev (54) | vs base |
|---|---|---|---|---|
| Base | 614 (49.3%) | | 23 (42.6%) | |
| Base + boost + fuzzy | 1114 (89.4%) | | 48 (88.9%) | |
| Run A | 573 (46.0%) | −3.3 [−4.9, −1.5] | 35 (64.8%) | +22.2 [+10.3, +34.5] |
| Run A + fuzzy | 784 (62.9%) | −2.3 [−4.2, −0.3] | 38 (70.4%) | +16.7 [+4.1, +30.2] |
| Run A + boost | 1033 (82.9%) | −4.7 [−6.3, −3.0] | 48 (88.9%) | +3.7 [+0.0, +9.6] |
| Run A + boost + fuzzy | 1076 (86.4%) | −3.0 [−4.5, −1.6] | 49 (90.7%) | +1.9 [−3.9, +8.7] |
| Test-name adapter | 701 (56.3%) | +7.0 [+4.9, +9.3] | 27 (50.0%) | +7.4 [−3.5, +20.3] |
| Test-name adapter + boost + fuzzy | 1113 (89.3%) | −0.1 [−1.7, +1.6] | 46 (85.2%) | −3.7 [−11.5, +2.8] |

Reading:
- **Test-name adapter.** Without boosting, it raises recall by 7.0 points, much less than
  run A's +20.2 on dev. On top of boosting + fuzzy, recall does not change (−0.2 [−1.8, +1.4]).
  It cuts WER by 1.8 points at every level, but this is not driven by names: recall with
  boosting + fuzzy is unchanged.
- **Run A on unseen names.** Recall gets worse at every level. With boosting + fuzzy it is −3.0
  [−4.5, −1.6], and with boosting alone −4.7. On the 23 shared names, run A helps greedy
  (+22.2) but not after boosting + fuzzy (+1.9 [−3.9, +8.7], 54 occurrences). The adapter
  does not generalise to names it was not trained on and hurts them slightly.
- **WER.** Both adapters lower test WER by about the same amount (−1.6 to −2.1 points),
  including run A, which saw none of the test names. That supports the WER gain coming mainly
  from adapting to earnings-call / phone audio rather than from name learning.

## Test: oracle n-best check with the test-name adapter (Mac CPU, run once)

2026-12-02. `adapter/oracle_nbest_adapter.py --eval adapter/data/runs/eval_test_test_final.json --adapter lintest_ep9=…`.
Beam 16, no boosting, `return_best_hypothesis=False`; a name counts as proposed if it appears
in any candidate (7 to 16 per clip, 12.6 on average). Run time 1.9 min. Output:
`adapter/data/runs/oracle_nbest_test_beam16_lintest_ep9.json`.

| | Names missed after boost + fuzzy | In no beam-16 candidate |
|---|---|---|
| Base (earlier project, `oracle_nbest_test_beam16.json`) | 138 (121 clips) | 134/138 (97.1%) |
| Test-name adapter | 141 (121 clips) | 139/141 (98.6%) |

Of the 134 names the base model never proposed, the adapter system (adapter + boost + fuzzy)
now gets 47 right; 0 are proposed but not output; 87 are still never proposed.

Churn after boost + fuzzy, base vs test-name adapter: 88 names missed by both, 50 fixed by the
adapter, 53 newly missed (e.g. DiaSorin ×4, Andy, Ari, Cristina, Garg). The adapter changes
which names are missed, not how many.

Reading: the share of remaining misses that the model never proposes does not go down
(97.1% → 98.6%). The adapter makes the model "hear" some previously unheard names (47 of 134),
but loses a similar number elsewhere, so the remaining errors are still almost all acoustic.

## Combining base and adapter outputs

### Upper bound on test (computed before any rule was designed)

2026-12-02. From existing outputs only (`eval_test_test_final.json`): a name counts as found
if either base + boost + fuzzy or test-name adapter + boost + fuzzy contains it.

| | Name recall (test) |
|---|---|
| Base + boost + fuzzy | 1162/1300 (89.4%) |
| Test-name adapter + boost + fuzzy | 1159/1300 (89.2%) |
| Per-name oracle (better of the two, per name) | 1212/1300 (93.2%) |

On dev (run A as the adapter), the same bound is 164/168 vs. 160 (base system) and 163
(adapter system), so dev has almost no room to separate rules on recall.

### Rules and selection rule (fixed before running on dev)

Written 2026-12-02, before any rule was run on dev. Implementation:
`adapter/combine_outputs.py`. The rules use only the two systems' outputs and the clip's name
list, never the reference.

1. `clip_names`: per clip, take the base output if it contains strictly more listed names
   than the adapter output, otherwise the adapter output.
2. `splice_to_adapter`: start from the adapter output and align it word by word with the
   base output. For each region where they differ, take the base words if swapping that region
   alone adds at least one listed name to the output and removes none.
3. `splice_to_base`: the same, starting from the base output.

A rule based on model confidence was not included: it needs scores that are not saved, so
both systems would have to be decoded again, and boosted beam scores from two different
encoders are not on a common scale.

Selection: the highest dev name recall (hits out of 168), among rules whose dev WER is no more
than 0.30 points (absolute) above adapter + boost + fuzzy (16.28%), so at most 16.58%. Equal
hits go to the lower dev WER. The chosen rule is then run once on test with the test-name
adapter.

### Dev results (run A as the adapter; 100 clips, 168 names)

2026-12-02. `adapter/combine_outputs.py --eval adapter/data/runs/eval_dev_linA_ep9.json --adapter-key adapter --rule clip_names --rule splice_to_adapter --rule splice_to_base`.

| System | Name recall | WER | Clips changed vs. adapter system |
|---|---|---|---|
| Base + boost + fuzzy | 160/168 = 95.2% [91.4, 98.7] | 17.08% [15.03, 19.18] | |
| Adapter + boost + fuzzy | 163/168 = 97.0% [94.5, 99.4] | 16.28% [14.45, 18.27] | |
| `clip_names` | 164/168 = 97.6% [95.1, 99.4] | 16.22% [14.40, 18.17] | 1 |
| `splice_to_adapter` | 164/168 = 97.6% [95.1, 99.4] | 16.22% [14.40, 18.17] | 1 |
| `splice_to_base` | 164/168 = 97.6% [95.1, 99.4] | 16.96% [14.91, 19.07] | 74 |

All three reach the dev upper bound (164). `clip_names` and `splice_to_adapter` tie exactly on
hits and WER. Both change only clip 93, where the base output has "Mr. Ririek" and the adapter
output has "Mohamad". The selection rule above does not decide such a tie.

**Tie-break added after seeing dev, before any test run:** choose `splice_to_adapter`. It
replaces only the differing words around a name, so it keeps more of the adapter's non-name WER
gain than replacing whole clips. This is a reasoned guess, not something dev could show.
Chosen rule: **`splice_to_adapter`**.

### Test result for the chosen rule (run once)

2026-12-02. `adapter/combine_outputs.py --eval adapter/data/runs/eval_test_test_final.json --adapter-key lintest_ep9 --rule splice_to_adapter`.
Output: `adapter/data/runs/combine_test_splice_to_adapter.json`. 772 clips, 1,300 names.

| System | Name recall | WER |
|---|---|---|
| Base + boost + fuzzy | 1162/1300 = 89.4% [87.6, 91.2] | 17.49% [16.60, 18.41] |
| Test-name adapter + boost + fuzzy | 1159/1300 = 89.2% [87.3, 91.0] | 15.67% [14.88, 16.46] |
| `splice_to_adapter` | 1211/1300 = 93.2% [91.6, 94.6] | 15.42% [14.64, 16.21] |

| Comparison | Recall | WER |
|---|---|---|
| `splice_to_adapter` − base + boost + fuzzy | +3.8 [+2.7, +4.9] | −2.06 [−2.67, −1.52] |
| `splice_to_adapter` − adapter + boost + fuzzy | +4.0 [+2.9, +5.2] | −0.24 [−0.36, −0.14] |

The rule changed 47 of 772 adapter outputs. It reaches 1211 of the 1212 per-name upper bound.
Listed names that appear in an output but are not spoken in the reference: 8 (base system),
6 (adapter system), 8 (rule). So the gain is not bought with extra false names. The recall
metric checks presence, not position. The swaps replace only the aligned differing words, and
spot checks show names put in place (e.g. "Sony" → "SONAE", "telcom cell" → "Telkomsel").

Reading: base and adapter systems miss largely different names (88 missed by both, of 138 and
141), and a reference-free rule recovers almost all of the difference. Caveats: dev could not
separate the rules (all reached its 164/168 bound), so the choice of `splice_to_adapter`
rests on the tie-break above. Combining two systems doubles decoding cost. It is not shown
that the adapter specifically is needed: a second, differently-biased decode of the base
model might give a similar gain.

## Control: is the adapter needed? (base-model-only second decode)

### Settings and selection rule (fixed before running on dev)

Written 2026-12-02, before any second decode was run. The second system is the base model
decoded again with NeMo boosting at a different fusion weight. Everything else is as in the
main pipeline: beam 4, context_score 1.0, depth_scaling 2.0, then fuzzy correction. It takes
the adapter's place in the same `splice_to_adapter` rule: start from the second system's
output, and for each differing region take the base + boost + fuzzy words if that adds a
listed name and removes none. Code: `adapter/second_decode.py`, `adapter/combine_outputs.py`.

Candidates: alpha 1.0, 3.0, 4.0. The earlier project chose 2.0 on dev from 1.0 to 2.5; 3.0 and
4.0 bias harder and are likely to make different mistakes.

Selection: the highest dev name recall of the combined output, among candidates whose
combined dev WER is no more than 0.30 points above base + boost + fuzzy (17.08%), so at most
17.38%. Ties go to the lower dev WER, then to the alpha nearest 2.0, then to the lower alpha.
The chosen alpha is then run once on test and compared with base + boost + fuzzy and with
`splice_to_adapter`. Dev headroom is small (base + boost + fuzzy already finds 160/168), so
dev may not separate the candidates.

Also planned, as a sensitivity check only (not a selected rule): `clip_names` with the
test-name adapter on test, run once.

### Dev results (second decode from the base model, combined with `splice_to_adapter`)

2026-12-02. `adapter/second_decode.py --split dev --alpha 1.0 --alpha 3.0 --alpha 4.0` (6.2 min),
then `adapter/combine_outputs.py --adapter-key alpha<a> --rule splice_to_adapter`.

Checks: base greedy is identical to the saved `preds_dev.json` on all 100 clips, and the alpha
1.0 boosted outputs are identical to the earlier project's saved `boosted_1.0` on all 100.
`adapter/evaluate_adapter.py` was changed before this run to work without an adapter loaded.

| Second decode | Second system alone (recall, WER) | Combined recall | Combined WER | Within the WER limit (≤ 17.38%) |
|---|---|---|---|---|
| alpha 1.0 | 153/168, 17.56% | 161/168 (95.8%) | 17.05% | yes |
| alpha 3.0 | 160/168, 17.36% | 162/168 (96.4%) | 17.28% | yes |
| alpha 4.0 | 162/168, 17.90% | 164/168 (97.6%) | 17.79% | no |

Base + boost + fuzzy: 160/168, 17.08%. Chosen by the rule: **alpha 3.0**. On dev, alpha 4.0
reaches the same 164/168 as the adapter combination, but at 0.7 points higher WER.

### Test results (run once each)

2026-12-02. Second decode: `adapter/second_decode.py --split test --alpha 3.0` (15.7 min; base
greedy identical to the saved test run on all 772 clips, as checked by the script). Combined:
`adapter/combine_outputs.py --eval adapter/data/runs/second_test_alpha3.json --adapter-key alpha3 --rule splice_to_adapter --vs adapter/data/runs/combine_test_splice_to_adapter.json`.

| System | Name recall | WER | Names output but not spoken |
|---|---|---|---|
| Base + boost + fuzzy (alpha 2.0) | 1162/1300 = 89.4% [87.6, 91.2] | 17.49% [16.60, 18.41] | 8 |
| Base + boost + fuzzy, alpha 3.0 (second decode alone) | 1202/1300 = 92.5% [90.8, 94.1] | 17.73% [16.86, 18.67] | 8 |
| Base-only combination (`splice_to_adapter`, alpha 3.0 as second system) | 1204/1300 = 92.6% [91.0, 94.2] | 17.73% [16.85, 18.66] | 8 |
| Adapter combination (`splice_to_adapter`, test-name adapter) | 1211/1300 = 93.2% [91.6, 94.6] | 15.42% [14.64, 16.21] | 8 |
| Sensitivity check, not the selected rule: `clip_names`, test-name adapter | 1210/1300 = 93.1% [91.5, 94.5] | 15.56% [14.78, 16.37] | |

| Comparison | Recall | WER |
|---|---|---|
| Base-only combination − base + boost + fuzzy | +3.2 [+2.2, +4.3] | +0.24 [−0.06, +0.53] |
| Base-only combination − adapter combination | −0.5 [−1.7, +0.6] | +2.30 [+1.73, +2.90] |
| Adapter combination − base + boost + fuzzy (from above) | +3.8 [+2.7, +4.9] | −2.06 [−2.67, −1.52] |
| `clip_names` − `splice_to_adapter` (sensitivity check) | −0.1 [−0.4, +0.2] | +0.14 [+0.00, +0.33] |

Reading:
- **The adapter is not needed for the recall gain.** A second decode from the base model
  alone, with settings fixed on dev, combined by the same rule, reaches 92.6%. That is
  not distinguishable from the adapter combination (−0.5 points, CI −1.7 to +0.6).
- **Most of it comes from boosting harder.** Alpha 3.0 on its own gives 92.5% on test, vs.
  89.4% at the earlier project's alpha 2.0, with no more false names (8) and WER +0.24. On dev,
  alpha 3.0 alone was no better than 2.0 (160/168 both), which is why 2.0 was chosen there. This
  is a test-split observation, not a re-tuned result. The earlier project's alpha was not
  changed.
- **What the adapter adds is WER.** The adapter combination's WER is 2.3 points lower than the
  base-only combination, consistent with the non-name WER gain reported above.
- The choice between `clip_names` and `splice_to_adapter` hardly matters (sensitivity check).

## Phonetic fuzzy correction: dropped after the dev feasibility check

2026-12-02. Idea: after base + boost + fuzzy (alpha 2.0), replace a 1-3 word span with a
listed name when their pronunciations (espeak-ng en-us IPA, via `adapter/phonemize_words.py`
in venv-tts) are close. Before designing a rule, I checked on dev how close the remaining
misses are in sound. Distance = phoneme edit distance / length of the name's phonemes, for
the closest span in the output.

| Missed name (dev) | Closest span | Distance |
|---|---|---|
| Citi | "cc" | 0.25 |
| SA Druggists | "druggist" | 0.30 |
| George | "jor" | 0.33 |
| Zulhelfi | "yuhelsi" | 0.50 |
| Hyoung-il | "haungil" | 0.57 |
| Yoon | "poong" | 0.67 |
| Young | "of" | 0.67 |
| Zen | "as" | 1.00 |

Only 3 of the 8 dev misses are close in sound (≤ 0.33), so the possible gain on dev is about
3 to 5 names. Every listed name in the dev clips is spoken, so the false-name limit cannot be
checked on dev. Dropped without a rule or a test run.

## Cross-validation on test: choosing NeMo's boosting alpha

Motivation: the 100-clip dev split could not separate alpha 2.0 and 3.0 (both 160/168), and
alpha 3.0 alone gave 92.5% on test vs. 89.4% at the dev-tuned 2.0. This is a 5-fold
cross-validation **on the test split**, to estimate what a fairly chosen alpha gives. It does
not replace the dev-tuned headline (alpha 2.0, 89.4%), which stays the main result.

### Rule (fixed before decoding alpha 1.0 and 4.0 on test)

Written 2026-12-02. Code: `adapter/cv_alpha.py`.
- Candidates: alpha 1.0, 2.0, 3.0, 4.0. Base model, beam 4, NeMo boosting (context_score 1.0,
  depth_scaling 2.0), then fuzzy correction. 2.0 and 3.0 already exist; 1.0 and 4.0 are
  decoded with `adapter/second_decode.py`.
- Folds: the 772 clip indices shuffled with `random.Random(0)`; fold k is shuffled positions
  with position mod 5 = k (155, 155, 154, 154, 154 clips).
- For each fold, on the other 4 folds: an alpha is eligible if its WER is no more than 0.30
  points above alpha 2.0's on those folds and its false names are no more than alpha 2.0's.
  A false name is a listed name present in the output but not in the reference, counted per
  clip and name. Pick the highest name recall (hits); ties go to the lower WER, then the
  alpha nearest 2.0, then the lower alpha.
- The held-out fold takes the chosen alpha's outputs. The five held-out folds are combined
  and scored as one system: name recall and WER with 95% bootstrap CIs (2,000 resamples,
  seed 0), false names, and a paired difference against alpha 2.0 (89.4%).

### Result (run once)

2026-12-02. Decodes: alpha 1.0 (23.1 min, slowed by another job on the Mac) and alpha 4.0
(15.7 min). Base greedy was identical to the saved test run in both, as checked by the
script. Then `adapter/cv_alpha.py`. Output: `adapter/data/runs/cv_alpha_test.json`.

Per fold (selection data = the other 4 folds; WER limit = alpha 2.0 + 0.30 points):

| Fold | Clips | Chosen alpha | Eligible | Recall on the other 4 folds, alpha 1 / 2 / 3 / 4 | WER on the other 4 folds, alpha 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|
| 0 | 155 | 3.0 | 1, 2, 3 | 83.4 / 89.0 / 92.0 / 93.5% | 18.01 / 17.72 / 17.81 / 18.49% |
| 1 | 155 | 3.0 | 1, 2, 3 | 83.2 / 88.7 / 92.2 / 93.4% | 17.55 / 17.26 / 17.41 / 18.37% |
| 2 | 154 | 2.0 | 1, 2 | 83.0 / 89.0 / 92.4 / 93.9% | 17.77 / 17.55 / 17.86 / 18.59% |
| 3 | 154 | 2.0 | 1, 2 | 83.5 / 89.8 / 92.4 / 93.6% | 17.61 / 17.36 / 17.76 / 18.65% |
| 4 | 154 | 3.0 | 1, 2, 3 | 85.0 / 90.4 / 93.3 / 94.4% | 17.75 / 17.55 / 17.83 / 18.68% |

Alpha 4.0 never met the WER limit (+0.77 to +1.29 points). Alpha 3.0 missed it in folds 2
(+0.31) and 3 (+0.40). False names were equal across alphas in every fold, so that
condition never decided anything.

| System (test, 772 clips, 1,300 names) | Name recall | WER | False names |
|---|---|---|---|
| Alpha 2.0, dev-tuned (headline) | 1162/1300 = 89.4% [87.6, 91.2] | 17.49% [16.60, 18.41] | 8 |
| **Cross-validated alpha (held-out folds combined)** | **1184/1300 = 91.1% [89.4, 92.8]** | **17.81% [16.90, 18.78]** | 8 |
| For reference, one alpha on all clips: 1.0 | 1087/1300 = 83.6% [81.4, 85.7] | 17.74% [16.86, 18.65] | 8 |
| 3.0 | 1202/1300 = 92.5% [90.8, 94.1] | 17.73% [16.86, 18.67] | 8 |
| 4.0 | 1219/1300 = 93.8% [92.4, 95.1] | 18.56% [17.65, 19.50] | 8 |

Paired, cross-validated − alpha 2.0: recall **+1.7 [+0.9, +2.6]**, WER **+0.32 [+0.11, +0.57]**.

Reading:
- Choosing alpha by cross-validation on test, under the fixed WER limit, gives 91.1% name
  recall, 1.7 points above the dev-tuned 89.4%. WER is 0.32 points higher, a significant
  increase, and slightly above the 0.30 limit applied within folds.
- Raising alpha trades WER for recall almost monotonically: 83.6 / 89.4 / 92.5 / 93.8% recall
  for 17.74 / 17.49 / 17.73 / 18.56% WER. Alpha 2.0 has the lowest WER of the four. The
  choice between 2.0 and 3.0 depends on how much WER one accepts, and the 0.30-point limit
  falls right at that boundary (the folds split 3 to 2).
- False names stay at 8 for every alpha, so stronger boosting did not add names that were not
  spoken. The cost shows up as WER, i.e. errors on other words.
- The dev-tuned alpha 2.0 (89.4%) remains the headline. This cross-validation is a check
  motivated by the small dev split; it used test clips for selection, within folds.

## Additional test run: `splice_to_adapter` with the dev-name adapter (run A)

2026-12-02. Existing outputs only; the rule is unchanged. `adapter/combine_outputs.py --eval adapter/data/runs/eval_test_test_final.json --adapter-key linA_ep9 --rule splice_to_adapter --vs adapter/data/runs/combine_test_splice_to_adapter.json --name _linA`.
Output: `adapter/data/runs/combine_test_splice_to_adapter_linA.json`. Run A was trained on dev
names only, so this combination uses no test name lists for training (no test-time adaptation).
It changed 58 of 772 adapter outputs.

| System (test, 772 clips, 1,300 names) | Name recall | WER | False names |
|---|---|---|---|
| Base + boost + fuzzy | 1162/1300 = 89.4% [87.6, 91.2] | 17.49% [16.60, 18.41] | 8 |
| Run A + boost + fuzzy | 1125/1300 = 86.5% [84.4, 88.5] | 15.62% [14.82, 16.45] | |
| **Combination with run A** | **1185/1300 = 91.2% [89.5, 92.8]** | **15.38% [14.59, 16.21]** | 8 |
| Combination with the test-name adapter | 1211/1300 = 93.2% [91.6, 94.6] | 15.42% [14.64, 16.21] | 8 |

| Comparison | Recall | WER |
|---|---|---|
| Combination with run A − base + boost + fuzzy | +1.8 [+1.0, +2.6] | −2.11 [−2.64, −1.64] |
| Combination with run A − combination with the test-name adapter | −2.0 [−3.1, −1.0] | −0.04 [−0.41, +0.35] |

Reading: without test-time adaptation, the combination still improves both metrics over
base + boost + fuzzy (+1.8 recall, −2.11 WER, both significant). Its WER is the same as the
test-name combination's, and its recall is 2.0 points lower. So training on the test name
lists adds about 2 points of recall in the combination, and the WER gain does not depend on
it. The base-only combination (alpha 3.0) gets more recall (92.6%) but no WER gain (+0.24).

## Additional test run: the combination with my trie instead of NeMo's boosting tree

Plan, written and committed 2026-12-02 before any test decoding. Question: does the
`splice_to_adapter` combination (93.2% with NeMo boosting) give a similar result when my trie
does the boosting?

Setup (nothing new is tuned):
- Decoder: my trie, `context_biasing/trie_fusion.py`, with the earlier project's final
  settings fixed on dev: `TrieFusionModel(bonus=1.0, schedule="nemo")`, fusion weight alpha 2.0,
  beam 4 (`malsd_batch`), then `fuzzy_fix` with the possessive fix. These are the settings of the
  README row "my trie (final schedule) + fuzzy" (test: 1166/1300 = 89.7%, WER 17.48%; recomputed
  from `preds_own_test3.json` today with the current `fuzzy_fix`, and it matches).
- The trie replaces NeMo's tree through the same patch as `evaluate_sched_test.py`; decoding
  otherwise uses `evaluate_adapter.decode_all`, the same code as the NeMo-boosted adapter runs.
- Three models on test (772 clips): base, the test-name adapter (`lintest_ep9`) and run A
  (`linA_ep9`, dev names only), with the same checkpoints as `eval_test_test_final.json`.
- Script: `adapter/trie_decode.py --split test --eval adapter/data/runs/eval_test_test_final.json
  --adapter lintest_ep9=adapter/data/runs/lin_test/adapter_epoch9.pt --adapter
  linA_ep9=adapter/data/runs/runs_dev_small/lin_dev_lr0.001_share0.5_aug1_dim32_s0/adapter_epoch9.pt`,
  in the background under caffeinate. Output: `adapter/data/runs/trie_test.json`.
- Checks: every model's greedy output must equal the saved run (asserted). The fresh base trie
  output is compared clip by clip with `preds_own_test3.json` and the count is reported; the
  fresh decode is used either way, so all three models come from the same code.
- Smoke test (done, dev clips 1–5, base + run A): greedy matched, the trie was built for every
  clip, about 1.2 s per clip.

Combination: the unchanged `splice_to_adapter` rule, with base = base + trie + fuzzy, run once
for each adapter:
- `combine_outputs.py --eval adapter/data/runs/trie_test.json --adapter-key lintest_ep9 --rule
  splice_to_adapter --vs adapter/data/runs/combine_test_splice_to_adapter.json --vs
  adapter/data/runs/combine_test_splice_to_adapter_linA.json --name _trie`
- the same with `--adapter-key linA_ep9 --name _trie_linA`.

Reported: name recall and WER with 95% bootstrap CIs (2,000 resamples, seed 0), and paired
differences of each combination against base + trie + fuzzy and against the NeMo-based
combinations (test-name adapter 93.2%, run A 91.2%); false names as in the earlier tables.
Each configuration is run once on test. The README is not changed until the results have been
reviewed.

### Result (run once, 2026-12-02)

Decode: `adapter/data/runs/trie_test.json` (log `trie_test.log`), 96.5 min on CPU (base 29.7,
test-name adapter 32.7, run A 34.0; longer than the 50–60 min estimated). All greedy checks
passed, and the fresh base trie output is identical to `preds_own_test3.json` on 772/772 clips.
Combinations: `combine_test_splice_to_adapter_trie.json` (changed 37 of 772 adapter outputs)
and `combine_test_splice_to_adapter_trie_linA.json` (changed 48).

| System (test, 772 clips, 1,300 names), boosting by my trie | Name recall | WER | False names |
|---|---|---|---|
| Base + trie + fuzzy | 1166/1300 = 89.7% [87.9, 91.4] | 17.48% [16.60, 18.46] | 8 |
| Test-name adapter + trie + fuzzy | 1173/1300 = 90.2% [88.4, 91.9] | 15.58% [14.78, 16.39] | 6 |
| Run A + trie + fuzzy | 1140/1300 = 87.7% [85.7, 89.6] | 15.57% [14.79, 16.42] | 7 |
| **Combination, test-name adapter (trie)** | **1212/1300 = 93.2% [91.7, 94.6]** | **15.40% [14.61, 16.20]** | 8 |
| **Combination, run A (trie)** | **1191/1300 = 91.6% [89.9, 93.2]** | **15.36% [14.56, 16.18]** | 8 |
| Combination, test-name adapter (NeMo boosting, earlier) | 1211/1300 = 93.2% [91.6, 94.6] | 15.42% [14.64, 16.21] | 8 |
| Combination, run A (NeMo boosting, earlier) | 1185/1300 = 91.2% [89.5, 92.8] | 15.38% [14.59, 16.21] | 8 |

| Paired comparison (test) | Recall | WER |
|---|---|---|
| Trie combination, test-name adapter − base + trie + fuzzy | +3.5 [+2.5, +4.5] | −2.07 [−2.66, −1.51] |
| Trie combination, test-name adapter − NeMo combination, test-name adapter | +0.1 [−0.5, +0.6] | −0.02 [−0.18, +0.18] |
| Trie combination, run A − base + trie + fuzzy | +1.9 [+1.2, +2.8] | −2.12 [−2.67, −1.65] |
| Trie combination, run A − NeMo combination, run A | +0.5 [−0.2, +1.1] | −0.02 [−0.17, +0.18] |
| Trie combination, run A − NeMo combination, test-name adapter | −1.5 [−2.6, −0.5] | −0.07 [−0.46, +0.35] |

Reading:
- With my trie doing the boosting, the combination gives the same result as with NeMo's tree:
  93.2% / 15.40% vs. 93.2% / 15.42% (test-name adapter), 91.6% / 15.36% vs. 91.2% / 15.38%
  (run A). Neither paired difference is significant. The two boosting methods also matched
  alone in the earlier project (89.7% vs. 89.4%), so this is consistent.
- Against base + trie + fuzzy, both combinations improve recall and WER significantly
  (+3.5 / −2.07 and +1.9 / −2.12), the same pattern as with NeMo boosting.
- With the trie, the test-name adapter alone is 0.5 points above base (90.2% vs. 89.7%); with
  NeMo boosting it was 0.2 below. Neither is a meaningful gain on its own.
- False names stay at 8 for both combinations.
- The combinations differ from their NeMo counterparts on 115 and 107 clips. Names found only by
  the trie version: 7 and 11 (e.g. LUKOIL, Telkomsel); only by the NeMo version: 6 and 5
  (e.g. RELX, Sabesp).
