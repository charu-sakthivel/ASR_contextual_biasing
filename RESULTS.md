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
