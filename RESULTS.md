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
