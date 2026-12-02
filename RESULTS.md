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
