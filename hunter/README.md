# FMA-small experiment guide

**[New experiment and reproduction guide](TRANSFER.md)** · [Accuracy and recall comparison](reference/upgrade/improvement.png) · [Paired intervals](reference/upgrade/paired.csv)

Run `python hunter/upgrade.py --replay` to inspect the new results. The commands below reproduce the original experiment used as the comparison.

This directory contains code, diagnostic plots and machine-readable results. It leaves the team notebooks and shared scripts intact. The recorded run used the [official FMA data](https://github.com/mdeff/fma) and the track splits in `tracks.csv`. The manuscript and disclosure are for the team to write.

## Inspect or reproduce

Run these commands from the repository root on the `hunter-gould` branch. The tested environment used Python 3.12.16, CPU PyTorch 2.10.0 and libsndfile 1.2.2. The dependency list pins the versions used in this directory. A matching CPU-only build of Torch works.

```bash
python -m pip install -r hunter/requirements.txt
python -m unittest discover -s hunter -v
python hunter/run.py --replay
```

Replay uses the saved track predictions to recompute accuracy, macro-F1, paired intervals, confusion matrices, error rates and artist sensitivity. It redraws the plots from those scores and the saved validation runs. Output goes to `results/hunter_replay/`. No FMA archive or fitting is needed. The same scripts work as Python run configurations in PyCharm.

| Command | Inputs and output |
|---|---|
| `python hunter/run.py --download` | Fetch missing archives, verify SHA-1, cache audio, fit everything and write `results/hunter/`. Allow about 11 GiB of free space plus the Python environment. |
| `python hunter/run.py --features-only --download` | Fit the descriptor models using metadata alone. Output goes to `results/hunter_features/`. |
| `python hunter/run.py --data /path/to/data` | Use an existing data directory containing `fma_metadata/` or `fma_metadata.zip`, plus `fma_small.zip`. The audio code reads the ZIP directly. |
| `python hunter/predict.py sample.mp3` | After a full fit, score the first 30 seconds with the saved compact CNN. Clips shorter than 25 seconds are rejected. Values are softmax scores, with no calibration guarantee. |

The runner uses the same archive digests as `scripts/download_data.sh`. The audio cache is separate from the team's 128-band cache. Model weights, full coefficient arrays, audio and embeddings stay local. The full run creates PNG and vector PDF figures. Changing hardware, Torch threads, audio decoders or numerical libraries can change a refit, especially the single-seed CNN.

## Files to inspect first

| Question | Recorded output |
|---|---|
| What did each model predict on the same 800 tracks? | [Track-level predictions](reference/test/predictions.csv), [model scores](reference/test/metrics.csv), [paired differences](reference/test/paired.csv) |
| Which genres were confused? | [RBF counts](reference/test/confusion_rbf.csv), [hybrid counts](reference/test/confusion_hybrid.csv), [one-vs-rest errors](reference/test/per_genre.csv), [artist counts](reference/test/concentration.csv) |
| How much does artist weighting matter? | [Sensitivity](reference/test/artist_sensitivity.csv), [within-genre recall](reference/test/recall_weighting.csv) |
| Which settings were selected? | [Kernel grids](reference/kernels/grid.csv), [Fourier runs](reference/kernels/fourier.csv), [L1 path](reference/l1/path.csv), [CNN epochs](reference/cnn/history.csv) |
| Which features matter to these fitted models? | [Family ablations](reference/kernels/ablation.csv), [coefficient contrasts](reference/l1/top_coefficients.csv), [band masking](reference/cnn/occlusion.csv) |
| What was excluded or duplicated? | [Audio exclusions](reference/cnn/skipped.csv), [identical spectrograms](reference/cnn/duplicates.csv), [split sizes](reference/test/split.csv) |

![Test scores and paired differences](reference/figures/scores.png)

![Hybrid SVM errors alongside concentration of the largest artist](reference/figures/confusion_hybrid.png)

[Compare with the RBF confusion matrix](reference/figures/confusion.png)

## Experimental controls

- `dataset.py` loads only the 518 audio descriptors as predictors, joins by track ID, checks unique IDs and rejects cross-split artists. Titles, identifiers, tags and other metadata are excluded from the inputs. The training, validation and test splits contain 6,400, 800 and 800 tracks from 1,888, 219 and 202 artists.
- Training rows determine scaling during selection. Validation accuracy selects the settings, with smaller C then smaller bandwidth multiplier winning ties. Each final model starts fresh with training plus validation, including new scaling. Test labels are used to check alignment and score predictions. They play no role in fitting or model selection. The constant baseline chooses the alphabetically first mode in a tie.
- `kernels.py` reuses a training Gram matrix across penalty values. The Gaussian kernel is `exp(-k ||x-z||² / p)` with p standardized inputs. The quadratic kernel is `(1 + x·z / p)²`. The equal-family version averages five Gaussian kernels, each scaled by its own dimension. This gives the 14 energy and zero-crossing descriptors as much kernel weight as the 252 chroma descriptors.
- Random Fourier features use D/2 Gaussian frequencies with covariance `2k I / p` and paired sine/cosine terms divided by `sqrt(D/2)`. The SVM loss, C and k are held at the exact RBF settings. D is chosen by mean validation accuracy across seeds 0, 1 and 2. The final map uses seed 0. Kernel RMSE is measured on validation-by-training entries. This implementation materializes the approximate Gram matrix to isolate approximation error. It does not benchmark fast linear training.
- Family ablations refit the RBF SVM with one family alone or removed, keeping C and k fixed and updating p. A positive `full_minus_subset` means the subset scored lower. Correlated descriptors can substitute for each other.
- `logistic.py` fits multinomial softmax by accelerated proximal gradient with backtracking. The objective is average negative log likelihood plus `sum(abs(W)) / (n C)`, excluding intercepts. Each fit must reach maximum KKT residual at most 1e-6. A test compares predicted probabilities with scikit-learn SAGA. The signed `vs_rest_mean` contrast is the change in the average pairwise log odds against the other seven genres per one standard deviation increase, holding all other features fixed.

![Hyperparameters, Fourier approximation, ablations and sparsity](reference/figures/validation.png)

## Spectrogram and hybrid checks

- `audio.py` converts MP3s to mono at 12 kHz. When exact stereo cancellation would erase a recording it uses the left channel, which preserves track 107535. A 512-sample Hann window advances by 240 samples. The code averages five power frames per 100 ms, applies 64 unit-sum triangular mel filters and takes dB relative to the clip peak, floored at −80. Clips between 25 and 30 seconds are padded. Some MP3 frames triggered decoder warnings. All 7,994 clips outside the shared bad-file list passed the length and finiteness checks. All six exclusions were training clips.
- SHA-256 checks target byte-identical cached spectrograms. Twelve pairs match within a split, including training tracks 57371 and 72149 with different genre labels. The code preserves the official rows and rejects exact matches across splits. This check cannot detect every near-duplicate or artist alias.
- `spectrogram.py` is a compact CPU experiment independent of the team's high-resolution CNN. Training uses one random ten-second crop per track, time and frequency masking, four convolutional blocks, and pooled means and maxima. Inference averages class probabilities over three nonoverlapping windows. Seed 3650 and five Torch threads were used. The earliest best validation epoch in a 24-epoch cosine schedule determines the refit length. The refit uses the same schedule prefix.
- In the selected validation model, each block of eight mel bins is replaced by the training mean. The recorded change is unmasked minus masked accuracy, or recall within a genre. A positive number indicates sensitivity to that band. The artificial mask can itself affect predictions.
- `compare.py` uses the refitted CNN's 192-dimensional mean clip embeddings. The hybrid SVM averages the descriptor and embedding kernels with fixed equal weights. The matched SVM uses just the descriptor kernel on the same 7,194 fitting tracks. Both inherit C and k from the descriptor RBF grid. Contrast `hybrid` with `matched` to isolate this addition. Embeddings from the refit contain supervised training information and must retain their original split.

![Validation curve and frequency masking](reference/figures/audio.png)

## Scoring and integration

`evaluation.py` resamples the 202 test artist IDs with replacement 5,000 times using seed 3650. Every selected artist contributes all their clips with multiplicity. The same draws are used for both sides of a comparison. Intervals are the 2.5th and 97.5th percentiles, conditional on the fitted models. They exclude retraining variability and have no multiple-comparison adjustment. Few artists in some genres make these intervals approximate. The artist-weighted sensitivity column averages the artists' individual accuracies equally. Leave-one-out ranges omit one test artist at a time without retraining.

Confusion matrices use true genres as rows. For each genre the false-positive rate is FP/(FP+TN) and the false-negative rate is FN/(FN+TP). Precision uses TP/(TP+FP). Macro-F1 averages over the fixed eight labels with zero for undefined ratios.

To include a team run from notebook 04 after the full experiment, supply its `cnn_probs.npz`. The adapter checks IDs, labels, probability rows and class names. Missing test tracks cause an error so the comparison cannot silently change cohorts.

```bash
python hunter/compare.py --audio --notebook results/notebooks/cnn/cnn_probs.npz --out results/hunter/team_test
python hunter/figures.py --test results/hunter/team_test --out results/hunter/team_figures
```
