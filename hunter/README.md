# FMA-small · audio descriptors and spectrograms

**Do spectrogram features add predictive information to standard audio descriptors?**

[Model scores](reference/metrics.csv) · [Paired differences](reference/paired.csv) · [Errors by genre](reference/per_genre.csv) · [Track predictions](reference/predictions.csv)

![L1 validation accuracy versus retained features, and combined SVM confusion matrix](reference/overview.png)

## Reproduce from the repository root

Use Python 3.12 on the `hunter-gould` branch. The recorded run used CPU PyTorch and seed 3650.

```bash
python -m pip install -r hunter/requirements.txt
python hunter/run.py --replay
python -m unittest discover -s hunter -v
```

Replay recomputes the test tables and figure in `results/course_replay/` from the recorded predictions and L1 path. It requires no audio or fitting.

- **Full fit** — Run `python hunter/run.py --download` to verify or fetch the [FMA](https://github.com/mdeff/fma) archives, decode clips, fit models and write `results/course/tables/`. Allow about 11 GiB plus the environment. To reuse local data, pass `--data PATH` pointing to a directory with `fma_small.zip` and either `fma_metadata.zip` or extracted `fma_metadata/`.
- **Single clip** — After a full fit, run `python hunter/predict.py sample.mp3`. It uses the CNN-feature SVM because an arbitrary MP3 lacks the 518 FMA descriptors. Use at least 25 seconds. Only the first 30 seconds are processed.
- **PyCharm** — Set the working directory to the repository root, choose `hunter/run.py` and enter `--replay` or `--download` in Parameters.

## What the code compares

| Course topic | Implementation and checks |
|---|---|
| Sparse regression, weeks 1–2 | [L1 logistic regression](logistic.py) fits a multinomial model by soft thresholding, with unpenalized intercepts. Inspect the [validation path](reference/path.csv), [refit](reference/refit.csv) and [class contrasts](reference/top_coefficients.csv). [Group importance](reference/importance.csv) is the mean validation accuracy loss over 20 shuffles of each descriptor family. |
| Neural networks, week 4 | [The CNN](spectrogram.py) learns from 64-band log-mel audio with genre labels. Select the [epoch](reference/history.csv) on validation accuracy. Average three ten-second embeddings to get 192 numbers per track. |
| Mercer kernels, weeks 2–4 | [The SVM](kernels.py) compares descriptor, CNN and combined kernels. Each input uses a Gaussian kernel with gamma 1/(2 × dimension) after standardization. The combined Gram matrix is the arithmetic mean of the two matrices. Its quadratic form is the mean of two nonnegative quadratic forms, so it remains positive semidefinite. |

## Reading the outputs

- The official artist split gives 6,394 training tracks after six known audio exclusions, 800 validation tracks and 800 test tracks. The same exclusions apply throughout. Artist overlap and identical spectrograms across splits trigger errors.
- Pick the L1 penalty by validation accuracy. For all three SVMs, choose one common C by mean validation accuracy across kernels on the [same grid](reference/kernel_grid.csv). Smaller C wins ties. This controls the penalty across representations. Individual kernels can peak elsewhere.
- The selection CNN and scalers fit training rows only. Refit on training plus validation after choosing settings. The test results are follow-up measurements on a split used in earlier experiments.
- [Evaluation](evaluation.py) reports per-genre false-positive and false-negative rates, accuracy and macro-F1. Paired differences subtract the alternative from the reference on 5,000 shared resamples of 202 test artists, retaining each artist’s tracks. Percentile intervals condition on the fitted models. A new fit can vary with hardware or audio decoding.

The [earlier transfer-learning experiment](https://github.com/SeanSalvador2/iml-project/tree/34cf72fd3e8698b47e0a9386aee59bda072027bc/hunter) is preserved in Git history. This run uses FMA-small only and trains the CNN from scratch.
