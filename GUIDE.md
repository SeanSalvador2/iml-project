# Team guide

Each section lists the inputs, the decisions the code makes and a check you can perform before moving on.

## Where to start

| What you already have | Next action |
|---|---|
| Just the repository | Open [the training example](reference/01_one_example.png), [the validation path](reference/02_l1_path.csv) and [the 800 test predictions](reference/02_test_predictions.csv). The tests recompute the baseline statistics without downloading FMA. |
| FMA ZIPs | Place them in `data/` with their original names. The download script verifies local archives before extracting them. |
| Extracted metadata | Put `tracks.csv` and `features.csv` in `data/fma_metadata/`. Run 01 and 02. The metadata command also verifies these two files directly. |
| Extracted MP3s | Check for `data/fma_small/000/000255.mp3`. Skip the audio download and build the spectrograms. |
| Sean's existing mel arrays | Check for 128 × 1,292 values per clip, matching label files and an empty skip list. The training script checks the files against the metadata. |
| Sean's finished CNN runs | Run 02 and then 04 with the same results folder. See [reuse checks](#reuse-checks) before launching a new fit. |

## Setup

Use a fresh environment with Python 3.12. On Windows, PyCharm can create the project interpreter. Select it for the notebooks as well. For scripts choose the repository root as the working directory. In a PyCharm run configuration, put the part after the script filename in **Parameters**. For example, `src/cnn.py` takes `--mels data/mels --out results/cnn --seeds 0 1 2 --workers 0`.

For a terminal setup, create an environment with `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Run the [README commands](README.md#run-from-a-fresh-checkout). A CPU build of PyTorch works. Training uses CUDA automatically when PyTorch can access it.

In JupyterLab, start in the repository root and open notebooks from `notebooks/`. Use **Restart Kernel and Run All Cells** for each one. To check the selected interpreter, run `import sys` and then `print(sys.executable)`. A separate terminal can run the longer preprocessing and CNN commands.

### Locations and storage

- The [downloader](scripts/download_data.py) reads the official FMA archives. Metadata needs about 1.5 GiB including the ZIP. Allow roughly 20 GiB total for metadata, the audio archive, extracted audio and the CNN cache, plus the Python environment. Notebook 05 needs another 10 GiB for its decoded cache.
- The Python downloader and `bash scripts/download_data.sh data --audio` use the same checks. A checksum failure stops the script. Move the affected file aside and verify the download before trying again.
- To work on another drive, set `FMA_DATA` and `FMA_RESULTS` to absolute paths **before** starting Jupyter. They default to `data/` and `results/` under the checkout. Pass corresponding locations explicitly to commands that take paths. For instance, if the data folder is `D:/FMA`, use `python scripts/download_data.py D:/FMA --audio` and point the mel builder at `D:/FMA/fma_metadata` and `D:/FMA/fma_small`.
- Local runs write under `results/`. The tracked `reference/` files are a snapshot of the full descriptor run. The notebooks never silently substitute those files for a missing local result.

## 01 · Follow one track

1. In [fma.py](src/fma.py), `load_meta` reads the two-row header in `tracks.csv`. It selects `set/subset = small`, keeps `track/genre_top` as the label and uses the provided split. Track ID is the join key. Artist ID is the grouping key. Names are only for display.
2. The six unusable track IDs are 98565, 98567, 98569, 99134, 108925 and 133297. Every method excludes them. All six occur in training. Check [split counts](reference/01_split_counts.csv) against the totals below.
3. `load_features` reads the three-row header of `features.csv` in chunks. It aligns rows to the metadata by ID. The three levels identify the measurement, summary statistic and component number. There are 74 components and seven summary statistics per component. Inspect the last code cell of 01 for the column groups.
4. Training track 255 maps to `000/000255.mp3`. Its waveform is sampled over time. The spectrogram keeps a sequence of frequency-band measurements. The 518 summary statistics discard most timing information. The plot uses the same log-mel function as the CNN. Its white lines mark the ends of the evaluation crops.

| Official split | Usable tracks | Distinct artist IDs | Role |
|---|---:|---:|---|
| Training | 6,394 | 1,886 | Fit models and diagnose artist overlap |
| Validation | 800 | 219 | Select baseline settings and monitor the CNN |
| Test | 800 | 202 | Compare predictions on matched tracks |

Each artist ID appears in just one split. An artist can contribute to multiple genres, so adding genre-specific artist counts can double-count artists. In [the artist table](reference/01_artist_counts.csv), multiply `their share` by `clips` to recover the largest artist's track count in a row.

## 02 · Reproduce the descriptor models

Both models receive the same rows and column order. `split_xy` uses each training column's mean and standard deviation to transform all splits. A descriptor with a larger numeric scale could otherwise dominate distances or need a much smaller coefficient. Inspect the validation tables before looking at the saved test predictions.

### Sparse logistic regression

For each genre, a weighted sum of standardized features plus an intercept gives a score. Softmax turns the eight scores into probabilities. A prediction uses the largest score.

[The solver](src/sparse_logistic.py) minimizes mean negative log likelihood plus the sum of absolute slope coefficients divided by `n × C`. The intercept stays unpenalized. A gradient step moves the coefficients according to the prediction errors. Soft thresholding then shrinks each slope toward zero, setting it to zero if its magnitude is below the threshold. The maximum KKT residual checks how closely the solution satisfies the optimality conditions. A fit that misses the tolerance of 0.000001 stops with an error.

- Follow the [14-value path](reference/02_l1_path.csv) from small to large `C`. Small values apply stronger shrinkage. Each fit starts from the preceding solution. The final refit starts from scratch.
- `features used` counts a descriptor once if any genre uses it. A family column is the fraction of its descriptors in use. A feature's absence can reflect another correlated feature doing similar work.
- Find the first row with the largest validation accuracy. Check its `C` against `l1_C` in [chosen settings](reference/chosen_settings.json). The [unit test](tests/test_baselines.py) checks probabilities against an independent SAGA fit on a small example.

### Gaussian kernel SVM

Each training pair gets a similarity of $\exp(-\gamma\lVert x-x'\rVert^2)$. A large $\gamma$ confines high similarity to nearby clips. Increasing `C` penalizes training margin violations more heavily. The classifier combines pairwise genre decisions.

Read the [validation grid](reference/02_svm_grid.csv) by row for `C` and by column for the multiplier $g$. The actual parameter is $\gamma=g/518$. For each width the code computes one training-by-training matrix and one validation-by-training matrix, then tries all five penalties. A tie uses the first maximum in row order. In this run two cells tied at 459 correct validation predictions. Check column order before reconstructing the chosen setting.

The [feature-family check](reference/02_feature_families.csv) keeps the same penalty and divides the chosen multiplier by each subset's own dimension. It measures performance with those columns alone. Correlated families can carry overlapping information. Keep this diagnostic separate from model selection.

### Refit and trace a prediction

Both descriptor classifiers use 7,194 training plus validation rows for the final fit and retain the training-only scale. The SVM computes the Gaussian kernel directly for this fit. The CNN uses 6,394 training tracks and three seeds. Comparing these pipelines changes both the input representation and the training procedure.

Open [the joined prediction file](reference/02_test_predictions.csv). Pick a track ID, compare each prediction to `genre` and count one success for a match. Sum the successes separately for each model and divide by 800. Verify the unrounded values in [the accuracy table](reference/02_test_accuracy.csv). The later notebooks load separate local prediction files, check the exact ID sets and reorder them to match the metadata.

## 03 · Check the role of the artist

[The artist notebook](notebooks/03_artist_split.ipynb) runs two checks. They have different denominators.

1. **Training-only folds.** Fix an RBF SVM at `C = 1` and $\gamma=1/518$, independent of 02's search. In random folds, stratify clips by genre. In grouped folds, keep every artist together and approximate the genre proportions. Each fit standardizes columns using only the four fitting folds. Every training clip receives one held-out prediction under each rule.
2. **Test sensitivity.** Reuse the tuned SVM's 800 test predictions. Choose the largest artist by track count alone. Omit their tracks and recompute the fraction correct. No model is retrained. The denominator and genre composition both change. The reduced sample is a diagnostic only.

Open [fold results](reference/03_random_vs_artist_folds.csv) and check `clips_with_seen_artist`. A track counts if its artist also appears in that fold's fitting rows. Grouped folds must give zero. The difference in scores measures split sensitivity. It cannot isolate artist recognition from other differences between folds. Compare the official row in [the sensitivity table](reference/03_test_artist_sensitivity.csv) with the SVM row from 02.

### Why the interval samples artists

[stats.py](src/stats.py) treats artists as independent groups and keeps the fitted models fixed. If an artist supplies 20 tracks, drawing that artist twice contributes 40 tracks. Each of 2,000 draws samples 202 artist IDs with replacement for the official test set. Divide the total successes by the total sampled tracks each time. Use the 2.5th and 97.5th percentiles as descriptive limits.

For a paired difference, subtract the correctness indicators on each track before resampling. A track contributes +1, 0 or −1. The order of subtraction appears in the output table. Multiply the fraction by 100 for percentage points. An interval crossing zero leaves the direction uncertain. These intervals omit variation from retraining and from decisions made during earlier exploration of the test set.

## 04 · Trace the spectrogram CNN

Use the two [audio commands and training command](README.md#run-from-a-fresh-checkout) once. The notebook reads the saved scores. Rerunning a plotting cell does not train a network.

| Stage | Shape per clip or crop | What to inspect |
|---|---|---|
| [Audio decoding](src/make_melspecs.py) | Up to 30 s at 22,050 samples/s | Read mono audio. If stereo cancellation produces silence, try a single channel. Unexpected failures and clips shorter than 25 s stop processing. |
| Mel transform | 128 × 1,292 | A 2,048-sample window moves by 512 samples. Sum power through mel filters and express it in dB relative to the clip's peak. Pad short inputs at the minimum dB level. |
| Training input | 1 × 128 × 128 | Normalize with statistics from a fixed sample of 500 training clips. Draw a random crop lasting about three seconds. Mask time and frequency spans during training. |
| [Five convolution blocks](src/cnn.py) | 32 × 64 × 64 down to 128 × 4 × 4 | Each block applies a 3 × 3 convolution, batch normalization, ReLU and 2 × 2 max pooling. The widths are 32, 32, 64, 64 and 128. |
| Classifier | 128 values, then 8 logits | Add spatial means and maxima within each channel. Apply dropout in training. A linear layer produces one score per genre. |
| Evaluation | 10 × 8 logits per seed | Score ten consecutive crops. The last 12 frames do not form a whole crop. Apply softmax to each crop, then average its probabilities with the other crops. |
| Ensemble | 8 probabilities per track | Average the three seeds' probability vectors. Choose the genre with the largest final probability. |

The default fit uses 30 epochs per seed, batch size 64, AdamW, a one-cycle schedule with peak learning rate 0.001, and label smoothing of 0.1. Each epoch shuffles tracks and drops the last incomplete batch. Validation accuracy monitors training. The last epoch of each seed supplies the predictions. The network follows the short-chunk approach of Won et al. (2020). This CNN predicts genres directly.

### Reuse checks

- **Mel cache.** Use the three pairs of `*_X.npy` and `*_y.csv` in `data/mels/`. The skip list must have only its header. The training script checks shapes, finite values, labels, track order and exact duplicate spectrograms across splits. A cache with 64 × 300 values belongs to the earlier embedding experiment and cannot supply this CNN.
- **CNN runs.** Use `results/cnn/seed0`, `seed1` and `seed2`. Each contains `history.csv`, validation and test crop scores and their track IDs. New runs write `complete.json`. Training all three seeds in one command prevents a partial rerun from being paired with earlier scores. Keep legacy runs in a separate folder before starting another fit.
- **Older files.** The loader can read Sean's original complete folders with training scores and IDs. It checks IDs, history length, array dimensions and final validation accuracy. Older files omit a settings record, so verify the original training command, including width 32 and 30 epochs. When provenance is uncertain, train into a fresh directory.
- **Memory.** On Windows, start the training command with `--workers 0` to avoid copying large arrays into spawned workers. Use at least one worker for the separate mel builder. Reduce its decoder count if memory is tight.

### Find a number after running 04

| Local path under `results/` | Contents |
|---|---|
| `tables/04_model_comparison.csv` | Three model rows with counts, accuracy and artist intervals |
| `predictions/04_test_predictions.csv` | One aligned row per test track, with artist, true genre and three predictions |
| `tables/04_paired.csv` | CNN minus SVM, with paired limits |
| `tables/04_cnn_accuracy.csv` | Individual seeds and the probability average |
| `figures/04_training_curves.png` | Training loss and validation accuracy by epoch |
| `figures/04_confusion.png` | Row-normalized CNN and SVM errors. Read across a true genre to see predicted genres. The diagonal is recall. |

If a notebook cannot find a prediction file, confirm that it shares the same `FMA_RESULTS` setting as 02. For an ID mismatch check the data folder, exclusions and split before rerunning the upstream step. Do not drop mismatched rows to force a comparison.

## 05 · Optional frozen features

Only this extension needs FFmpeg on the executable path and `python -m pip install -r requirements-optional.txt`. Match the torchaudio build to the installed PyTorch build. Run the two preprocessing commands in [05](notebooks/05_pretrained.ipynb) before executing the notebook. The cache decodes each clip once, and the [embedding script](src/make_embeddings.py) applies the published [EfficientAT](https://github.com/fschmid56/EfficientAT) weights to three ten-second windows. The classifier receives their mean 960-dimensional embedding. Training fits only the standardizer and L2 logistic model.

The network was pretrained on AudioSet, including some music labels. External data and the classifier both differ from the primary comparison. Its files use the `05_` prefix and stay separate. A limited preview cannot substitute for full embeddings.

## Reproducibility checklist

- Run `python -m unittest discover -s tests -v` from the project root. The tests cover optimization, kernel calculations, split integrity, resampling, saved statistics and CNN files. They require no network access or FMA download after installation.
- The [recorded tables](reference/) use Python 3.12 and the numerical versions in `requirements.txt`. All 7,994 eligible tracks were used for the descriptor experiment. The artist-fold comparison uses just the official training rows. The CNN and optional embedding workflows were checked on 64 training, 16 validation and 16 test clips. The CNN check used one epoch per seed. Those checks provide no full-data performance estimates.
- Keep the original test split and the tuning history visible. Training randomness, hardware and audio decoders can affect a fresh run. Never combine metrics from the earlier CNN-feature SVM with the direct CNN outputs.
- The consolidated workflow lives on `main`. The former exploratory notebooks and alternative kernel experiments remain available in Git history. The documentation and cells here are for running and checking the code. The team writes the course report independently.
