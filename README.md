# Music genre prediction on FMA (S&DS 665 final project)

Team: Adrien de Botton, Hunter Gould, Sean Salvador.

**Question:** how well can we classify the genre of a 30-second music clip, and which models and features do it best?

We compare three models from the course (L1 logistic regression, a kernel SVM, a CNN on spectrograms), and look at
three sub-questions along the way: which features matter, how much the artist affects the score, and whether
features from a pretrained network help.

## Data
`fma_small` from the Free Music Archive dataset (Defferrard et al., 2017, github.com/mdeff/fma): 8,000 clips of 30 s,
8 balanced genres, with the official split (6,400 / 800 / 800) in which no artist appears in two splits.
Six broken clips are dropped.

## How to run
```bash
conda create -y -n iml python=3.11 && conda activate iml
pip install -r requirements.txt
bash scripts/download_data.sh data --audio        # metadata 342 MB + audio 7.2 GB, checksums verified
```
Then the notebooks in order. Notebooks 01 to 03 need only a CPU.
Before notebook 04 (spectrograms about 1 hour, CNN about 1 hour per seed on a CPU):
```bash
python src/make_melspecs.py --meta-dir data/fma_metadata --audio-dir data/fma_small --out data/mels
python src/cnn.py --mels data/mels --out results/cnn --seeds 0 1 2
python src/cnn.py --mels data/mels --out results/cnn_whole --seeds 0 --whole    # optional: whole clips, about 5 hours on a CPU
```
Before notebook 05 (about 1 hour on a CPU):
```bash
python src/make_audio_cache.py --meta-dir data/fma_metadata --audio-dir data/fma_small --out data/audio22k
python src/make_embeddings.py --cache data/audio22k --model mn10_as --out data/embeddings
```

## Notebooks
| Notebook | What it answers |
|---|---|
| `01_data` | What is one example, how much data is there, and who made the music? |
| `02_baselines` | L1 logistic regression and an RBF kernel SVM on the 518 precomputed features: test accuracy, confusion matrices, which feature families matter. Extra: double descent with random features. |
| `03_artist_split` | Sub-question: how much does the artist affect the score? Cross-validation with random folds vs folds that keep each artist together, and how much one artist moves the official test score. |
| `04_cnn` | A small CNN on log-mel spectrograms, compared with the SVM; also training on 3-second crops vs whole clips. |
| `05_pretrained` | Sub-question: do features from a bigger network help? Logistic regression on features from a network pretrained on AudioSet. |

## Results (official test set, 800 clips)
95% intervals resample artists (see Notes). Chance is 12.5%.

| Model | Test accuracy | 95% interval |
|---|---|---|
| Nearest centroid (floor) | 40.9% | 33.3 to 50.1 |
| L1 logistic regression, 518 features | 43.9% | 34.1 to 54.7 |
| RBF kernel SVM, 518 features | 48.0% | 39.0 to 58.2 |
| CNN on 3-second crops, 3 runs averaged | 50.2% | 41.3 to 62.0 |
| CNN on whole clips, 1 run | 53.6% | 44.8 to 64.5 |
| Logistic regression on a pretrained AudioSet network | 59.8% | 49.4 to 71.6 |

Paired differences on the same test clips: SVM minus L1 +4.1 (1.3 to 7.2); crop CNN minus SVM +2.2 (-3.4 to 7.1);
whole-clip CNN minus crop CNN (same seed) +3.6 (0.9 to 6.7); pretrained minus SVM +11.7 (6.2 to 16.5).
With 5-fold cross-validation on all 7,994 clips, the SVM scores 60.9% when folds are random but 54.1% when each
artist stays in one fold (notebook 03).

## Figures and tables
Saved copies of the notebook outputs, so they can be viewed on GitHub without running anything.

| File | What it shows |
|---|---|
| `results/figures/summary_test_accuracy.png` | test accuracy and artist intervals for every model (one chart) |
| `results/figures/01_one_example.png` | one clip as a waveform, a log-mel spectrogram and its features |
| `results/figures/01_artists_per_genre.png` | how few artists make up each genre's test clips |
| `results/figures/02_lasso_path.png` | L1 path: validation accuracy, features used, which families enter first |
| `results/figures/02_confusion.png`, `04_confusion.png`, `05_confusion.png` | which genres get confused, per model |
| `results/figures/02_double_descent.png` | extra: double descent with random features |
| `results/figures/03_random_vs_artist_folds.png` | cross-validation with random folds vs artist folds |
| `results/figures/04_training_curves.png`, `04_whole_vs_crops_loss.png` | CNN training curves; crops vs whole clips |
| `results/tables/*.csv` | the numbers behind each table in the notebooks (file names start with the notebook number) |

## Explorations
`explorations/` holds side experiments (calibration and conformal sets, more class methods, a close look at the
test set, sequence models, a VAE, a diffusion model). They are optional and come after the five notebooks above.
See `explorations/README.md`.

## Code
| File | What it does |
|---|---|
| `src/fma.py` | loads the FMA files, the official split, standardization, confusion-matrix plot |
| `src/stats.py` | accuracy intervals and model comparisons that resample whole artists; cross-validation by artist |
| `src/make_melspecs.py` | mp3 to log-mel spectrograms |
| `src/cnn.py` | the CNN and its training loop |
| `src/make_audio_cache.py`, `src/make_embeddings.py` | decoded audio and pretrained-network features for notebook 05 |

## Notes
- All intervals resample artists, not clips, because clips by one artist are not independent.
- The official test set was scored more than once while the project was developed.
- The pretrained network was trained on AudioSet, whose labels include some music genres.
