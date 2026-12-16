# Music genre classification on FMA-small

Adrien de Botton · Hunter Gould · Sean Salvador

Intermediate Machine Learning · Fall 2026

**Start with the [team guide](GUIDE.md).** It follows one clip through the code, explains each fit and shows how to check the numbers. The core comparison uses three classifiers on eight genres. The artist check tests how the split affects evaluation. Notebook 05 is optional and stays out of the three-model table.

| Open in order | What to do | Inputs |
|---|---|---|
| [01 · Data](notebooks/01_data.ipynb) | Inspect a waveform and spectrogram, verify the split and count artists | Metadata. MP3s enable the audio cells |
| [02 · Baselines](notebooks/02_baselines.ipynb) | Fit L1 logistic regression and a Gaussian kernel SVM on the 518 descriptors | Metadata |
| [03 · Artist split](notebooks/03_artist_split.ipynb) | Compare random and artist-grouped folds, then check the influence of the largest test artist | Metadata and 02 predictions |
| [04 · CNN](notebooks/04_cnn.ipynb) | Inspect training curves, average crop probabilities and compare all three models | Metadata, 02 predictions and three trained runs |
| [05 · Optional pretrained features](notebooks/05_pretrained.ipynb) | Reproduce the separate EfficientAT check | Additional weights, audio cache and 02 predictions |

## Inspect the run without installing anything

[Track counts](reference/01_split_counts.csv) · [Artist counts](reference/01_artist_counts.csv) · [L1 path](reference/02_lasso_path.png) · [SVM grid](reference/02_svm_grid.csv) · [Baseline accuracy](reference/02_test_accuracy.csv) · [Paired comparison](reference/02_paired.csv) · [Track predictions](reference/02_test_predictions.csv) · [Artist folds](reference/03_random_vs_artist_folds.csv)

![One training clip displayed as a waveform, a log-mel spectrogram and standardized audio descriptors](reference/01_one_example.png)

Training track 255, “We Want to be Old” by Bird Names. The plots transform the [FMA](https://github.com/mdeff/fma) clip and descriptors. The example is shared under [CC BY-NC-SA 3.0 US](https://creativecommons.org/licenses/by-nc-sa/3.0/us/).

The [reference folder](reference/) contains full-split checks from 01–03. No full CNN or pretrained scores are included. The audio workflow was checked on 96 real clips with shortened training. Those outputs are excluded. Use 04 with complete runs to generate `results/tables/04_model_comparison.csv`. Earlier work used the official test split, so treat comparisons as exploratory.

## Run from a fresh checkout

Use Python 3.12 in a project environment. Run these commands from the repository root. The [guide](GUIDE.md#setup) also covers PyCharm, Jupyter and existing local files.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/download_data.py
jupyter lab
```

Open 01–03 and run each from the top in a fresh kernel. For audio, run these commands in another terminal using the same environment. Training can overlap the baseline work if resources allow.

```bash
python scripts/download_data.py --audio
python src/make_melspecs.py --meta-dir data/fma_metadata --audio-dir data/fma_small --out data/mels --workers 4
python src/cnn.py --mels data/mels --out results/cnn --seeds 0 1 2 --workers 0
```

Then run 04. Keep the archives, audio, arrays, model files and generated results local. Clear notebook outputs before committing, especially embedded audio.
