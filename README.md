# Music genre prediction from raw audio (S&DS 665 final project)

Team: Adrien de Botton, Hunter Gould, Sean Salvador.
Data: FMA (github.com/mdeff/fma), `fma_small` (8 balanced genres, 8,000 x 30 s clips), official artist-filtered split.

## What the course asks for (lectures/project-proposals.pdf in the course repo, version of Oct 26)
- **Due:** Monday Dec 21, **5:30 pm, hard deadline**. Project replaces a final exam and is 15% of the grade; "if submitted and shows significant effort, full points".
- **Main text: at most 3 pages, no AI used to write the text.** Sections: 1 title, 2 group members, 3 problem statement, 4 data used, 5 methods and approach, 6 results and conclusions, 7 statement on AI use.
- **Supplement/appendix:** encouraged, any length, AI allowed (figures, tables, derivations, code details).
- Submission channel isn't stated in the slides (proposal went to Gradescope; check Canvas / Ed).

## Quick start on Yale's Bouchet cluster
You only need two things: the data in `data/`, and a Jupyter session. The Slurm scripts are optional.
```bash
git clone -b sean-salvador https://github.com/SeanSalvador2/iml-project.git && cd iml-project
bash scripts/setup_bouchet.sh                      # once: conda env "iml", visible in OnDemand Jupyter
bash scripts/download_data.sh data --audio         # metadata 342 MiB + fma_small 7.2 GiB, sha1-checked
sbatch slurm/make_mels.sbatch                      # once: log-mels for notebooks 04 to 07 (CPU job)
```
Then open https://ood-bouchet.ycrc.yale.edu (a course account uses its own `<courseid>.ycrc.yale.edu`), start
**Jupyter**, pick the `iml` environment, and set the partition:
- notebooks 01 to 03: `day` (course account: `education`), 8 CPUs, 32 GiB, no GPU
- notebooks 04 to 07: `gpu` or `gpu_devel` (course account: `education_gpu`) with 1 GPU, 8 CPUs, 48 GiB

No paths to set: the notebooks look in the repo's `data/` folder by default and write to `results/notebooks/`.
Point them elsewhere with the `FMA_META`, `FMA_AUDIO`, `FMA_MELS` and `RESULTS` environment variables.

**When to use `sbatch` instead:** a run longer than your Jupyter session (course OnDemand sessions stop at 6 hours),
or several seeds overnight. `slurm/run_notebook.sbatch` runs any notebook headless and saves it with outputs;
`run_baselines.sbatch` and `run_cnn.sbatch` run the plain scripts in `src/`.
Bouchet GPU partitions never give a GPU unless you ask with `--gpus=1`. Keep data in home or project storage,
not scratch (scratch files are deleted after 30 days).

Every script was smoke-tested end to end on synthetic data in the exact FMA file format (`src/make_synthetic.py`). **No real FMA numbers have been produced yet**: the FMA download host is not reachable from the environment where this was built, so the first real run happens on the cluster.

## Files
| File | What it does |
|---|---|
| `scripts/download_data.sh` | Official download + sha1 check (`--audio` also gets fma_small) |
| `src/fma_data.py` | Loads tracks.csv / features.csv (518 librosa features = 74 base dims x 7 stats), official split, feature groups and named feature sets |
| `src/baselines.py` | L1 logistic regression path, RBF/poly kernel SVM, random Fourier features; test metrics, confusion matrices, lasso path by feature group, group permutation importance |
| `src/nb_common.py` | Shared notebook helpers: config from env vars, metadata loading, confusion plots, artist-level bootstrap |
| `src/make_synthetic.py` | Fake FMA-format metadata (and optional mp3s) for smoke tests; numbers on it mean nothing |
| `src/make_melspecs.py` | mp3 -> log-mel (sr 22050, n_fft 2048, hop 512, 128 mels, 128 x 1292), skips the 6 known-bad clips |
| `src/cnn.py` | Short-chunk CNN (5 conv blocks), random 3 s crops + SpecAugment, clip-level averaging over crops, Grad-CAM frequency profiles per genre |
| `scripts/setup_bouchet.sh` | One-time conda env setup on Bouchet, registered for OnDemand Jupyter |
| `slurm/*.sbatch` | Optional Bouchet jobs: build log-mels, run a notebook headless, script versions of baselines and CNN |

## Notebooks (`notebooks/`)
Teaching-style starter notebooks that reuse `src/`. Paths come from environment variables, so the same notebooks run on the cluster:
```bash
export FMA_META=$PWD/data/fma_metadata FMA_AUDIO=$PWD/data/fma_small FMA_MELS=$PWD/data/mels RESULTS=$PWD/results/notebooks
cd notebooks && jupyter lab        # or: jupyter nbconvert --to notebook --execute --inplace 01_explore_data.ipynb
```
`QUICK=1` shrinks every grid and epoch count for a smoke test. Figures and tables go to `$RESULTS/figures` and `$RESULTS/tables`.

| Notebook | What it covers |
|---|---|
| `01_explore_data.ipynb` | files, split, artists per genre, other labels (sub-genres, listens, dates, Echonest), the 518 features, correlation and graphical lasso, PCA and t-SNE, waveforms and spectrograms |
| `02_baselines.ipynb` | floors, L1 logistic regression path, ridge, RBF and polynomial SVM, random features and a double-descent curve, MLP, confusion matrices, artist-level bootstrap CIs, feature-set ablation, group permutation importance |
| `03_artist_leakage_and_other_labels.ipynb` | random vs artist-grouped CV (leakage gap), artist probes, erasing artist directions by projection, mixed-model variance shares, other targets (sub-genre, listens, year, Echonest) |
| `04_cnn_and_sequence_models.ipynb` (GPU) | short-chunk CNN on log-mels, CRNN (CNN + GRU) and a small transformer over 10 chunks, chunk-shuffle order test, Grad-CAM and band occlusion, saved embeddings, optional per-genre HMMs |

All notebooks were run top to bottom on fake data in the FMA file format (`python src/make_synthetic.py data/fake_meta --n 800 --audio-dir data/fake_audio`), not yet on real FMA.

### What we took from the dataset repo (`mdeff/fma`)
- Sanity check: their `usage.ipynb` gets **46.4%** test accuracy on fma_small with a default RBF SVM on the 140 MFCC features. Notebook 02 reruns that exact recipe first.
- Their `baselines.ipynb` table is on **fma_medium** (16 unbalanced genres), e.g. SVM-RBF 62.9% on all 518 features, so it is context only, not our comparison. Their raw-audio deep models were unfinished.
- Notebook 01 checks the official split (800 / 100 / 100 per genre) and shows sub-genre co-occurrence like their `analysis.ipynb`.
- Conventions we match: `('set','split')` and `('track','genre_top')`, list columns parsed with `ast.literal_eval`, audio path `AUDIO_DIR/123/123456.mp3`, features standardized with training statistics. We do not use their Keras/py3.6 code.

## Plan

### Data and split
- **Use `fma_small` with the official `('set','split')` column** (6,400 / 800 / 800, 100 per genre in val and test). It is artist-filtered, so no artist appears in two splits; a random split leaks artist/album timbre and inflates accuracy. Keep all crops of a clip in one split.
- Tune on validation only; refit on train+val; touch test once per final model.
- fma_medium (16 unbalanced genres, 25k clips) is a stretch goal; use macro-F1 there.

### Features and models
1. **L1-regularized multinomial logistic regression** on the 518 standardized features (course: lasso, L2-L3; standardize, L2 s36). Sweep C = 1/lambda over 14 values, pick lambda on validation, report accuracy vs. sparsity along the path. This is the interpretable model.
2. **Kernel SVM** (Mercer kernels, L5-L6 + MK notes): Gaussian/RBF with bandwidth gamma = k/p, k in {1/8..2}, and C in {0.3..30}; degree-2 polynomial as a second kernel. Bandwidth is the "hidden tuning parameter" (MK section 7).
3. **Random Fourier features + linear model** approximating the RBF kernel, D in {32..8192} (L9 random features). Shows how many random features recover the exact kernel SVM; optional double-descent angle by sweeping D through n = 6,400 with tiny ridge.
4. **CNN on log-mel spectrograms** (L7 neural nets): short-chunk CNN trained on random 3 s crops, test prediction = mean softmax over the ten 3 s crops of each clip. 40 epochs, AdamW + one-cycle LR, label smoothing, SpecAugment masks. Run 3 seeds and report mean +/- sd.
5. **Feature-set ablation** for SVM and L1-LR: MFCC, spectral contrast, chroma, tonnetz, MFCC+contrast, all (mirrors FMA paper Table 6).

### Evaluation
- Test accuracy and **macro-F1**, per-class precision/recall, row-normalized confusion matrices (the proposal's "Type I/II errors" = per-genre false positives / false negatives, i.e. precision and recall in the one-vs-rest sense).
- Bootstrap 95% CI on test accuracy (800 clips -> about +/- 3.5 points), so differences of 1-2 points are not over-read.
- Realistic expectations (published, mostly non-official splits, so rough): FMA paper on fma_medium (16 genres) best 63% with RBF SVM on all features, MFCC alone 61%. On fma_small, feature-based SVM/LR reported around 42-46%; spectrogram CNNs around 51-65%. Experimental and Pop are consistently the hardest genres; Hip-Hop, Rock, Folk the easiest. Chance is 12.5%.

### "Which factors are predictive" (second goal)
- **Lasso path by feature group:** which groups (MFCC/timbre, spectral shape, chroma, tonnetz, energy) enter first as lambda decreases, and how many of the 518 features survive at the chosen lambda.
- **Per-genre coefficients** of the L1 model (e.g. which MFCC means separate Hip-Hop from Folk).
- **Group permutation importance** on test (permute a whole feature group jointly) for L1-LR and the RBF SVM: model-agnostic and comparable across models.
- **Ablation accuracy** per feature set (above).
- **CNN Grad-CAM frequency profiles:** which mel bands drive each genre; check whether they agree with the feature-based story (e.g. low-frequency energy for Hip-Hop/Electronic).

### Stretch ideas (pick at most one or two)
- Group lasso over feature families via block soft-thresholding (extends the iterative soft-thresholding algorithm in Reading 3; group lasso is on L2 s54).
- Multiple-kernel SVM: sum of RBF kernels on separate feature groups (kernel-building rules, MK section 5.1), weights tuned on validation.
- Use the CNN's penultimate-layer embeddings as features for L1-LR / SVM; or late fusion of CNN and SVM probabilities.
- Repeat the best two models on fma_medium.

### Suggested team split (team to confirm)
- **Sean:** cluster runs, data pipeline, CNN (3 seeds), Grad-CAM; owns Methods (CNN) + the supplement's reproducibility section.
- **Adrien:** L1 logistic regression path, coefficients, group permutation importance, feature-set ablation; owns the "what is predictive" results.
- **Hunter:** kernel SVMs, random features sweep, confusion-matrix / per-genre error analysis, bootstrap CIs; owns Results tables and the confusion-matrix figure.
- Everyone writes their own part of the main text (no AI for main text) and the AI-use statement together.

### Schedule (due Mon Dec 21, 5:30 pm)
| Day | Work |
|---|---|
| Mon Dec 14 | Download metadata, run `baselines.py` on all features (first real numbers). Submit CNN job (download + mels + training overnight). Share this plan and split with the team. |
| Tue Dec 15 | Adrien: lasso path + ablations. Hunter: SVM grid + random features. Sean: check CNN curves, launch seeds 1-2. |
| Wed Dec 16 | Permutation importance, per-genre error analysis, draft figures (Sean's TDL report is due today, so light CNN work only). |
| Thu Dec 17 | Grad-CAM profiles; any stretch run goes on the cluster unattended. Freeze the model list. |
| Fri Dec 18 | Results table frozen (after Sean's Linear Models final in the morning). Short team call: agree on the 2-3 findings the paper will make. |
| Sat Dec 19 | Each person writes their sections of the 3-page main text by hand; assemble supplement (figures, tables, hyperparameter grids, code link). |
| Sun Dec 20 | Merge, cut to 3 pages, AI-use statement, rerun code from a clean checkout. |
| Mon Dec 21 | Buffer. Submit before noon; hard deadline 5:30 pm. |

### Main-text skeleton (headings only; the team writes the prose)
1. Title  2. Group members  3. Problem statement  4. Data used (fma_small, official artist-filtered split, features.csv + log-mels)  5. Methods and approach (L1-LR, kernel SVM, random features, CNN; tuning protocol)  6. Results and conclusions (one table: model x {accuracy, macro-F1}; one figure: confusion matrix of best model; one figure: lasso path or group importance)  7. Statement on AI use.
