# Music genre prediction from raw audio (S&DS 665 final project)

Team: Adrien de Botton, Hunter Gould, Sean Salvador.
Data: FMA (github.com/mdeff/fma), `fma_small` (8 balanced genres, 8,000 x 30 s clips), official artist-filtered split.

## What the course asks for (lectures/project-proposals.pdf in the course repo, version of Oct 26)
- **Due:** Monday Dec 21, **5:30 pm, hard deadline**. Project replaces a final exam and is 15% of the grade; "if submitted and shows significant effort, full points".
- **Main text: at most 3 pages, no AI used to write the text.** Sections: 1 title, 2 group members, 3 problem statement, 4 data used, 5 methods and approach, 6 results and conclusions, 7 statement on AI use.
- **Supplement/appendix:** encouraged, any length, AI allowed (figures, tables, derivations, code details).
- Submission channel isn't stated in the slides (proposal went to Gradescope; check Canvas / Ed).

## Quick start
```bash
git clone -b sean-salvador https://github.com/SeanSalvador2/iml-project.git && cd iml-project
module load miniconda                                # on Yale's Bouchet; skip on a laptop
conda create -y -n iml python=3.11 notebook jupyterlab && conda activate iml
pip install -r requirements.txt
ycrc_conda_env.sh update                             # Bouchet only: shows "iml" in OnDemand Jupyter
bash scripts/download_data.sh data --audio           # metadata 342 MiB + fma_small 7.2 GiB, sha1-checked
python src/make_melspecs.py --meta-dir data/fma_metadata --audio-dir data/fma_small --out data/mels --workers 8
```
The last line builds the log-mel spectrograms once (about 2.6 GB) for notebooks 04 to 07; run it in a terminal
inside your Jupyter session. Then open the notebooks in Jupyter. On Bouchet: https://ood-bouchet.ycrc.yale.edu,
start Jupyter with the `iml` environment, partition `day` with no GPU for notebooks 01 to 03 and partition `gpu`
with 1 GPU for 04 to 07 (a course account uses `education` and `education_gpu`).

Every script was smoke-tested end to end on synthetic data in the exact FMA file format (`src/make_synthetic.py`). **No real FMA numbers have been produced yet**: the FMA download host is not reachable from the environment where this was built, so the first real run happens on the cluster.

## Running on Google Colab
Open a notebook with its badge, then run its **Setup** cell first. On Colab that cell copies this repo onto the Colab
machine, installs the few packages Colab lacks, and gets the data (`src/colab.py`). On Bouchet or a laptop the cell
does nothing.

- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/00_data_dictionary.ipynb) `00_data_dictionary`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/01_explore_data.ipynb) `01_explore_data`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/01b_data_story.ipynb) `01b_data_story`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/02_baselines.ipynb) `02_baselines`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/03_artist_leakage_and_other_labels.ipynb) `03_artist_leakage_and_other_labels`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/03b_artist_grouped_cv.ipynb) `03b_artist_grouped_cv`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/04_cnn_and_sequence_models.ipynb) `04_cnn_and_sequence_models`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/05_vae.ipynb) `05_vae`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/06_trust_and_stats.ipynb) `06_trust_and_stats`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/07_diffusion_optional.ipynb) `07_diffusion_optional`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/08_more_class_methods.ipynb) `08_more_class_methods`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/09_test_set_autopsy.ipynb) `09_test_set_autopsy`
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeanSalvador2/iml-project/blob/sean-salvador/notebooks/10_pretrained_embeddings.ipynb) `10_pretrained_embeddings`

**One-time steps (the repo is private):**
1. The first time a badge opens, Colab asks to connect to GitHub. Allow it and tick "include private repos".
2. On GitHub, make a fine-grained personal access token with read-only "Contents" access to this one repo.
3. In Colab, open the key icon (Secrets) on the left, add a secret named `GITHUB_TOKEN` with that token, and turn on
   notebook access. Secrets stay with your Google account, so this is once, not per notebook.

**Where the data goes.** The Setup cell asks to connect Google Drive and keeps the downloads in
`MyDrive/fma_cache` (metadata zip 342 MiB, audio zip 7.2 GiB, so the free 15 GB of Drive is enough), then unzips onto
the Colab machine's own disk, which is wiped when the session ends. Figures and tables go to `MyDrive/iml-results`.
Each notebook's Setup cell gets only what it needs:

| notebooks | `AUDIO` | `MELS` | first time | later sessions |
|---|---|---|---|---|
| 02, 03, 06, 08, 09, 10 | `None` | `False` | metadata only, about a minute | seconds |
| 01 | `"sample"` | `False` | metadata + audio zip, then 25 clips per genre unzipped | about a minute |
| 04, 05, 07 | `None` | `True` | audio zip, then all spectrograms are made once (about an hour) and saved to Drive | copy 2.6 GB from Drive, a few minutes |

Download speed from the FMA server varies; expect roughly 5 to 20 minutes for the 7.2 GiB zip. You can also download `fma_metadata.zip` and `fma_small.zip` yourself (links in the FMA repo's README) and put them in `My Drive/fma_cache` (or in `data/` for `scripts/download_data.sh`): they are checksum-checked and used without downloading again. Use a GPU runtime
(Runtime > Change runtime type) for 04, 05 and 07. Free Colab gives about 12 GB of RAM, about 100 GB of disk, and
disconnects after about 90 minutes idle or 12 hours total, so save results to Drive.

## Files
| File | What it does |
|---|---|
| `scripts/download_data.sh` | Official download + sha1 check (`--audio` also gets fma_small) |
| `src/fma_data.py` | Loads tracks.csv / features.csv (518 librosa features = 74 base dims x 7 stats), official split, feature groups and named feature sets |
| `src/baselines.py` | L1 logistic regression path, RBF/poly kernel SVM, random Fourier features; test metrics, confusion matrices, lasso path by feature group, group permutation importance |
| `src/colab.py` | Colab setup: installs what is missing, downloads to Drive once with sha1 check, unzips, makes spectrograms once |
| `src/listen.py` | Play clips and plot waveform, log-mel, chroma and MFCC (notebook 01) |
| `src/nb_common.py` | Shared notebook helpers: config from env vars, metadata loading, confusion plots, artist-level bootstrap |
| `results/reference/hunter/` | Hunter's saved real results (test-set predictions of 11 models, audits), copied from his branch for notebook 09; see the README there |
| `src/artist_stats.py` | Artist-aware statistics: split composition and effective number of artists, naive vs cluster-robust (artist-level) standard errors, design effect, artist bootstrap, leave-one-artist-out, paired artist-bootstrap differences, genre vs artist variance shares, nearest-neighbour checks, grouped out-of-fold scores, temperature scaling and ECE, beta-binomial fit, artist-weighted conformal sets |
| `src/make_synthetic.py` | Fake FMA-format metadata (and optional mp3s) for smoke tests; numbers on it mean nothing |
| `src/make_melspecs.py` | mp3 -> log-mel (sr 22050, n_fft 2048, hop 512, 128 mels, 128 x 1292), written straight to disk so it never holds all clips in memory; skips the 6 known-bad clips and says loudly if any other clip was skipped; `<split>_y.csv` has track_id, genre, artist_id |
| `src/cnn.py` | Short-chunk CNN (5 conv blocks), random 3 s crops + SpecAugment, clip-level averaging over crops. A fixed number of epochs and several seeds (no checkpoint picking on validation); saves per-crop scores and embeddings for every clip; test is scored only with `--score-test`; Grad-CAM frequency profiles per genre on validation clips, at most 2 per artist. `--oof-fold k` trains on 4 of 5 artist-grouped folds of all clips and scores the fifth (same folds as notebook 03b), `--oof-merge` joins the folds |
| `src/pretrained_embeddings.py` | Runs every clip once through a frozen pretrained network and saves the embedding: `--model effnet` (Discogs-EffNet through ONNX Runtime, Hunter's route), `panns` (CNN14), `mert` (MERT-v1-95M, all 13 layers), `clap` (LAION-CLAP music, plus zero-shot genre scores from text prompts). Needs internet once for the weights, or `--checkpoint`; `--standin` uses random weights to test the pipeline. Extra packages: `pip install onnxruntime panns_inference transformers nnAudio` (only for the models you run) |
| `src/make_audio_cache.py` | Decodes every mp3 once with ffmpeg and stores the waveforms as one int16 array per split (about 10 GB), so later steps never decode again |
| `src/make_embeddings.py` | A small pretrained network that runs on a CPU: MobileNetV3 trained on AudioSet (EfficientAT, weights from its GitHub release). Reads the audio cache, writes 960-number embeddings and the 527 AudioSet label scores in the same layout as `pretrained_embeddings.py`, so notebook 10 picks both up. About 45 minutes for fma_small on one core |
| `src/make_listening_sheet.py` | Human baseline: draws 10 clips per genre with at most one per artist, writes 3 s and 30 s excerpts under neutral file names plus answer sheets, then scores the filled-in sheets (accuracy with exact intervals, agreement between listeners, paired comparison with a model) |

## Notebooks (`notebooks/`)
Teaching-style starter notebooks that reuse `src/`. They read the data from the repo's `data/` folder and write
figures and tables to `results/notebooks/`. To use other folders, set `FMA_META`, `FMA_AUDIO`, `FMA_MELS` and
`RESULTS` before starting Jupyter.
`QUICK=1` shrinks every grid and epoch count for a smoke test.

| Notebook | What it covers |
|---|---|
| `00_data_dictionary.ipynb` | slow walk through the raw files: every column of tracks.csv, which column is the target, what the 518 features are (74 x 7), their scales and skew, the genre tree, how X and y line up, a preprocessing checklist with code, one clip as audio and spectrogram, and what goes into each model |
| `01_explore_data.ipynb` | listen to clips and look at their waveforms and spectrograms (by genre, artist or track id), files, split, artists per genre, other labels (sub-genres, listens, dates, Echonest), the 518 features, correlation and graphical lasso, PCA and t-SNE |
| `01b_data_story.ipynb` | the data before any model, in the order a reader asks: the task in one picture, counts, who made the music (artists per split and genre, effective number of artists), what the labels mean (sub-genres, genre neighbours in full FMA, duplicates), what the 518 numbers measure and whether song length leaks in, which columns know genre vs artist (ANOVA shares), genre distances (centroids, LDA vs PCA, nearest neighbours with and without the same artist), train vs test shift, and naive vs artist-level error bars |
| `02_baselines.ipynb` | floors, converged L1 logistic regression path with a one-SE choice, ridge, RBF and polynomial SVM, random features and a double-descent curve, MLP, then one single look at test with naive and artist-level intervals, confusion matrices, paired artist-bootstrap comparison, feature-set ablation, group permutation importance (on validation) |
| `03_artist_leakage_and_other_labels.ipynb` | random vs artist-grouped CV (leakage gap), artist probes, erasing artist directions by projection, mixed-model variance shares, other targets (sub-genre, listens, year, Echonest) |
| `03b_artist_grouped_cv.ipynb` | a second ruler: 5-fold cross-validation grouped by artist over all 7,994 clips with settings fixed in advance; leakage gap (random vs album vs artist folds); paired model ranking; beta-binomial test that errors cluster by artist (accuracy on a new artist); temperature scaling and reliability; conformal sets calibrated across artists, with coverage per artist and per genre; saves out-of-fold scores |
| `04_cnn_and_sequence_models.ipynb` (GPU) | short-chunk CNN on log-mels with 3 seeds and a fixed number of epochs, per-crop scores and embeddings saved, how many seconds the model needs, CRNN (CNN + GRU) and a small transformer over 10 chunks, the order test three ways (shuffle at test time, train on shuffled chunks, no positional embedding) with paired artist-level intervals, Grad-CAM and band occlusion on validation clips spread over artists, per-genre HMMs against the same model with frames shuffled, then one look at test |
| `05_vae.ipynb` (GPU) | convolutional VAE on 3 s crops, ELBO, latent PCA, genre and artist probes on the codes, interpolation between genres, held-out-genre novelty score, Griffin-Lim audio |
| `06_trust_and_stats.ipynb` | calibration and temperature scaling, conformal prediction sets (LAC, APS), FGSM and PGD robustness, likelihood-ratio tests vs artist bootstrap, Poisson and negative-binomial GLMs for listens with splines |
| `07_diffusion_optional.ipynb` (GPU, optional) | small class-conditional DDPM with classifier-free guidance on 64 x 64 crops, scored by the notebook 04 CNN |
| `08_more_class_methods.ipynb` | five small CPU experiments on the 518 descriptors, training and validation only: song length as a shortcut, a sparse graph per genre used as a classifier (graphical lasso vs LDA vs QDA), kernel smoothing read as attention over training artists plus Gaussian-process variance, clips-vs-artists learning curves, and the tuning lottery (how often each SVM setting wins when validation artists are resampled) |
| `09_test_set_autopsy.ipynb` (real results, saved with outputs) | takes the 800 official test clips apart using Hunter's saved predictions (`results/reference/hunter/`): who is in the test set, naive vs artist-level error bars four ways, per-artist accuracy and leave-one-artist-out, per-genre recall with artist-level intervals next to the published numbers, paired model gaps (artist bootstrap vs McNemar, Holm), error overlap, oracle, voting and stacking, the validation-to-test drop, the pretrained row, a second test set of fma_medium artists, duplicates and shared albums, and what a better test set would look like. Needs no data download and no GPU |
| `10_pretrained_embeddings.ipynb` | frozen pretrained embeddings from `src/pretrained_embeddings.py` as a fixed feature map: linear probe (penalty chosen by artist-grouped CV inside training) and Hunter's RBF SVM recipe, MERT layer by layer, CLAP zero-shot, kernel mean with the descriptors, artist-grouped CV over all clips with the leakage gap and new-artist accuracy, then one look at test with artist-level intervals and paired differences against the descriptor SVM |

All notebooks were run top to bottom on fake data in the FMA file format (`python src/make_synthetic.py data/fake_meta --n 800 --audio-dir data/fake_audio`). Notebook 09 is the exception: it runs on real saved predictions. Notebook 10 was tested with random-weight stand-in embeddings (`--standin`), so its code path is checked but the real pretrained weights have not been loaded here.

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
