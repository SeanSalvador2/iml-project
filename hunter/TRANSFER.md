# More FMA training tracks and pretrained audio features

[Scores](reference/upgrade/metrics.csv) · [Paired comparisons](reference/upgrade/paired.csv) · [Predictions](reference/upgrade/frozen_predictions.csv) · [Errors by genre](reference/upgrade/per_genre.csv) · [Artist sensitivity](reference/upgrade/artist_sensitivity.csv)

![Performance against the previous hybrid on the same 800 test tracks](reference/upgrade/improvement.png)

## Reproduction

Run from the repository root using Python 3.12. The original benchmark remains available through [run.py](run.py).

```bash
python -m pip install -r hunter/requirements.txt
python -m unittest discover -s hunter -v
python hunter/upgrade.py --replay
```

Replay joins the new predictions to the recorded test rows using track IDs, checks complete coverage, computes paired intervals and generates PNG and vector PDF plots in `results/transfer_replay`. It needs no model downloads or training.

For a new fit using the official archives, run the following.

```bash
python hunter/upgrade.py --download --workers 4
python hunter/upgrade.py --clip sample.mp3
```

- The full fit verifies the FMA archives and the external ONNX graph. Existing archives in `data/` can be reused. The larger descriptor experiment only needs the metadata archive. The audio experiment reads `fma_small.zip` in place. There is no need to extract thousands of MP3s.
- The clip command uses the selected audio classifier and accepts a recording of at least 25 seconds, using up to 30 seconds from the start. It prints normalized scores over the eight FMA genres. The combined model additionally needs the original 518 FMA descriptors. Do not interpret either score vector as calibrated probabilities.
- Only load the `audio.joblib` artifact trained in your own checkout. Classifier weights, downloaded graph, original audio and embeddings remain local. A full fit writes to `results/transfer` and `results/extra`. Use `--rescore` to rebuild the local comparison from its frozen predictions.
- The recorded run used seven extraction workers and two BLAS threads for fitting. The ONNX sessions each use one CPU thread. Graph inference uses ONNX Runtime 1.24.4. Small differences are possible across decoder and numerical library versions.

## What is being compared

| Key | Model and training data |
|---|---|
| hybrid | Previous [CNN plus descriptor SVM](README.md), using its original predictions |
| small | Class-balanced approximate Gaussian kernel ridge on screened FMA-small descriptors |
| expanded | Same classifier and preprocessing with 30,041 extra training examples |
| transfer | Frozen Discogs-EffNet followed by a supervised audio classifier on FMA-small |
| blend | Validation-selected score average from expanded and transfer |

The original test set was already scored in the first experiment. The new model choices use only training and validation data. Treat the same-test gains as follow-up comparisons. The additional evaluation below checks new artists separately.

### Descriptor branch

[Training counts and exclusions](reference/upgrade/extra/audit.csv) · [Validation comparison](reference/upgrade/extra/validation.csv) · [Final training mix](reference/upgrade/extra/expanded_test_counts.csv)

`extra_fma.py` adds rows whose official subset is medium or large, split is training, and top genre belongs to the original eight. It excludes unknown artist or album IDs, invalid features and overlaps with held-out artists, albums or exact descriptor rows. A fingerprint is a hash of the 518 columns. The additional pool stays fixed. These checks use identifiers and descriptors, never held-out genre labels to fit the model.

The selection cohorts have 6,008 and 36,049 tracks. For the final training plus validation fits, the corresponding sizes are 6,928 and 36,969. The strict album filter removes some tracks even from the original artist-disjoint split because compilations can span multiple artists. Compare small with expanded to measure the effect of adding data under the same procedure.

Each column is transformed using its training empirical quantiles, mapped to normal scores and clipped at ±3. Two Gaussian kernel ridge fits use 192 landmarks per genre and bandwidth multipliers 0.35 and 1.0 divided by the number of columns. This Nyström approximation avoids constructing a dense 36,969 by 36,969 matrix. Inverse-frequency weights give every class equal total training weight. The classifier averages the two score vectors and applies softmax with multiplier 5.

### Frozen audio branch

`transfer_audio.py` resamples to mono at 16 kHz, computes 96 log-compressed Slaney mel bands with a 512-sample Hann window and a 256-sample hop, and takes 15 evenly spaced patches of 128 frames. These patches cover the recording including both ends. The network processes audio only. The supplied style outputs are computed from that waveform.

For each track, the downstream input contains 1,280 embedding means, 1,280 within-track standard deviations and 400 mean style activations. The style vector receives a square-root transform. Each block is centered using training data and normalized to unit length per track. The blocks receive squared-length weights 0.6, 0.2 and 0.2. The two audio fits use 6,002 and 6,922 clips after applying the shared six-file exclusion as well as the stricter cohort screening.

[Validation grid](reference/upgrade/validation.csv) · [Audio confusion counts](reference/upgrade/confusion_transfer.csv) · [Blend confusion counts](reference/upgrade/confusion_blend.csv)

`transfer.py` compares logistic regression on mean embeddings, logistic regression on all three blocks, an RBF SVM on all three blocks and the average of the two pooled classifiers. The logistic penalty parameter is C = 10. The SVM uses C = 3 and gamma = 0.5 on normalized inputs. Pairwise margins are accumulated with opposite signs for the two classes, divided by seven and passed through softmax with multiplier 4. The normalized scores make it possible to blend different models, with a weight specific to these scales.

The selection criterion averages track accuracy with weight 0.75 and mean per-artist accuracy with weight 0.25. Ties favor macro-F1 then less weight on the descriptor model. After selecting the audio classifier, the descriptor weight is chosen from 0, 0.25, 0.50 and 0.75. The selected SVM had 63.375% validation accuracy. Its combination with 75% weight on the descriptor scores reached 66.0%. Only after selection are the models refitted and test predictions combined.

The shared [evaluation code](evaluation.py) uses 5,000 paired artist bootstrap replicates, seed 3650. These intervals condition on the fitted models. They exclude model-selection and training variability. Scores for the 800 test tracks are paired across all methods.

## Model sources

- [FMA](https://github.com/mdeff/fma), Defferrard, Benzi, Vandergheynst and Bresson, *FMA: A Dataset for Music Analysis*, ISMIR 2017.
- [Discogs-EffNet model documentation](https://essentia.upf.edu/models.html#discogs-effnet) and [ONNX metadata](https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.json). Alonso-Jiménez, Serra and Bogdanov, *Music Representation Learning Based on Editorial Metadata from Discogs*, ISMIR 2022.
- Alonso-Jiménez, Bogdanov, Pons and Serra, *Tensorflow Audio Models in Essentia*, ICASSP 2020. The [Essentia model page](https://essentia.upf.edu/models.html) provides attribution and licensing details, including CC BY-NC-SA 4.0. The code downloads the graph from the provider and verifies its SHA-256 digest.

The encoder was trained to predict 400 music styles on an unreleased Discogs dataset with 3.3 million tracks used, according to the model metadata. This is supervised transfer learning. Overlap between that collection and FMA cannot be ruled out. The FMA-only controls do not use those external weights.

## Additional test on other FMA artists

[Secondary scores](reference/upgrade/medium/metrics.csv) · [Paired differences](reference/upgrade/medium/paired.csv) · [Genre composition](reference/upgrade/medium/concentration.csv) · [Track predictions](reference/upgrade/medium/predictions.csv) · [Decode exclusions](reference/upgrade/medium/skipped.csv)

`medium_check.py` uses the official medium-only test rows assigned one of the eight target genres. It removes missing artist or album IDs, nonfinite features and any shared artist, album or exact descriptor fingerprint with the original small dataset or the additional candidate training rows. It does not change any hyperparameters. The older CNN is reused, and the reconstructed original hybrid and expanded descriptor classifiers must reproduce their respective 800 saved test predictions before the new comparison can be scored.

The recorded check read the relevant members of the official FMA-medium archive by byte range, using the ZIP directory and per-member CRC checks. It did not fetch or hash the complete archive. One MP3, 005574, could not be decoded and was removed for every method. The resulting sample lacks Instrumental tracks and is dominated by Rock and Electronic. Compare the methods within this sample, keeping the 800-track balanced evaluation separate. The secondary tables report accuracy without an eight-genre macro-F1.

```bash
python hunter/medium_check.py --replay
```

A fresh run needs the original and upgraded fits as well as a local copy of [fma_medium.zip](https://os.unil.cloud.switch.ch/fma/fma_medium.zip). The reproduction command reads straight from the ZIP.

```bash
python hunter/run.py --download
python hunter/upgrade.py --download
python hunter/medium_check.py --archive data/fma_medium.zip
```
