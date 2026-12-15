# Reference results copied from Hunter's branch

These CSV files are **real results on the real FMA data**, produced by Hunter's code (`hunter/` on branch
`hunter-gould`). They are copied here unchanged so that `notebooks/09_test_set_autopsy.ipynb` can run anywhere without
the audio, without `features.csv` and without switching branches. Nothing in this folder was produced by Sean's code.

| Folder | Copied from | What it is |
|---|---|---|
| `head/` | `hunter/reference/*.csv` at commit `e03ddaa` (branch head on Dec 15, 2026) | his current four models: L1 logistic, RBF SVM, SVM on CNN embeddings, kernel mean |
| `34cf72f/` | `hunter/reference/**.csv` at his earlier commit `34cf72f` (folder separators replaced by `_`) | wider model set, the frozen pretrained network (Discogs-EffNet), 30,041 extra training tracks, a second test on fma_medium artists, the duplicate-audio audit, the shared-album audit, ablations, random features |

Main files:
- `head/predictions.csv`, `34cf72f/test_predictions.csv`, `34cf72f/upgrade_frozen_predictions.csv`: one row per
  official test clip (800 rows) with `track_id`, `artist_id`, true `genre` and each model's predicted genre. Hard labels
  only, no probabilities.
- `34cf72f/upgrade_medium_predictions.csv`: 741 fma_medium test clips by artists that are not in fma_small.
- `34cf72f/cnn_duplicates.csv`: clips whose spectrograms are byte-identical. `34cf72f/upgrade_extra_audit.csv`: how
  many training tracks share an album with a held-out track.

To refresh a file: `git show origin/hunter-gould:hunter/reference/predictions.csv > results/reference/hunter/head/predictions.csv`
(and `git show 34cf72f:hunter/reference/test/predictions.csv > .../34cf72f/test_predictions.csv` for the older ones).
