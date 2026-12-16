# Explorations

Side experiments. They are not needed for the main results: the main line is the five notebooks in `notebooks/`.
These are kept so the team can look at other ideas from the course.

Run them from inside this folder (`cd explorations`), after the core notebooks. They use the same `data/` folder
as the core notebooks and their own helper code in `explorations/src/`.
Notebook 06 also needs `pip install statsmodels`.

| Notebook | What it tries | Needs | Status |
|---|---|---|---|
| `06_trust_and_stats` | calibration, conformal prediction sets, adversarial examples, likelihood-ratio tests | CPU, `data/fma_metadata` | has outputs from real data |
| `08_more_class_methods` | more methods from class on the 518 features | CPU, `data/fma_metadata` | has outputs from real data |
| `09_test_set_autopsy` | a close look at the official test set using Hunter's saved predictions (`reference/hunter/`) | CPU | has outputs |
| `04_cnn_and_sequence_models` | the CNN again plus sequence models (GRU and others) on spectrograms | GPU, `data/mels` | not yet run on real data |
| `05_vae` | a variational autoencoder on spectrograms | GPU, `data/mels` | not yet run on real data |
| `07_diffusion_optional` | a small diffusion model on spectrograms | GPU, `data/mels` | not yet run on real data |

Notes
- The numbers here come from older settings and do not always match the core notebooks. Use the core notebooks for the report table.
- Set `QUICK=1` before starting Jupyter to make every notebook run a small, fast version first.
- `data/mels` is made by `python src/make_melspecs.py` (see the main README).
