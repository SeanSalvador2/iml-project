"""Helpers for listening to and looking at fma_small clips inside Jupyter.

Audio plays in the browser through IPython.display.Audio, so this works in Jupyter on a laptop and in
Jupyter on Bouchet OnDemand. Each player embeds the decoded excerpt in the notebook, so clear outputs
before committing a notebook that has many players in it.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Audio, Markdown, display

from nb_common import BAD_SMALL, CFG, GENRES, audio_path, load_genres

SR = 22050


def load_clip(tid, offset=0.0, duration=30.0, sr=SR):
    """Decoded mono audio for one track, or None if the mp3 is missing or broken."""
    import librosa
    if int(tid) in BAD_SMALL:
        return None
    path = audio_path(tid)
    if not os.path.exists(path):
        return None
    try:
        y, _ = librosa.load(path, sr=sr, offset=offset, duration=duration)
    except Exception as e:  # a few mp3s fail to decode
        print(f"track {tid}: could not decode ({type(e).__name__})")
        return None
    return y if len(y) > sr else None


def available(meta):
    """Rows whose mp3 is on disk (on Colab with AUDIO="sample" that is a few clips per genre)."""
    m = meta.drop(index=[i for i in BAD_SMALL if i in meta.index])
    return m[[os.path.exists(audio_path(t)) for t in m.index]]


def pick_clips(meta, genre=None, artist=None, track_ids=None, split=None, n=1, seed=None, on_disk=True):
    """Choose tracks by genre, artist name (substring, any case), explicit ids, and/or split.

    Broken mp3s are skipped, and so are clips not on disk (on_disk=True). seed=None gives a new random draw
    each run; set it to repeat a draw.
    """
    m = available(meta) if on_disk else meta.drop(index=[i for i in BAD_SMALL if i in meta.index])
    if track_ids is not None:
        return m.loc[[t for t in np.atleast_1d(track_ids) if t in m.index]]
    if genre is not None:
        m = m[m.genre == genre]
    if artist is not None:
        m = m[m.artist.str.contains(artist, case=False, na=False, regex=False)]
    if split is not None:
        m = m[m.split == split]
    if len(m) == 0:
        print("no tracks match")
        return m
    return m.sample(min(n, len(m)), random_state=seed)


def _subgenres(row, genre_titles):
    names = [genre_titles.get(g, str(g)) for g in (row.genres_all or [])]
    return ", ".join(n for n in names if n != row.genre) or "none"


def describe(tid, meta, genre_titles=None):
    """One line of metadata for a track."""
    r = meta.loc[tid]
    genre_titles = genre_titles if genre_titles is not None else load_genres().title.to_dict()
    date = r.date_created.date() if pd.notna(r.date_created) else "?"
    return (f"**{tid}** · genre **{r.genre}** · artist {r.artist} · sub-genres: {_subgenres(r, genre_titles)} · "
            f"split {r.split} · online since {date} · listens {r.listens}")


def _features(y, sr, panels):
    import librosa
    out = {}
    if "mel" in panels:
        out["mel"] = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128), ref=np.max)
    if "chroma" in panels:
        out["chroma"] = librosa.feature.chroma_cqt(y=y, sr=sr)
    if "mfcc" in panels:
        out["mfcc"] = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    return out


def _draw(ax, kind, y, sr, F):
    import librosa.display
    if kind == "wave":
        ax.plot(np.arange(len(y)) / sr, y, lw=.3); ax.set_xlim(0, len(y) / sr); ax.set_ylabel("amplitude")
    elif kind == "mel":
        librosa.display.specshow(F["mel"], sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    elif kind == "chroma":
        librosa.display.specshow(F["chroma"], sr=sr, x_axis="time", y_axis="chroma", ax=ax)
    elif kind == "mfcc":
        librosa.display.specshow(F["mfcc"], sr=sr, x_axis="time", ax=ax); ax.set_ylabel("MFCC")
    ax.set_title(kind, fontsize=9)


def clip_card(tid, meta, panels=("wave", "mel", "chroma", "mfcc"), offset=0.0, duration=30.0, genre_titles=None):
    """Metadata, an audio player and plots for one clip."""
    y = load_clip(tid, offset, duration)
    display(Markdown(describe(tid, meta, genre_titles)))
    if y is None:
        print("  (no playable audio for this track: skipped)")
        return
    display(Audio(y, rate=SR))
    F = _features(y, SR, panels)
    fig, axs = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 2.8))
    for ax, kind in zip(np.atleast_1d(axs), panels):
        _draw(ax, kind, y, SR, F)
    fig.tight_layout(); plt.show()


def listen_grid(meta, n_per_genre=2, seed=0, seconds=10.0, offset=10.0, genres=GENRES, split="training"):
    """For each genre: n short excerpts, each with a player and a small log-mel spectrogram."""
    titles = load_genres().title.to_dict()
    for g in genres:
        display(Markdown(f"### {g}"))
        rows = pick_clips(meta, genre=g, split=split, n=n_per_genre, seed=seed)
        fig, axs = plt.subplots(1, max(len(rows), 1), figsize=(4.5 * max(len(rows), 1), 2.4), squeeze=False)
        for ax, tid in zip(axs[0], rows.index):
            y = load_clip(tid, offset, seconds)
            display(Markdown(describe(tid, meta, titles)))
            if y is None:
                ax.set_axis_off(); ax.set_title(f"{tid}: no audio", fontsize=8); continue
            display(Audio(y, rate=SR))
            _draw(ax, "mel", y, SR, _features(y, SR, ("mel",))); ax.set_title(f"{tid}", fontsize=8)
        fig.suptitle(g, fontsize=10); fig.tight_layout(); plt.show()


def compare_genres(meta, g1, g2, n=3, seed=0, seconds=10.0, offset=10.0, split="training"):
    """n clips of g1 next to n clips of g2: players plus spectrograms in two rows."""
    titles = load_genres().title.to_dict()
    fig, axs = plt.subplots(2, n, figsize=(4.2 * n, 5), squeeze=False)
    for r, g in enumerate((g1, g2)):
        display(Markdown(f"### {g}"))
        for c, tid in enumerate(pick_clips(meta, genre=g, split=split, n=n, seed=seed).index):
            y = load_clip(tid, offset, seconds)
            display(Markdown(describe(tid, meta, titles)))
            if y is None:
                axs[r, c].set_axis_off(); continue
            display(Audio(y, rate=SR))
            _draw(axs[r, c], "mel", y, SR, _features(y, SR, ("mel",)))
            axs[r, c].set_title(f"{g} · {tid}", fontsize=8)
    fig.tight_layout(); plt.show()


def mel_only(tid_or_index, M, title=""):
    """Fallback when only the saved log-mels exist (no mp3s): show the image, nothing to play."""
    X, df = M
    i = int(tid_or_index)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.imshow(np.asarray(X[i], dtype=np.float32), origin="lower", aspect="auto", cmap="magma")
    ax.set_title(title or f"track {df.track_id.iloc[i]} · {df.genre.iloc[i]}"); plt.show()
