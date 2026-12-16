"""Frozen embeddings of every fma_small clip from a pretrained audio network.

Idea in plain words: take a big network that somebody else trained on a huge amount of audio, run each of our clips
through it ONCE, and keep the vector it computes just before its own output layer (the "embedding"). The network is
never trained on our data ("frozen"). It becomes a fixed feature map phi(x), and we are back to the course's linear
models and kernels on top of it (notebook 10). This is the one change that moved the needle in Hunter's experiments
(+9 points on the official test set, notebook 09), so we want it reproducible in this repo and with other networks.

Models (pick with --model):
  panns    PANNs CNN14, trained on AudioSet tags (Kong et al. 2020). 32 kHz, 2048 numbers per clip.
           pip install panns_inference ; weights (about 330 MB) come from zenodo.org.
  mert     MERT-v1-95M, self-supervised on music (Li et al. 2024). 24 kHz, 13 layers x 768 numbers.
           pip install transformers nnAudio ; weights come from huggingface.co (m-a-p/MERT-v1-95M).
  clap     LAION-CLAP music checkpoint (Wu et al. 2023) through transformers. 48 kHz, 512 numbers per clip. Also
           writes ZERO-SHOT scores: similarity of each clip to the text "This audio is a <genre> song.", which uses
           no training labels at all. Weights come from huggingface.co (laion/larger_clap_music).
  effnet   Discogs-EffNet (Alonso-Jimenez et al. 2022), the network Hunter used, run with ONNX Runtime on CPU.
           16 kHz, 1280 mean + 1280 sd + 400 style activations = 2960 numbers. pip install onnxruntime ; the graph
           (about 18 MB) comes from essentia.upf.edu and is checked against a SHA-256 digest.
           The mel front end and pooling below follow hunter/transfer_audio.py (commit 34cf72f on branch hunter-gould).

Caveat to print next to any result: these networks have heard far more music than fma_small, some of it with
genre-like labels (effnet: 400 Discogs styles; panns: AudioSet tags). Overlap with FMA cannot be ruled out. mert is
self-supervised (no labels), which makes it the cleanest comparison.

Output, one folder per model:  OUT/<model>/<split>_X.npy (clips x numbers), <split>_y.csv (track_id, genre, artist_id),
info.json, and for mert <split>_layers.npy (clips x 13 x 768), for clap <split>_zeroshot.npy (clips x 8 genres).

Usage
  python src/pretrained_embeddings.py --model panns --meta-dir data/fma_metadata --audio-dir data/fma_small --out data/embeddings
  ... --checkpoint /path/to/weights      use weights you downloaded yourself (file for panns/effnet, folder for mert/clap)
  ... --limit 20                         first 20 clips of each split only (smoke test)
  ... --standin                          RANDOM weights of the right shape: tests the whole pipeline with no download.
                                         The numbers it writes are meaningless and info.json says so.
A run can be stopped and restarted: finished splits are skipped and an unfinished split resumes from its last save.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fma_data import BAD_SMALL, load_tracks  # noqa: E402

SPLITS = ["training", "validation", "test"]
GENRES = ["Electronic", "Experimental", "Folk", "Hip-Hop", "Instrumental", "International", "Pop", "Rock"]
# Text prompts for CLAP zero-shot. Fixed here, before seeing any result; do not tune them on validation or test.
PROMPTS = {g: f"This audio is a {g.lower()} song." for g in GENRES}
PROMPTS["International"] = "This audio is an international or world music song."
PROMPTS["Instrumental"] = "This audio is an instrumental song."


def no_weights(what, where, how):
    """One clear message when weights cannot be loaded (the usual reason: this machine cannot reach the host)."""
    raise SystemExit(
        f"\nCould not load the pretrained weights for {what}.\n"
        f"  They are downloaded from {where}, which this machine may not be able to reach.\n"
        f"  Fix: on a machine with internet, {how}\n"
        f"  then copy it here and rerun with --checkpoint <that path>.\n"
        f"  (To test the pipeline without any weights, add --standin: random weights, meaningless numbers.)\n")


def windows(x, sr, seconds):
    """Cut a waveform into consecutive windows of `seconds` (the last partial window is dropped if shorter than half)."""
    n = int(sr * seconds)
    out = [x[i:i + n] for i in range(0, len(x), n)]
    if len(out) > 1 and len(out[-1]) < n // 2:
        out = out[:-1]
    out[-1] = np.pad(out[-1], (0, n - len(out[-1])))
    return np.stack(out).astype(np.float32)


# ---------------------------------------------------------------- backends -------
class Panns:
    name, sr, window = "panns", 32000, 10.0
    url = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"

    def __init__(self, checkpoint, device, standin):
        import torch
        try:
            from panns_inference.models import Cnn14
        except ImportError:
            raise SystemExit("pip install panns_inference   (needed for --model panns)")
        self.torch, self.device = torch, device
        self.model = Cnn14(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000,
                           classes_num=527)
        self.source = "random weights (stand-in)"
        if not standin:
            path = checkpoint or os.path.join(os.path.expanduser("~"), "panns_data", "Cnn14_mAP=0.431.pth")
            if not (os.path.exists(path) and os.path.getsize(path) > 3e8):
                try:
                    from urllib.request import urlretrieve
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    print("downloading CNN14 weights (about 330 MB) from zenodo.org ...", flush=True)
                    urlretrieve(self.url, path)
                except Exception:
                    pass
            if not (os.path.exists(path) and os.path.getsize(path) > 3e8):
                no_weights("PANNs CNN14", "zenodo.org", f"download\n      {self.url}\n    (file name Cnn14_mAP=0.431.pth)")
            self.model.load_state_dict(torch.load(path, map_location="cpu")["model"])
            self.source = path
        self.model.to(device).eval()

    def embed(self, x):
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(windows(x, self.sr, self.window)).to(self.device), None)
        return {"X": out["embedding"].mean(0).cpu().numpy()}             # average the 10 s windows


class Mert:
    name, sr, window, hub = "mert", 24000, 10.0, "m-a-p/MERT-v1-95M"

    def __init__(self, checkpoint, device, standin):
        import torch
        try:
            import transformers
        except ImportError:
            raise SystemExit("pip install transformers nnAudio   (needed for --model mert)")
        self.torch, self.device = torch, device
        if standin:      # a tiny HuBERT-style network with random weights: same inputs and outputs as MERT
            cfg = transformers.HubertConfig(hidden_size=64, num_hidden_layers=3, num_attention_heads=4,
                                            intermediate_size=128, conv_dim=(32,) * 7, num_conv_pos_embeddings=16,
                                            num_conv_pos_embedding_groups=4)
            self.model = transformers.HubertModel(cfg)
            self.proc = transformers.Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=self.sr, do_normalize=True)
            self.source = "random weights (stand-in)"
        else:
            src = checkpoint or self.hub
            try:
                self.model = transformers.AutoModel.from_pretrained(src, trust_remote_code=True)
                self.proc = transformers.Wav2Vec2FeatureExtractor.from_pretrained(src, trust_remote_code=True)
            except Exception as e:
                print("error from transformers:", repr(e)[:500])
                no_weights("MERT-v1-95M", "huggingface.co",
                           f"run\n      huggingface-cli download {self.hub} --local-dir MERT-v1-95M\n"
                           "    (MERT's model code also needs `pip install nnAudio`)")
            self.source = src
            if self.proc.sampling_rate != self.sr:
                raise SystemExit(f"MERT expects {self.proc.sampling_rate} Hz audio, this script resamples to {self.sr}")
        self.model.to(device).eval()

    def embed(self, x):
        w = windows(x, self.sr, self.window)
        inp = self.proc(list(w), sampling_rate=self.sr, return_tensors="pt", padding=True)
        with self.torch.no_grad():
            out = self.model(**{k: v.to(self.device) for k, v in inp.items()}, output_hidden_states=True)
        H = self.torch.stack(out.hidden_states)                         # (layers, windows, time steps, width)
        layers = H.mean(2).mean(1).cpu().numpy()                        # average over time, then over windows
        return {"X": layers.mean(0), "layers": layers}                  # X = average of all layers (a safe default)


class Clap:
    name, sr, window, hub = "clap", 48000, 10.0, "laion/larger_clap_music"

    def __init__(self, checkpoint, device, standin):
        import torch
        try:
            import transformers
        except ImportError:
            raise SystemExit("pip install transformers   (needed for --model clap)")
        self.torch, self.device, self.text = torch, device, None
        if standin:
            cfg = transformers.ClapConfig()
            cfg.text_config.num_hidden_layers = 1; cfg.text_config.hidden_size = 64
            cfg.text_config.num_attention_heads = 2; cfg.text_config.intermediate_size = 64
            self.model = transformers.ClapModel(cfg)
            self.fe = transformers.ClapFeatureExtractor(truncation="rand_trunc", padding="repeatpad")
            self.source = "random weights (stand-in); no tokenizer, so no zero-shot scores"
        else:
            src = checkpoint or self.hub
            try:
                self.model = transformers.ClapModel.from_pretrained(src)
                proc = transformers.ClapProcessor.from_pretrained(src)
            except Exception as e:
                print("error from transformers:", repr(e)[:500])
                no_weights("LAION-CLAP (music)", "huggingface.co",
                           f"run\n      huggingface-cli download {self.hub} --local-dir larger_clap_music")
            self.fe, self.source = proc.feature_extractor, src
            tok = proc.tokenizer(list(PROMPTS.values()), padding=True, return_tensors="pt")
            with torch.no_grad():
                t = self._pooled(self.model.get_text_features(**tok))
            self.text = torch.nn.functional.normalize(t, dim=-1)          # (8 genres, 512), unit length
        if self.fe.sampling_rate != self.sr:
            raise SystemExit(f"CLAP expects {self.fe.sampling_rate} Hz audio, this script resamples to {self.sr}")
        self.model.to(device).eval()

    @staticmethod
    def _pooled(out):                 # newer transformers return an object, older ones the tensor itself
        return out.pooler_output if hasattr(out, "pooler_output") else out

    def embed(self, x):
        # CLAP was trained on 10 s clips; given longer audio its feature extractor cuts a RANDOM 10 s piece.
        # So we cut the 30 s clip into three 10 s windows ourselves and average the three embeddings.
        w = windows(x, self.sr, self.window)
        inp = self.fe(list(w), sampling_rate=self.sr, return_tensors="pt")
        with self.torch.no_grad():
            e = self._pooled(self.model.get_audio_features(**{k: v.to(self.device) for k, v in inp.items()}))
        out = {"X": e.mean(0).cpu().numpy()}
        if self.text is not None:                                         # cosine similarity to each genre prompt
            a = self.torch.nn.functional.normalize(e, dim=-1).cpu()
            out["zeroshot"] = (a @ self.text.T).mean(0).numpy()
        return out


class EffNet:
    """Discogs-EffNet through ONNX Runtime, following hunter/transfer_audio.py."""
    name, sr = "effnet", 16000
    file = "discogs-effnet-bsdynamic-1.onnx"
    url = "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/" + file
    digest = "a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c"
    FFT, HOP, PATCH, N_PATCH = 512, 256, 128, 15

    def __init__(self, checkpoint, device, standin):
        try:
            import onnxruntime as ort
        except ImportError:
            raise SystemExit("pip install onnxruntime   (needed for --model effnet)")
        from scipy.fft import rfftfreq
        # Slaney-spaced, unit-area triangular mel filters, as Essentia's TensorflowInputMusiCNN computes them.
        log_step = np.log(6.4) / 27
        m = np.linspace(0, 15 + np.log(8) / log_step, 98)
        hz = np.where(m < 15, m * (200 / 3), 1000 * np.exp((m - 15) * log_step))[:, None]
        f = rfftfreq(self.FFT, 1 / self.sr)
        left = (f - hz[:-2]) / (hz[1:-1] - hz[:-2]); right = (hz[2:] - f) / (hz[2:] - hz[1:-1])
        self.bank = (np.maximum(0, np.minimum(left, right)) * (2 / (hz[2:] - hz[:-2]))).astype(np.float32)   # (96, 257)
        self.window_fn = np.hanning(self.FFT).astype(np.float32)
        opts = ort.SessionOptions(); opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        if standin:
            self.net = ort.InferenceSession(self._standin_graph(), opts, providers=["CPUExecutionProvider"])
            self.source = "random weights (stand-in)"
        else:
            path = checkpoint or os.path.join("data", "models", self.file)
            if not os.path.exists(path):
                try:
                    from urllib.request import urlretrieve
                    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                    print("downloading the Discogs-EffNet graph from essentia.upf.edu ...", flush=True)
                    urlretrieve(self.url, path)
                except Exception:
                    if os.path.exists(path):
                        os.remove(path)
            if not os.path.exists(path):
                no_weights("Discogs-EffNet", "essentia.upf.edu", f"download\n      {self.url}")
            if hashlib.sha256(open(path, "rb").read()).hexdigest() != self.digest:
                raise SystemExit(f"{path} does not have the expected SHA-256 digest: wrong or damaged file")
            self.net = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
            self.source = path

    @staticmethod
    def _standin_graph():
        """A tiny random ONNX graph with the real graph's input and output names and shapes."""
        try:
            import onnx
            from onnx import TensorProto as T, helper as h, numpy_helper as nh
        except ImportError:
            raise SystemExit("pip install onnx   (only needed for --model effnet --standin)")
        rng = np.random.default_rng(0)
        nodes = [h.make_node("ReduceMean", ["melspectrogram"], ["m"], axes=[1], keepdims=0),
                 h.make_node("MatMul", ["m", "We"], ["embeddings"]),
                 h.make_node("MatMul", ["m", "Wa"], ["a"]), h.make_node("Sigmoid", ["a"], ["activations"])]
        g = h.make_graph(nodes, "standin", [h.make_tensor_value_info("melspectrogram", T.FLOAT, ["b", 128, 96])],
                         [h.make_tensor_value_info("activations", T.FLOAT, ["b", 400]),
                          h.make_tensor_value_info("embeddings", T.FLOAT, ["b", 1280])],
                         [nh.from_array(rng.normal(size=(96, 1280)).astype(np.float32), "We"),
                          nh.from_array(rng.normal(size=(96, 400)).astype(np.float32), "Wa")])
        return h.make_model(g, opset_imports=[h.make_opsetid("", 13)], ir_version=8).SerializeToString()

    def patches(self, x):
        """Waveform at 16 kHz -> 15 evenly spaced patches of 128 frames x 96 log-compressed mel bands."""
        from scipy.fft import rfft
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, self.FFT // 2), self.FFT)[::self.HOP]
        power = np.abs(rfft(frames * self.window_fn, axis=1)) ** 2
        mel = np.log10(1 + 10000 * (power @ self.bank.T))                               # (frames, 96)
        starts = np.linspace(0, len(mel) - self.PATCH, self.N_PATCH).round().astype(int)
        return np.stack([mel[i:i + self.PATCH] for i in starts]).astype(np.float32)

    def embed(self, x):
        tags, hidden = self.net.run(["activations", "embeddings"], {"melspectrogram": self.patches(x)})
        return {"X": np.concatenate([hidden.mean(0), hidden.std(0), tags.mean(0)])}   # 1280 + 1280 + 400


BACKENDS = {"panns": Panns, "mert": Mert, "clap": Clap, "effnet": EffNet}


# ---------------------------------------------------------------- extraction -----
def audio_path(audio_dir, tid):
    s = f"{int(tid):06d}"
    return os.path.join(audio_dir, s[:3], s + ".mp3")


class Decoder:
    """Loads one clip, resampled to what the network expects. Runs in DataLoader workers (decoding is the slow part)."""

    def __init__(self, audio_dir, ids, sr):
        self.audio_dir, self.ids, self.sr = audio_dir, ids, sr

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        import librosa
        try:
            x, _ = librosa.load(audio_path(self.audio_dir, self.ids[i]), sr=self.sr, mono=True, duration=30.0)
            if len(x) < 25 * self.sr or not np.isfinite(x).all():
                return i, None
            return i, x.astype(np.float32)
        except Exception:
            return i, None


def run_split(backend, split, table, a, out):
    import torch
    done_file, part_file = os.path.join(out, f"{split}_X.npy"), os.path.join(out, f"{split}_partial.npz")
    if os.path.exists(done_file) and not a.overwrite:
        print(split, "already done, skipping (use --overwrite to redo)"); return 0
    ids = table.index.to_numpy()[:a.limit] if a.limit else table.index.to_numpy()
    arrays, ok, start = {}, np.zeros(len(ids), bool), 0
    if os.path.exists(part_file) and not a.overwrite:
        with np.load(part_file) as z:
            if len(z["ok"]) == len(ids):
                start, ok = int(z["start"]), z["ok"].copy()
                arrays = {k[4:]: z[k].copy() for k in z.files if k.startswith("arr_")}
                print(split, "resuming at clip", start)
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(Decoder(a.audio_dir, ids, backend.sr), range(start, len(ids))),
                                     batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=lambda b: b[0])
    t0 = time.time()
    for n, (i, x) in enumerate(dl, 1):
        if x is not None:
            for k, v in backend.embed(x).items():
                if k not in arrays:
                    arrays[k] = np.zeros((len(ids),) + v.shape, np.float32)
                arrays[k][i] = v
            ok[i] = True
        if n % a.save_every == 0 or i == len(ids) - 1:
            np.savez(part_file, start=i + 1, ok=ok, **{f"arr_{k}": v for k, v in arrays.items()})
            rate = (time.time() - t0) / n
            print(f"{split}: {i + 1}/{len(ids)} clips, {rate:.2f} s per clip, about {(len(ids) - i - 1) * rate / 60:.0f} min left", flush=True)
    if not ok.any():
        raise SystemExit(f"no clip of the {split} split could be decoded: check --audio-dir {a.audio_dir}")
    for k, v in arrays.items():
        if not np.isfinite(v[ok]).all():
            raise SystemExit(f"non-finite values in {k} for split {split}")
        np.save(os.path.join(out, f"{split}_{k}.npy"), v[ok])
    table.loc[ids[ok], ["genre", "artist_id"]].rename_axis("track_id").to_csv(os.path.join(out, f"{split}_y.csv"))
    os.remove(part_file)
    if (~ok).any():
        print(f"WARNING: {int((~ok).sum())} clips of {split} could not be decoded or are shorter than 25 s:", ids[~ok][:20].tolist())
    return int((~ok).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(BACKENDS))
    ap.add_argument("--meta-dir", required=True); ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True, help="embeddings go to OUT/<model>/")
    ap.add_argument("--checkpoint", default=None, help="weights downloaded by hand (file, or folder for mert/clap)")
    ap.add_argument("--device", default=None); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips of each split (smoke test)")
    ap.add_argument("--save-every", type=int, default=200); ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--standin", action="store_true", help="random weights: tests the pipeline, numbers are meaningless")
    a = ap.parse_args()
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(a.out, a.model); os.makedirs(out, exist_ok=True)
    info_path = os.path.join(out, "info.json")
    if os.path.exists(info_path) and not a.overwrite:        # never mix real and stand-in embeddings in one folder
        old = json.load(open(info_path))
        if old.get("standin") != a.standin or old.get("limit", 0) != a.limit:
            raise SystemExit(f"{out} holds embeddings made with standin={old.get('standin')}, limit={old.get('limit', 0)}; "
                             "use another --out or add --overwrite")

    t = load_tracks(a.meta_dir)
    t = t[t[("set", "subset")] == "small"].drop(index=BAD_SMALL, errors="ignore")
    table = pd.DataFrame({"split": t[("set", "split")], "genre": t[("track", "genre_top")].astype(str),
                          "artist_id": t[("artist", "id")]}, index=t.index)
    backend = BACKENDS[a.model](a.checkpoint, device, a.standin)
    print(f"model {a.model} on {device}; weights: {backend.source}", flush=True)
    if a.standin:
        print("STAND-IN RUN: random weights. The embeddings are meaningless and only test that the pipeline runs.")
    skipped = {s: run_split(backend, s, table[table.split == s], a, out) for s in SPLITS}
    shape = np.load(os.path.join(out, "test_X.npy"), mmap_mode="r").shape
    info = {"model": a.model, "weights": backend.source, "standin": a.standin, "limit": a.limit, "sample_rate": backend.sr,
            "embedding_size": int(shape[1]), "clips_skipped_this_run": skipped, "device": device,
            "written": time.strftime("%Y-%m-%d %H:%M")}
    if a.model == "clap":
        info["zeroshot_prompts"] = PROMPTS
    if a.model == "effnet":
        info["blocks"] = {"embedding_mean": [0, 1280], "embedding_sd": [1280, 2560], "style_activations": [2560, 2960]}
    json.dump(info, open(info_path, "w"), indent=2)
    print("wrote", out, "| embedding size", shape[1])


if __name__ == "__main__":
    main()
