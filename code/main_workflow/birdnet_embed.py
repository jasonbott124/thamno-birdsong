"""
birdnet_embed.py  --  Thamno-2026

Puts each song into BirdNET's (or Perch's) embedding space: one vector per
recording, saved next to the librosa features so the other scripts can switch
between them (FEATURE_SET in song_vs_geo_distance.py, genus_song_clusters.py,
river_bank_test.py).

Steps, per recording:
  1. Cut the file into the model's windows (BirdNET 3 s, Perch 5 s) and get an
     embedding for each window (BirdNET 2.4: 1024 values).
  2. Keep only windows where the model hears the labelled species
     (TARGET_FILTER): the species is among the window's TOP_K guesses with a
     score >= MIN_SCORE. This drops silence, calls of other birds and noise.
  3. Average the kept windows into one vector per recording.
  If no window passes, NO_HIT decides: "all" averages every window (flagged
  in the n_target_windows column as 0), "drop" leaves the recording out.

Inputs:  data/audio/<genus>/XC<id>.mp3            (downloaded by genus_song_clusters.py)
         output/genus_clusters/<genus>/features.csv (which recordings, and where)
Outputs: output/genus_clusters/<genus>/embeddings_<MODEL>.csv
           id, species, lat, lon, site, n_windows, n_target_windows,
           target_score_mean, emb_0 ... emb_<d-1>

Run from Thamno-2026/code (Anaconda Prompt, env "antbird"):
    pip install birdnet              (BirdNET 2.4; first run downloads the model)
    pip install "birdnet[tf]"        (only for MODEL = "perch"; needs TensorFlow)
    python birdnet_embed.py
Other scripts import embed_files() from here.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd

# =============================================================================
# SETTINGS
# =============================================================================
GENUS = "ALL"              # one genus, a list (["Myrmoborus", "Thamnophilus"]) or "ALL"
                           # ("ALL" = every genus with output/genus_clusters/<genus>/features.csv)
MODEL = "birdnet"          # "birdnet" (BirdNET 2.4, 3 s windows, 1024-d)
                           # or "perch" (Perch v2, 5 s windows; needs TensorFlow)
TARGET_FILTER = True       # keep only windows where the model hears the labelled species
MIN_SCORE = 0.3            # ...with at least this score (BirdNET scores are 0-1, not calibrated)
TOP_K = 10                 # ...among this many top guesses per window
NO_HIT = "all"             # no window passes: "all" = average every window, "drop" = leave out
MAX_MINUTES = 1.0          # embed at most this much of each file (matches MAX_SECONDS = 60
                           # in genus_song_clusters.py)
BANDPASS = (0, 15_000)     # Hz passed to the model (its defaults)
N_WORKERS = 2              # parallel model workers; lower it if memory is tight
SKIP_DONE = True           # skip genera whose embeddings file already exists

_HERE = Path(__file__).resolve().parent
_FOUND = next((p for p in _HERE.parents if (p / "data").exists()), _HERE.parent)   # Thamno-2026/, found from code/ or code/main_workflow/
ROOT = _FOUND if (_FOUND / "data").exists() else Path.home() / "Desktop" / "Thamno-2026"
FEAT_DIR = ROOT / "output" / "genus_clusters"
AUDIO_DIR = ROOT / "data" / "audio"

# =============================================================================


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


WAV_DIR = ROOT / "data" / "audio_wav48"   # decoded copies BirdNET reads (48 kHz mono WAV)
MIN_SECONDS = 1.0                         # shorter or unreadable files are left out


def to_wav(path):
    """Decode an MP3 to a 48 kHz mono WAV (cached). BirdNET's own MP3 reader fails on some
    Xeno-canto files ("invalid number of data points (0)"); librosa reads them. None if unusable."""
    import librosa
    import soundfile as sf
    src = Path(path)
    out = WAV_DIR / src.parent.name / f"{src.stem}.wav"
    if out.exists() and out.stat().st_size > 1000:
        return str(out.resolve())
    try:
        y, _ = librosa.load(src, sr=48_000, mono=True, duration=MAX_MINUTES * 60)
    except Exception as e:
        log(f"    could not decode {src.name}: {e}")
        return None
    if len(y) < MIN_SECONDS * 48_000 or not np.isfinite(y).all():
        log(f"    {src.name}: empty or too short ({len(y) / 48_000:.1f} s); left out")
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, y, 48_000, subtype="PCM_16")
    return str(out.resolve())


_MODEL_CACHE = {}


def load_model(model=MODEL):
    """Load (once) and return the model. BirdNET 2.4 runs on LiteRT, so no TensorFlow."""
    if model in _MODEL_CACHE:
        return _MODEL_CACHE[model]
    import birdnet
    if model == "birdnet":
        try:
            m = birdnet.load("acoustic", "2.4", "tf", library="litert")
        except Exception:                      # older birdnet versions: TFLite via TensorFlow
            m = birdnet.load("acoustic", "2.4", "tf")
    elif model == "perch":
        m = birdnet.load_perch_v2()
    else:
        raise ValueError(f"MODEL must be 'birdnet' or 'perch', not {model!r}")
    _MODEL_CACHE[model] = m
    return m


def _sci(label):
    """'Myrmoborus myotherinus_Black-faced Antbird' -> 'myrmoborus myotherinus'."""
    return str(label).split("_")[0].strip().lower()


def embed_files(paths, species, model=MODEL, target_filter=TARGET_FILTER, min_score=MIN_SCORE,
                top_k=TOP_K, no_hit=NO_HIT):
    """One embedding per file.

    paths:   list of audio paths; species: matching list of scientific names.
    Returns (DataFrame with path, n_windows, n_target_windows, target_score_mean,
             array of shape (n_kept, emb_dim) in the same row order).
    """
    paths = [str(Path(p).resolve()) for p in paths]
    m = load_model(model)
    kw = dict(bandpass_fmin=BANDPASS[0], bandpass_fmax=BANDPASS[1],
              max_audio_duration_min=MAX_MINUTES, n_workers=N_WORKERS, show_stats="minimal")
    log(f"  decoding {len(paths)} files to WAV (cached in {WAV_DIR})")
    wav_of = {p: to_wav(p) for p in paths}
    run = [w for w in wav_of.values() if w]
    log(f"  {model}: embedding {len(run)} files")
    enc = m.encode(run, **kw)
    E, E_mask = enc.embeddings, enc.embeddings_masked[..., 0]           # (files, windows, d), (files, windows)
    row_of = {str(Path(p)): i for i, p in enumerate(enc.inputs)}         # results are sorted; match by value

    if target_filter:
        log(f"  {model}: scoring windows for the labelled species")
        pr = m.predict(run, top_k=top_k, default_confidence_threshold=min_score, **kw)
        ids, probs, pmask = pr.species_ids, pr.species_probs, pr.species_masked
        labels = np.array([_sci(s) for s in pr.species_list])
        prow_of = {str(Path(p)): i for i, p in enumerate(pr.inputs)}
        known = set(labels)
        missing = sorted({s for s in species if s.lower() not in known})
        if missing:
            log(f"  WARNING: not in {model}'s species list (no target filter for these): {', '.join(missing)}")

    rows, vecs = [], []
    for p, sp in zip(paths, species):
        w = wav_of[p]
        i = row_of.get(str(Path(w))) if w else None
        if i is None or E_mask[i].all():
            rows.append(dict(path=p, n_windows=0, n_target_windows=0, target_score_mean=np.nan, ok=False))
            continue
        have = ~E_mask[i]
        keep = have.copy()
        n_hit, score = 0, np.nan
        if target_filter and sp.lower() in known:
            j = prow_of[str(Path(w))]
            valid = ~pmask[j]                                                # masked slots hold undefined ids
            safe = np.where(valid, ids[j], 0).astype(np.int64)
            hit = valid & (labels[safe] == sp.lower())                       # (windows, top_k)
            n = min(len(have), len(hit))
            seg_hit = np.zeros(len(have), bool)
            seg_hit[:n] = hit[:n].any(axis=1) & have[:n]
            n_hit = int(seg_hit.sum())
            if n_hit:
                keep = seg_hit
                best = np.where(hit[:n], probs[j][:n], -np.inf).max(axis=1)   # target score per window
                score = float(best[seg_hit[:n]].mean())
            elif no_hit == "drop":
                rows.append(dict(path=p, n_windows=int(have.sum()), n_target_windows=0,
                                 target_score_mean=np.nan, ok=False))
                continue
        vecs.append(E[i][keep].astype("float64").mean(axis=0))
        rows.append(dict(path=p, n_windows=int(have.sum()), n_target_windows=n_hit,
                         target_score_mean=score, ok=True))
    info = pd.DataFrame(rows)
    V = np.vstack(vecs) if vecs else np.zeros((0, E.shape[-1]))
    info_ok = info[info.ok].drop(columns="ok").reset_index(drop=True)
    log(f"  {model}: {len(info_ok)}/{len(paths)} files embedded; "
        f"{int((info_ok.n_target_windows > 0).sum())} with target-species windows")
    return info_ok, V


def emb_frame(meta, info, V):
    """Join recording metadata (id, species, lat, lon, site, path) with embeddings."""
    emb = pd.DataFrame(V, columns=[f"emb_{k}" for k in range(V.shape[1])]).round(5)
    out = pd.concat([info, emb], axis=1)
    meta = meta.assign(path=[str(Path(p).resolve()) for p in meta.path])
    return meta.merge(out, on="path").drop(columns="path")


def genera(setting):
    if isinstance(setting, (list, tuple)):
        return list(setting)
    if setting.upper() == "ALL":
        return sorted(p.parent.name for p in FEAT_DIR.glob("*/features.csv"))
    return [setting]


def main():
    todo = genera(GENUS)
    if not todo:
        raise SystemExit(f"No features.csv in {FEAT_DIR}; run genus_song_clusters.py first.")
    log(f"{MODEL}: {len(todo)} genera: {', '.join(todo)}")
    for g in todo:
        out = FEAT_DIR / g / f"embeddings_{MODEL}.csv"
        if SKIP_DONE and out.exists():
            log(f"{g}: {out.name} exists, skipped (SKIP_DONE)")
            continue
        f = pd.read_csv(FEAT_DIR / g / "features.csv")
        meta = f[["id", "species", "lat", "lon", "site"]].copy()
        meta["path"] = [AUDIO_DIR / g / f"XC{i}.mp3" for i in meta.id]
        meta = meta[[Path(p).exists() for p in meta.path]]
        if meta.empty:
            log(f"{g}: no audio in {AUDIO_DIR / g}; skipped")
            continue
        log(f"{g}: {len(meta)} recordings")
        info, V = embed_files(list(meta.path), list(meta.species))
        df = emb_frame(meta, info, V)
        df.to_csv(out, index=False)
        log(f"{g}: wrote {out} ({len(df)} rows x {V.shape[1]} dims)")


if __name__ == "__main__":          # guard needed on Windows (the model uses worker processes)
    main()
