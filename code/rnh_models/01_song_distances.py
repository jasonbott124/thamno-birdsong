"""
01_song_distances.py  --  Thamno-2026 / Keitt analysis (2026-12-14)

Collects the BirdNET 2.4 embeddings written by birdnet_embed.py (one 1024-d vector per
recording, averaged over 3 s windows where BirdNET hears the labelled species) and computes
pairwise song distances within each species:
    Euclidean distance on the raw embedding (main; Keitt's recommendation)
    cosine distance (comparison; what river_bank_test.py used)

Recording set for the main analysis ("in_analysis"):
    * the recording got at least one target-species window (n_target_windows > 0); recordings
      where BirdNET never heard the labelled species were averaged over all windows by
      birdnet_embed.py (NO_HIT = "all") and are left out here
    * the species has >= MIN_RECS such recordings from >= MIN_SITES sites (site = 0.01 deg)
Recording metadata (recordist, license, URL, quality) is joined from the Xeno-canto pull.

Inputs:  output/genus_clusters/<genus>/embeddings_birdnet.csv, data/xc_metadata/thamnophilidae_amazon.csv
Outputs: OUT/song/recordings.csv           one row per embedded recording (+ in_analysis flag)
         OUT/song/embeddings_birdnet.csv.gz  id + emb_0..emb_1023 for every embedded recording
         OUT/song/song_distances.npz        per species: ids, euclid, cosine (condensed vectors)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

MIN_RECS = 10
MIN_SITES = 5

ROOT = Path(os.environ.get("THAMNO_ROOT") or next(
    (p for p in Path(__file__).resolve().parents if (p / "data").is_dir() and (p / "output").is_dir()),
    Path.home() / "Desktop" / "Thamno-2026"))      # the Thamno-2026 folder
OUT = Path(os.environ.get("THAMNO_OUT", ROOT / "output" / "run_2026-12-14"))

if (OUT / "CLOUD_RUN.txt").exists():   # never write into the cloud run's folder
    raise SystemExit(f"{OUT} holds the 2026-12-14 cloud run (CLOUD_RUN.txt). Set THAMNO_OUT to a new folder.")


def main():
    out = OUT / "song"
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for f in sorted((ROOT / "output" / "genus_clusters").glob("*/embeddings_birdnet.csv")):
        d = pd.read_csv(f)
        d.insert(1, "genus", f.parent.name)
        frames.append(d)
    E = pd.concat(frames, ignore_index=True)
    emb_cols = [c for c in E.columns if c.startswith("emb_")]
    print(f"{len(E)} recordings, {E.species.nunique()} species, {E.genus.nunique()} genera, {len(emb_cols)} dims")
    x = pd.read_csv(ROOT / "data" / "xc_metadata" / "thamnophilidae_amazon.csv", low_memory=False,
                    usecols=["id", "rec", "lic", "q", "type", "url", "date", "cnt", "loc", "playback-used"])
    meta = E.drop(columns=emb_cols).merge(x, on="id", how="left")
    meta["url"] = "https://xeno-canto.org/" + meta.id.astype(str)
    meta["target_hit"] = meta.n_target_windows > 0
    hit = meta[meta.target_hit]
    g = hit.groupby("species").agg(n=("id", "size"), sites=("site", "nunique"))
    ok_sp = g[(g.n >= MIN_RECS) & (g.sites >= MIN_SITES)].index
    meta["in_analysis"] = meta.target_hit & meta.species.isin(ok_sp)
    meta.to_csv(out / "recordings.csv", index=False)
    E[["id"] + emb_cols].to_csv(out / "embeddings_birdnet.csv.gz", index=False, compression="gzip")
    print(f"target-species windows: {int(meta.target_hit.sum())}/{len(meta)}; "
          f"analysis set: {int(meta.in_analysis.sum())} recordings, {len(ok_sp)} species, "
          f"{meta[meta.in_analysis].genus.nunique()} genera")
    Ei = E.set_index("id")
    store = {}
    for sp, d in meta[meta.in_analysis].groupby("species"):
        V = Ei.loc[d.id, emb_cols].values.astype("float64")
        key = sp.replace(" ", "_")
        store[f"{key}__ids"] = d.id.values
        store[f"{key}__euclid"] = pdist(V)
        store[f"{key}__cosine"] = pdist(V, metric="cosine")
    np.savez_compressed(out / "song_distances.npz", **store)
    print(f"wrote {out / 'song_distances.npz'} ({len(ok_sp)} species)")


if __name__ == "__main__":
    main()
