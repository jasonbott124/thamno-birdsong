"""
04b_log_distance_check.py  --  Thamno-2026 / Keitt analysis (2026-12-14)

Robustness check for 04_species_mrm.py. In a 2-D resistor network, resistance distance grows
roughly with the LOG of geographic distance, so "resistance explains song better than distance"
could only mean "song distance saturates with distance". Here the geographic covariate is
log(1 + geo_km) instead of geo_km:

    song ~ resist + log1p(geo)   (all z-scored within species)  -> S_resist_partial_log
    song ~ log1p(geo)                                            -> S_loggeo, R2_loggeo

One-sided permutation p (N_PERM = 9999, recordings shuffled), BH across species.
Main combination only (BirdNET Euclidean, R_MAX 1000) plus R_MAX 100.

Output: OUT/models/log_distance_check.csv and a summary line in log_distance_check.txt
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("THAMNO_ROOT") or next(
    (p for p in Path(__file__).resolve().parents if (p / "data").is_dir() and (p / "output").is_dir()),
    Path.home() / "Desktop" / "Thamno-2026"))      # the Thamno-2026 folder
OUT = Path(os.environ.get("THAMNO_OUT", ROOT / "output" / "run_2026-12-14"))

if (OUT / "CLOUD_RUN.txt").exists():   # never write into the cloud run's folder
    raise SystemExit(f"{OUT} holds the 2026-12-14 cloud run (CLOUD_RUN.txt). Set THAMNO_OUT to a new folder.")
spec = importlib.util.spec_from_file_location("m", Path(__file__).with_name("04_species_mrm.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
N_PERM = 9999


def main():
    rec = pd.read_csv(OUT / "song" / "recordings.csv").query("in_analysis").set_index("id")
    sd = np.load(OUT / "song" / "song_distances.npz")
    cells = pd.read_csv(OUT / "resistance" / "cells.csv")
    cell_pos = {c: k for k, c in enumerate(cells.cell)}
    node_of = pd.read_csv(OUT / "resistance" / "rec_nodes.csv").set_index("id").cell.to_dict()
    rows = []
    for rk in ("R1000", "R100"):
        RD = np.load(OUT / "resistance" / f"resistance_distance_{rk}.npy")
        for k, key in enumerate(sorted({x.split("__")[0] for x in sd.files})):
            ids = sd[f"{key}__ids"]; d = rec.loc[ids]
            pos = np.array([cell_pos[node_of[x]] for x in ids])
            i, j = np.triu_indices(len(ids), 1)
            y = m.z(sd[f"{key}__euclid"]); r = m.z(RD[pos[i], pos[j]].astype(float))
            g = m.z(np.log1p(m.haversine_km(d.lat.values, d.lon.values)))
            X = np.column_stack([r, g])
            obs = np.r_[m.slopes(y, X), m.slopes(y, g[:, None])]
            S = m.squareform(y); rng = np.random.default_rng([0, k]); hits = np.zeros(3)
            for _ in range(N_PERM):
                p = rng.permutation(len(ids)); yp = S[p[i], p[j]]
                hits += np.r_[m.slopes(yp, X), m.slopes(yp, g[:, None])] >= obs
            pv = (hits + 1) / (N_PERM + 1)
            rows.append(dict(species=key.replace("_", " "), raster=rk, S_resist_partial_log=obs[0], p_resist_partial_log=pv[0],
                             S_loggeo_partial=obs[1], S_loggeo=obs[2], p_loggeo=pv[2], r2_loggeo=obs[2] ** 2,
                             cor_resist_loggeo=np.corrcoef(r, g)[0, 1]))
    t = pd.DataFrame(rows)
    for rk, idx in t.groupby("raster").groups.items():
        t.loc[idx, "p_resist_partial_log_bh"] = m.bh(t.loc[idx, "p_resist_partial_log"].values)
        t.loc[idx, "p_loggeo_bh"] = m.bh(t.loc[idx, "p_loggeo"].values)
    t.to_csv(OUT / "models" / "log_distance_check.csv", index=False)
    main_t = pd.read_csv(OUT / "models" / "species_mrm.csv").query("song_metric == 'euclid'")
    lines = []
    for rk, s in t.groupby("raster"):
        mm = main_t[main_t.raster == rk].set_index("species").loc[s.species]
        lines.append(f"{rk}: median cor(resist, log geo) {s.cor_resist_loggeo.median():.3f}; "
                     f"R2 resist > R2 log-geo in {(mm.r2_resist.values > s.r2_loggeo.values).sum()} of {len(s)}; "
                     f"partial resist (given log geo) median {s.S_resist_partial_log.median():.3f}, >0 in {(s.S_resist_partial_log > 0).sum()}, "
                     f"p<0.05 raw {(s.p_resist_partial_log < 0.05).sum()}, BH {(s.p_resist_partial_log_bh < 0.05).sum()}")
    (OUT / "models" / "log_distance_check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
