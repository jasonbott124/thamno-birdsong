"""
04_species_mrm.py  --  Thamno-2026 / Keitt analysis (2026-12-14)

Per species: does song distance (BirdNET embedding) rise with resistance distance
(rivers = high resistance), and does resistance explain song better than plain
geographic distance?

For every species in the analysis set (01_song_distances.py), on all pairs of its recordings,
with song, resistance and geographic distance each z-scored within the species
(so slopes are standardized and comparable across species):

    (a) song ~ resist                 -> S_resist   (standardized slope = Mantel r)
    (b) song ~ geo                    -> S_geo
    (c) song ~ resist + geo           -> S_resist_partial (resistance effect beyond distance)

p values: one-sided permutation tests (N_PERM = 9999; recordings shuffled over positions,
Mantel/MRM style; H: slope > 0). Holm and Benjamini-Hochberg corrections across species
are computed here for each test.
SE of each S: delete-one-recording jackknife (used as measurement error in the brms model).

Combinations run: song metric {euclid (main), cosine} x raster {R1000 (main), R100}.

Also writes the pairwise table for the hierarchical brms model (05_brms_models.R): per
species at most BRMS_MAX_RECS recordings (random, SEED), all their pairs, with the
z-scores computed on the species' full pair set.

Inputs:  OUT/song/{recordings.csv, song_distances.npz}, OUT/resistance/{cells.csv, rec_nodes.csv, resistance_distance_R*.npy}
Outputs: OUT/models/species_mrm.csv, OUT/models/pairs_for_brms.csv, OUT/models/species_for_brms.csv
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform

ROOT = Path(os.environ.get("THAMNO_ROOT") or next(
    (p for p in Path(__file__).resolve().parents if (p / "data").is_dir() and (p / "output").is_dir()),
    Path.home() / "Desktop" / "Thamno-2026"))      # the Thamno-2026 folder
OUT = Path(os.environ.get("THAMNO_OUT", ROOT / "output" / "run_2026-12-14"))

if (OUT / "CLOUD_RUN.txt").exists():   # never write into the cloud run's folder
    raise SystemExit(f"{OUT} holds the 2026-12-14 cloud run (CLOUD_RUN.txt). Set THAMNO_OUT to a new folder.")
N_PERM = 9999          # 999 cannot reach Holm significance for 81 species (min p 0.001 > 0.05/81)
SEED = 0
BRMS_MAX_RECS = 20
MAIN = ("euclid", "R1000")


def haversine_km(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    i, j = np.triu_indices(len(lat), 1)
    a = (np.sin((lat[j] - lat[i]) / 2) ** 2
         + np.cos(lat[i]) * np.cos(lat[j]) * np.sin((lon[j] - lon[i]) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def z(v):
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0


def slopes(y, X):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fit_all(y, r, g):
    """standardized slopes for models a, b, c (inputs already z-scored)."""
    a = slopes(y, r[:, None])[0]
    b = slopes(y, g[:, None])[0]
    c = slopes(y, np.column_stack([r, g]))
    return np.array([a, b, c[0], c[1]])


def holm(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    adj = np.maximum.accumulate((n - np.arange(n)) * p[o])
    out = np.empty(n); out[o] = np.minimum(adj, 1); return out


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(adj, 1); return out


def species_test(song, res, geo, rng):
    n = squareform(song).shape[0]
    i, j = np.triu_indices(n, 1)
    y, r, g = z(song), z(res), z(geo)
    obs = fit_all(y, r, g)
    Ms = squareform(y)
    hits = np.zeros(4)
    for _ in range(N_PERM):
        p = rng.permutation(n)
        hits += fit_all(Ms[p[i], p[j]], r, g) >= obs
    pv = (hits + 1) / (N_PERM + 1)
    # jackknife (delete one recording); z-scores recomputed on the remaining pairs
    jk = np.zeros((n, 4))
    for k in range(n):
        m = (i != k) & (j != k)
        jk[k] = fit_all(z(song[m]), z(res[m]), z(geo[m]))
    se = np.sqrt((n - 1) / n * ((jk - jk.mean(0)) ** 2).sum(0))
    r2_res, r2_geo = obs[0] ** 2, obs[1] ** 2
    r2_both = 1 - ((y - np.column_stack([r, g]) @ obs[2:]) ** 2).sum() / (y ** 2).sum()
    return obs, pv, se, (r2_res, r2_geo, r2_both), np.corrcoef(res, geo)[0, 1]


def main():
    out = OUT / "models"; out.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(OUT / "song" / "recordings.csv")
    rec = rec[rec.in_analysis].set_index("id")
    sd = np.load(OUT / "song" / "song_distances.npz")
    cells = pd.read_csv(OUT / "resistance" / "cells.csv")
    cell_pos = {c: k for k, c in enumerate(cells.cell)}
    node_of = pd.read_csv(OUT / "resistance" / "rec_nodes.csv").set_index("id").cell.to_dict()
    import rasterio
    with rasterio.open(OUT / "resistance" / "resistance_R1000.tif") as src:
        tr, w = src.transform, src.width
    RD = {k: np.load(OUT / "resistance" / f"resistance_distance_{k}.npy") for k in ("R1000", "R100")}
    species = sorted({k.split("__")[0] for k in sd.files})
    rows, pair_frames, sp_rows = [], [], []
    rng0 = np.random.default_rng(SEED)
    for k, key in enumerate(species):
        ids = sd[f"{key}__ids"]
        d = rec.loc[ids]
        pos = np.array([cell_pos[node_of[x]] for x in ids])          # node cell (snapped off rivers in 03)
        i, j = np.triu_indices(len(ids), 1)
        geo = haversine_km(d.lat.values, d.lon.values)
        sp = key.replace("_", " ")
        genus = d.genus.iloc[0]
        for metric in ("euclid", "cosine"):
            song = sd[f"{key}__{metric}"]
            for rk, Rm in RD.items():
                res = Rm[pos[i], pos[j]].astype("float64")
                rng = np.random.default_rng([SEED, k])
                obs, pv, se, r2, rho = species_test(song, res, geo, rng)
                rows.append(dict(species=sp, genus=genus, song_metric=metric, raster=rk,
                                 n_recs=len(ids), n_sites=d.site.nunique(), n_cells=len(set(pos)),
                                 pairs=len(song), max_geo_km=geo.max().round(0),
                                 cor_resist_geo=rho,
                                 S_resist=obs[0], se_resist=se[0], p_resist=pv[0],
                                 S_geo=obs[1], se_geo=se[1], p_geo=pv[1],
                                 S_resist_partial=obs[2], se_resist_partial=se[2], p_resist_partial=pv[2],
                                 S_geo_partial=obs[3], se_geo_partial=se[3], p_geo_partial=pv[3],
                                 r2_resist=r2[0], r2_geo=r2[1], r2_both=r2[2]))
                if (metric, rk) == MAIN:
                    # pairwise table for brms
                    yz, rz, gz = z(song), z(res), z(geo)
                    keep_ids = ids if len(ids) <= BRMS_MAX_RECS else np.sort(rng0.choice(ids, BRMS_MAX_RECS, replace=False))
                    m = np.isin(ids[i], keep_ids) & np.isin(ids[j], keep_ids)
                    pair_frames.append(pd.DataFrame(dict(genus=genus, species=sp, rec_a=ids[i][m], rec_b=ids[j][m],
                                                         song_z=yz[m], resist_z=rz[m], geo_z=gz[m],
                                                         song_euclid=song[m], resist=res[m], geo_km=geo[m])))
        print(f"[{k + 1}/{len(species)}] {sp}: n={len(ids)}", flush=True)
    tab = pd.DataFrame(rows)
    for (metric, rk), idx in tab.groupby(["song_metric", "raster"]).groups.items():
        for t in ("resist", "geo", "resist_partial"):
            tab.loc[idx, f"p_{t}_holm"] = holm(tab.loc[idx, f"p_{t}"].values)
            tab.loc[idx, f"p_{t}_bh"] = bh(tab.loc[idx, f"p_{t}"].values)
    tab.to_csv(out / "species_mrm.csv", index=False)
    pairs = pd.concat(pair_frames, ignore_index=True)
    pairs.to_csv(out / "pairs_for_brms.csv", index=False)
    tab[(tab.song_metric == MAIN[0]) & (tab.raster == MAIN[1])].to_csv(out / "species_for_brms.csv", index=False)
    # summary
    lines = []
    for (metric, rk), t in tab.groupby(["song_metric", "raster"]):
        lines.append(f"{metric} / {rk}: species {len(t)}; "
                     f"S_resist median {t.S_resist.median():.3f}, >0 in {(t.S_resist > 0).sum()}; "
                     f"p_resist<0.05 raw {(t.p_resist < 0.05).sum()}, BH {(t.p_resist_bh < 0.05).sum()}, Holm {(t.p_resist_holm < 0.05).sum()}; "
                     f"p_geo<0.05 raw {(t.p_geo < 0.05).sum()}, BH {(t.p_geo_bh < 0.05).sum()}; "
                     f"partial resist p<0.05 raw {(t.p_resist_partial < 0.05).sum()}, BH {(t.p_resist_partial_bh < 0.05).sum()}; "
                     f"R2 resist > R2 geo in {(t.r2_resist > t.r2_geo).sum()}; "
                     f"median cor(resist, geo) {t.cor_resist_geo.median():.3f}")
    (out / "species_mrm_summary.txt").write_text("\n".join(lines) + f"\nbrms pairs: {len(pairs)}\n")
    print("\n".join(lines)); print(f"brms pairs: {len(pairs)}")


if __name__ == "__main__":
    main()
