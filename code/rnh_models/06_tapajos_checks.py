"""
06_tapajos_checks.py  --  Thamno-2026 / Keitt analysis (2026-12-14)

Supporting checks on the Tapajós river-bank test (river_bank_test.py, H2), for both feature
sets (librosa, BirdNET cosine), using river_bank_test.py's own song_distance() and mrm()
(imported, unchanged; its xc_banks_map / genus_song_clusters imports are stubbed because
only the statistics are needed here):

  1. Multiple testing: Holm and Benjamini-Hochberg adjusted p values for the river jump
     across the 5 species, per feature set, computed from river_test_<set>.csv.
  2. Distance overlap: same-bank and cross-bank pairs can cover different distance ranges,
     so the "jump" could be extrapolation. Reports both ranges and re-tests on pairs inside
     the overlap only (keep mask on geographic distance).
  3. Different recordists only: pairs recorded by the same person (same gear, habits, often
     same trip) are dropped. Here the recordist labels are permuted together with the songs
     (a mask that moves with the recordings), so the null stays exchangeable.
  4. BirdNET Euclidean instead of cosine (Keitt's metric), all pairs.

Inputs:  output/river_test/Tapajós/{recordings.csv, features_librosa.csv, features_birdnet.csv,
         river_test_librosa.csv, river_test_birdnet.csv}; data/xc_metadata/thamnophilidae_amazon.csv
Outputs: OUT/tapajos/holm_bh.csv, OUT/tapajos/checks.csv, OUT/tapajos/distance_overlap.csv
"""
import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

ROOT = Path(os.environ.get("THAMNO_ROOT") or next(
    (p for p in Path(__file__).resolve().parents if (p / "data").is_dir() and (p / "output").is_dir()),
    Path.home() / "Desktop" / "Thamno-2026"))      # the Thamno-2026 folder
OUT = Path(os.environ.get("THAMNO_OUT", ROOT / "output" / "run_2026-12-14"))

if (OUT / "CLOUD_RUN.txt").exists():   # never write into the cloud run's folder
    raise SystemExit(f"{OUT} holds the 2026-12-14 cloud run (CLOUD_RUN.txt). Set THAMNO_OUT to a new folder.")
CODE = Path(os.environ.get("THAMNO_CODE", ROOT / "code" / "main_workflow"))   # folder holding river_bank_test.py
RIVER = "Tapajós"


def load_rbt():
    sys.path.insert(0, str(CODE))
    sys.modules["xc_banks_map"] = types.SimpleNamespace(MIN_SONGS=5, MIN_SITES=2, BAND_KM=100,
                                                        ROOT=ROOT, OUT=ROOT / "output" / "xc_banks")
    sys.modules["genus_song_clusters"] = types.SimpleNamespace()
    spec = importlib.util.spec_from_file_location("river_bank_test", CODE / "river_bank_test.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def holm(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    adj = np.maximum.accumulate((n - np.arange(n)) * p[o]); out = np.empty(n); out[o] = np.minimum(adj, 1); return out


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; out = np.empty(n); out[o] = np.minimum(adj, 1); return out


def mrm_moving_mask(rbt, blocks):
    """river_bank_test.mrm() logic (species intercepts, permutation within species), but the
    'different recordist' mask is permuted together with the songs.
    blocks = [(song_condensed, geo_km, cross, recordist_labels), ...]"""
    rng = np.random.default_rng(rbt.SEED)
    prep = []
    for ds, dg, cross, rc in blocks:
        n = len(rc); i, j = np.triu_indices(n, 1)
        prep.append((squareform(ds), dg, cross, np.asarray(rc), i, j))

    def fit(perms):
        Y, G, C = [], [], []
        for (S, dg, cross, rc, i, j), p in zip(prep, perms):
            keep = rc[p][i] != rc[p][j]
            y = S[p[i], p[j]][keep]
            Y.append(y - y.mean()); g = dg[keep] / 100; G.append(g - g.mean()); c = cross[keep]; C.append(c - c.mean())
        X = np.column_stack([np.concatenate(G), np.concatenate(C)])
        return np.linalg.lstsq(X, np.concatenate(Y), rcond=None)[0]

    ident = [np.arange(len(b[3])) for b in prep]
    obs = fit(ident)
    hg = hr = 0
    for _ in range(rbt.N_PERM):
        b = fit([rng.permutation(len(x)) for x in ident])
        hg += b[0] >= obs[0]; hr += b[1] >= obs[1]
    ys, cs = [], []
    for S, dg, cross, rc, i, j in prep:
        keep = rc[i] != rc[j]; ys.append(S[i, j][keep]); cs.append(cross[keep])
    y, c = np.concatenate(ys), np.concatenate(cs).astype(bool)
    return dict(b_geo_per_100km=obs[0], b_river=obs[1], jump_pct=100 * obs[1] / y[~c].mean(),
                p_geo=(hg + 1) / (rbt.N_PERM + 1), p_river=(hr + 1) / (rbt.N_PERM + 1),
                pairs=int(len(y)), cross_pairs=int(c.sum()))


def main():
    out = OUT / "tapajos"; out.mkdir(parents=True, exist_ok=True)
    rbt = load_rbt()
    rt = ROOT / "output" / "river_test" / RIVER
    # 1. Holm / BH on the existing per-species results
    hb = []
    for fset in ("librosa", "birdnet"):
        t = pd.read_csv(rt / f"river_test_{fset}.csv")
        t = t[~t.species.str.startswith("ALL")].copy()
        t["p_river_holm"] = holm(t.p_river.values); t["p_river_bh"] = bh(t.p_river.values)
        t["p_geo_holm"] = holm(t.p_geo.values); t["p_geo_bh"] = bh(t.p_geo.values)
        hb.append(t[["feature_set", "species", "b_river", "jump_pct", "p_river", "p_river_holm", "p_river_bh",
                     "p_geo", "p_geo_holm", "p_geo_bh"]])
    pd.concat(hb).to_csv(out / "holm_bh.csv", index=False)
    print(pd.concat(hb).to_string(index=False))

    r = pd.read_csv(rt / "recordings.csv")
    x = pd.read_csv(ROOT / "data" / "xc_metadata" / "thamnophilidae_amazon.csv", low_memory=False, usecols=["id", "rec"])
    r = r.merge(x, on="id", how="left")
    rows, ov = [], []
    for fset, metric in (("librosa", "librosa"), ("birdnet", "birdnet"), ("birdnet", "euclid")):
        f = pd.read_csv(rt / f"features_{fset}.csv")
        cols = ([c for c in rbt.FEATURES if c in f.columns] if fset == "librosa" else [c for c in f.columns if c.startswith("emb_")])
        d = r.merge(f[["id"] + cols], on="id")
        blocks = {"all_pairs_euclid": [], "overlap_only": [], "diff_recordist": []}
        for sp, s in d.groupby("species"):
            s = s.reset_index(drop=True)
            ds = pdist(s[cols].astype(float).values) if metric == "euclid" else rbt.song_distance(s[cols], fset)
            dg = rbt.haversine_km(s.lat.values, s.lon.values)
            side = s.side.values; i, j = np.triu_indices(len(s), 1)
            cross = (side[i] != side[j]).astype(float)
            lo = max(dg[cross == 0].min(), dg[cross == 1].min()); hi = min(dg[cross == 0].max(), dg[cross == 1].max())
            ov.append(dict(feature_set=metric, species=sp,
                           same_bank_km_min=dg[cross == 0].min(), same_bank_km_median=np.median(dg[cross == 0]), same_bank_km_max=dg[cross == 0].max(),
                           cross_bank_km_min=dg[cross == 1].min(), cross_bank_km_median=np.median(dg[cross == 1]), cross_bank_km_max=dg[cross == 1].max(),
                           overlap_lo_km=lo, overlap_hi_km=hi,
                           pairs_in_overlap=int(((dg >= lo) & (dg <= hi)).sum()), pairs=len(dg)))
            if metric == "euclid":
                res = rbt.mrm([(ds, dg, cross, np.ones(len(ds), bool))])
                rows.append(dict(check="BirdNET Euclidean, all pairs", feature_set="birdnet_euclid", species=sp, **res))
                blocks["all_pairs_euclid"].append((ds, dg, cross, np.ones(len(ds), bool)))
                continue
            keep = (dg >= lo) & (dg <= hi)
            if cross[keep].sum() >= 3 and (1 - cross[keep]).sum() >= 3:
                res = rbt.mrm([(ds, dg, cross, keep)])
                rows.append(dict(check="distance overlap only", feature_set=fset, species=sp, **res))
                blocks["overlap_only"].append((ds, dg, cross, keep))
            rc = s.rec.fillna("unknown").values
            res = mrm_moving_mask(rbt, [(ds, dg, cross, rc)])
            rows.append(dict(check="different recordists only", feature_set=fset, species=sp,
                             n_recordists=len(set(rc)), **res))
            blocks["diff_recordist"].append((ds, dg, cross, rc))
        for name, bl in blocks.items():
            if len(bl) > 1:
                res = mrm_moving_mask(rbt, bl) if name == "diff_recordist" else rbt.mrm(bl)
                rows.append(dict(check={"all_pairs_euclid": "BirdNET Euclidean, all pairs",
                                        "overlap_only": "distance overlap only",
                                        "diff_recordist": "different recordists only"}.get(name, name),
                                 feature_set=fset if metric != "euclid" else "birdnet_euclid",
                                 species=f"ALL ({len(bl)} species, species intercepts)", **res))
    tab = pd.DataFrame(rows)
    num = tab.select_dtypes("float").columns
    tab[num] = tab[num].apply(lambda c: c.map(lambda v: float(f"{v:.4g}")))
    tab.to_csv(out / "checks.csv", index=False)
    pd.DataFrame(ov).round(1).to_csv(out / "distance_overlap.csv", index=False)
    print(tab[["check", "feature_set", "species", "b_river", "jump_pct", "p_river", "p_geo", "pairs"]].to_string(index=False))
    print(pd.DataFrame(ov).round(0).to_string(index=False))


if __name__ == "__main__":
    main()
