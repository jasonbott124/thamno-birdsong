"""
river_bank_test.py  --  Thamno-2026

Hypothesis 2: does song jump across a river?  One river at a time.

For each species recorded on BOTH banks of RIVER, asks whether two songs from
opposite banks differ more than two songs from the same bank AT THE SAME
GEOGRAPHIC DISTANCE. The model, on all pairs of recordings of one species
(multiple regression on distance matrices, MRM; Lichstein 2007):

    song_dist = b0 + b_geo * (geo_km / 100) + b_river * cross_bank

  b_river  = the jump: extra song distance for crossing the river, holding
             distance fixed (in song-distance units; also as % of the mean
             same-bank distance).
  p values = permutation (N_PERM): recordings shuffled over positions, so each
             song keeps its song distances to the others but loses its place
             and bank. One-sided: H2 predicts b_river > 0.

All species together: the same model with a separate intercept per species
(song distances are only compared within a species), permutations within
species.

Steps:
  1. Recordings: usable songs (xc_banks_map.py rules) within BAND_KM of RIVER,
     with the bank from recording_banks.csv (run xc_banks_map.py first).
  2. Species: every species with >= MIN_PER_BANK usable songs from >= MIN_SITES
     sites on each bank (the "testable" rule), or the ones in SPECIES.
  3. At most MAX_PER_BANK recordings per species per bank, spread over sites.
  4. Audio: reuses data/audio/<genus>/; downloads what is missing.
  5. Song space (FEATURE_SETS): "librosa" (the 11 timing + pitch features,
     z-scored within species, Euclidean) and/or "birdnet"/"perch" embeddings
     (cosine). Each feature set is tested separately.
  6. Test per species + pooled; figures.

Outputs: output/river_test/<RIVER>/
  recordings.csv               the recordings used: species, bank, position, distance to river
  features_<set>.csv           cached features / embeddings (re-runs only add new files)
  river_test_<set>.csv         per species + pooled: n per bank, b_geo, b_river, jump %, p values
  pairs_<set>.csv              every pair: species, geo_km, cross_bank, song_dist
  song_vs_geo_<set>.png        per species: same-bank vs cross-bank pairs against distance
  map.png                      the recordings by bank on the river map

Run from Thamno-2026/code:  python river_bank_test.py
Needs: what genus_song_clusters.py needs; + birdnet for embedding feature sets.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

import xc_banks_map as xb
import genus_song_clusters as gsc
from song_vs_geo_distance import FEATURES, haversine_km

# =============================================================================
# SETTINGS
# =============================================================================
RIVER = "Tapajós"          # a name from FOCAL_RIVERS in xc_banks_map.py; "rank" just prints
                           # the rivers ranked by testable species and stops
SPECIES = "ALL"            # "ALL" = every testable species on RIVER, or a list of names
FEATURE_SETS = ["librosa", "birdnet"]   # any of "librosa", "birdnet", "perch"
MIN_PER_BANK = xb.MIN_SONGS  # usable songs needed on EACH bank (default 5)...
MIN_SITES = xb.MIN_SITES     # ...from at least this many sites (default 2)
MAX_PER_BANK = 40          # cap per species per bank (spread across sites, nearest the river first)
MAX_RIVER_KM = xb.BAND_KM  # only recordings this close to the river (<= BAND_KM, 100 km)
UNIT = "recording"         # "recording" or "site" (average recordings at a site)
MAX_PAIR_KM = None         # e.g. 300: only pairs closer than this (compare near neighbours only)
N_PERM = 999
SEED = 0
N_BINS = 6                 # distance bins for the binned means in the figure

OUT = xb.ROOT / "output" / "river_test"
BANKS_CSV = xb.OUT / "recording_banks.csv"

# =============================================================================


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# -----------------------------------------------------------------------------
# 1-3. Recordings
# -----------------------------------------------------------------------------
def load_banks():
    if not BANKS_CSV.exists():
        raise SystemExit(f"{BANKS_CSV} not found. Re-run xc_banks_map.py (it now writes "
                         "recording_banks.csv), then run this again.")
    b = pd.read_csv(BANKS_CSV, low_memory=False)
    return b[b.usable.astype(bool)]


def rank_rivers(b):
    """Rivers by number of testable species, then songs on the weaker banks."""
    per = (b.groupby(["river", "species", "side"])
             .agg(songs=("id", "size"), sites=("site", "nunique")).reset_index())
    ok = per[(per.songs >= MIN_PER_BANK) & (per.sites >= MIN_SITES)]
    both = ok.groupby(["river", "species"]).filter(lambda d: d.side.nunique() == 2)
    weak = both.groupby(["river", "species"]).songs.min().reset_index()
    w = (weak.groupby("river").agg(testable_species=("species", "size"),
                                   songs_on_weaker_banks=("songs", "sum"),
                                   species=("species", lambda s: "; ".join(sorted(s))))
             .sort_values(["testable_species", "songs_on_weaker_banks"], ascending=False))
    return w


def pick(b):
    r = b[(b.river == RIVER) & (b.dist_km <= MAX_RIVER_KM)].copy()
    if r.empty:
        raise SystemExit(f"No usable songs within {MAX_RIVER_KM} km of {RIVER!r}. "
                         f"Rivers in the file: {', '.join(sorted(b.river.unique()))}")
    per = r.groupby(["species", "side"]).agg(songs=("id", "size"), sites=("site", "nunique"))
    ok = per[(per.songs >= MIN_PER_BANK) & (per.sites >= MIN_SITES)].reset_index()
    testable = ok.groupby("species").side.nunique().loc[lambda s: s == 2].index.tolist()
    if SPECIES != "ALL":
        wanted = list(SPECIES)
        not_ok = [s for s in wanted if s not in testable]
        if not_ok:
            log(f"  not testable on {RIVER} (too few songs/sites on a bank): {', '.join(not_ok)}")
        testable = [s for s in wanted if s in testable]
    if not testable:
        raise SystemExit(f"No testable species on {RIVER}.")
    r = r[r.species.isin(testable)]
    r = (r.sample(frac=1, random_state=SEED)
           .assign(rank_in_site=lambda d: d.groupby(["species", "side", "site"]).cumcount())
           .sort_values(["species", "side", "rank_in_site", "dist_km"])
           .groupby(["species", "side"]).head(MAX_PER_BANK)
           .drop(columns="rank_in_site").reset_index(drop=True))
    r["genus"] = r.species.str.split().str[0]
    return r


# -----------------------------------------------------------------------------
# 4-5. Audio and song space
# -----------------------------------------------------------------------------
def audio_paths(r):
    """Paths in data/audio/<genus>/, downloading missing files with genus_song_clusters.download()."""
    x = pd.read_csv(xb.XC_CSV, low_memory=False, usecols=lambda c: c in ("id", "file"))
    r = r.merge(x, on="id", how="left")
    paths = pd.Series(index=r.index, dtype=object)
    for g, d in r.groupby("genus"):
        gsc.set_genus(g)
        paths.loc[d.index] = gsc.download(d)
    r["path"] = paths.values
    n_miss = r.path.isna().sum()
    if n_miss:
        log(f"  {n_miss} recordings without audio left out")
    return r[r.path.notna()].reset_index(drop=True)


def features(r, fset, out):
    """Feature table for the recordings in r (cached in out/features_<fset>.csv)."""
    cache = out / f"features_{fset}.csv"
    have = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["id"])
    todo = r[~r.id.isin(have.id)]
    if len(todo):
        log(f"  {fset}: {len(todo)} new recordings to measure ({len(have)} cached)")
        if fset == "librosa":
            rows = []
            for k, (_, x) in enumerate(todo.iterrows(), 1):
                try:
                    f = gsc.song_features(x.path)
                except Exception as e:
                    log(f"    could not read XC{x.id}: {e}"); f = None
                if f:
                    rows.append(dict(id=x.id, **f))
                if k % 50 == 0:
                    log(f"    {k}/{len(todo)}")
            new = pd.DataFrame(rows)
        else:
            import birdnet_embed as be
            info, V = be.embed_files(list(todo.path), list(todo.species), model=fset)
            emb = pd.DataFrame(V, columns=[f"emb_{k}" for k in range(V.shape[1])]).round(5)
            pid = dict(zip([str(Path(p).resolve()) for p in todo.path], todo.id))
            new = pd.concat([info.assign(id=info.path.map(pid)).drop(columns="path"), emb], axis=1)
        have = pd.concat([have, new], ignore_index=True) if len(have) else new
        have.to_csv(cache, index=False)
    f = r[["id"]].merge(have, on="id")
    cols = ([c for c in FEATURES if c in f.columns] if fset == "librosa"
            else [c for c in f.columns if c.startswith("emb_")])
    return f[["id"] + cols], cols


def song_distance(X, fset):
    X = pd.DataFrame(X).astype(float)
    X = X.fillna(X.median()).fillna(0)
    if fset == "librosa":
        sd = X.std(ddof=0).replace(0, np.nan)
        X = ((X - X.mean()) / sd).dropna(axis=1, how="all").fillna(0)
        return pdist(X.values)
    return pdist(X.values, metric="cosine")


# -----------------------------------------------------------------------------
# 6. Test
# -----------------------------------------------------------------------------
def _ols(y, X):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def species_pairs(d, cols, fset):
    """Condensed song, geo and cross-bank vectors for one species (after UNIT averaging)."""
    if UNIT == "site":
        d = (d.groupby(["site", "side"])
               .agg({**{c: "mean" for c in cols}, "lat": "mean", "lon": "mean"}).reset_index())
    ds = song_distance(d[cols], fset)
    dg = haversine_km(d.lat.values, d.lon.values)
    side = d.side.values
    i, j = np.triu_indices(len(d), k=1)
    cross = (side[i] != side[j]).astype(float)
    return d.reset_index(drop=True), ds, dg, cross, (i, j)


def mrm(blocks):
    """MRM with species intercepts; blocks = [(song_condensed, geo, cross, keep), ...].
    Permutes recordings within each species. Returns dict of coefficients and p values."""
    rng = np.random.default_rng(SEED)

    geo = np.concatenate([(b[1][b[3]] - b[1][b[3]].mean()) / 100 for b in blocks])
    crs = np.concatenate([b[2][b[3]] - b[2][b[3]].mean() for b in blocks])
    X = np.column_stack([geo, crs])

    def fit(songs):
        y = np.concatenate([s[b[3]] - s[b[3]].mean() for s, b in zip(songs, blocks)])
        return _ols(y, X)

    obs = fit([b[0] for b in blocks])
    S = [squareform(b[0]) for b in blocks]
    hits_geo = hits_riv = 0
    for _ in range(N_PERM):
        songs = []
        for M in S:
            p = rng.permutation(M.shape[0])
            songs.append(squareform(M[np.ix_(p, p)], checks=False))
        bp = fit(songs)
        hits_geo += bp[0] >= obs[0]
        hits_riv += bp[1] >= obs[1]
    y_all = np.concatenate([b[0][b[3]] for b in blocks])
    c_all = np.concatenate([b[2][b[3]] for b in blocks]).astype(bool)
    within = y_all[~c_all].mean() if (~c_all).any() else np.nan
    return dict(b_geo_per_100km=obs[0], b_river=obs[1],
                jump_pct=100 * obs[1] / within if within else np.nan,
                p_geo=(hits_geo + 1) / (N_PERM + 1), p_river=(hits_riv + 1) / (N_PERM + 1),
                mean_same_bank=within,
                mean_cross_bank=y_all[c_all].mean() if c_all.any() else np.nan,
                pairs=len(y_all), cross_pairs=int(c_all.sum()))


def run_set(r, fset, out):
    f, cols = features(r, fset, out)
    d = r.merge(f, on="id")
    rows, blocks, pair_frames, per_species = [], [], [], {}
    for sp, x in d.groupby("species"):
        n = x.side.value_counts()
        if len(n) < 2 or n.min() < 3:
            log(f"  {sp}: too few measured songs on a bank ({dict(n)}); skipped")
            continue
        u, ds, dg, cross, (i, j) = species_pairs(x, cols, fset)
        keep = np.ones(len(ds), bool) if MAX_PAIR_KM is None else dg <= MAX_PAIR_KM
        if cross[keep].sum() < 3 or (1 - cross[keep]).sum() < 3:
            log(f"  {sp}: too few same- or cross-bank pairs within MAX_PAIR_KM; skipped")
            continue
        res = mrm([(ds, dg, cross, keep)])
        nb = u.side.value_counts()
        rows.append(dict(species=sp, n_left=int(nb.get("left", 0)), n_right=int(nb.get("right", 0)),
                         **res))
        blocks.append((ds, dg, cross, keep))
        per_species[sp] = (dg[keep], ds[keep], cross[keep])
        key = u.id.astype(str).values if "id" in u else u.site.astype(str).values   # site ids if UNIT == "site"
        pair_frames.append(pd.DataFrame(dict(species=sp, a=key[i], b=key[j], geo_km=dg.round(1),
                                             cross_bank=cross.astype(int), song_dist=ds.round(5)))[keep])
    if not rows:
        log(f"  {fset}: no species could be tested")
        return None
    if len(blocks) > 1:
        res = mrm(blocks)
        rows.append(dict(species=f"ALL ({len(blocks)} species, species intercepts)",
                         n_left=sum(x["n_left"] for x in rows), n_right=sum(x["n_right"] for x in rows), **res))
    tab = pd.DataFrame(rows)
    num = tab.select_dtypes("float").columns
    tab[num] = tab[num].apply(lambda c: c.map(lambda v: float(f"{v:.4g}")))   # 4 significant digits
    tab.insert(0, "river", RIVER)
    tab.insert(1, "feature_set", fset)
    tab.to_csv(out / f"river_test_{fset}.csv", index=False)
    pd.concat(pair_frames, ignore_index=True).to_csv(out / f"pairs_{fset}.csv", index=False)
    print(tab.drop(columns=["river"]).to_string(index=False))
    figure(per_species, tab, fset, out)
    return tab


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------
def figure(per_species, tab, fset, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(per_species); ncol = min(3, n); nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.4 * nrow), squeeze=False)
    t = tab.set_index("species")
    col = {0: "#2166ac", 1: "#d6604d"}
    for ax, (sp, (dg, ds, cr)) in zip(axes.flat, per_species.items()):
        for c, lab in ((0, "same bank"), (1, "across river")):
            m = cr == c
            ax.scatter(dg[m], ds[m], s=4, color=col[c], alpha=0.25, lw=0)
            if m.sum() >= N_BINS:
                edges = np.unique(np.quantile(dg[m], np.linspace(0, 1, N_BINS + 1)))
                b = pd.cut(pd.Series(dg[m]), edges, include_lowest=True)
                mm = pd.DataFrame(dict(x=dg[m], y=ds[m])).groupby(b, observed=True).agg(
                    x=("x", "median"), y=("y", "mean"), se=("y", lambda v: v.std() / np.sqrt(len(v))))
                ax.errorbar(mm.x, mm.y, yerr=mm.se, color=col[c], marker="o", ms=4, lw=1.5,
                            capsize=2, label=lab)
        r = t.loc[sp]
        ax.set_title(f"{sp}  ({int(r.n_left)} L / {int(r.n_right)} R)\n"
                     f"river jump = {r.b_river:+.3g} ({r.jump_pct:+.0f}%), p = {r.p_river:.3f}"
                     f"{' *' if r.p_river < 0.05 else ''}", fontsize=8.5, loc="left", style="italic")
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=7.5, frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Geographic distance (km)", fontsize=8)
    ylab = "Song distance (z-scored features, Euclidean)" if fset == "librosa" else f"Song distance ({fset}, cosine)"
    for ax in axes[:, 0]:
        ax.set_ylabel(ylab, fontsize=8)
    fig.suptitle(f"{RIVER}: song distance within vs across the river ({fset}; points = pairs, "
                 f"lines = binned means ± SE)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / f"song_vs_geo_{fset}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def river_map(r, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import geopandas as gpd
    sword = gpd.read_file(xb.GPKG, layer="sword_reaches")
    pad = 1.0
    bbox = (r.lon.min() - pad, r.lat.min() - pad, r.lon.max() + pad, r.lat.max() + pad)
    fig, ax = plt.subplots(figsize=(9, 9))
    xb.base_map(ax, sword, rb=bbox)
    species = sorted(r.species.unique())
    markers = "osD^v<>Pph*X"
    for k, sp in enumerate(species):
        for side, c in (("left", "#2166ac"), ("right", "#d6604d")):
            m = (r.species == sp) & (r.side == side)
            ax.scatter(r.lon[m], r.lat[m], s=30, marker=markers[k % len(markers)], color=c,
                       edgecolor="white", lw=0.5, zorder=10, alpha=0.9)
    from matplotlib.lines import Line2D
    banks = r.groupby("side").bank.first()
    hs = [Line2D([], [], ls="", marker="o", ms=7, mfc=c, mec="white",
                 label=f"{side} bank ({banks.get(side, '')})")
          for side, c in (("left", "#2166ac"), ("right", "#d6604d"))]
    hs += [Line2D([], [], ls="", marker=markers[k % len(markers)], ms=6, mfc="#777", mec="white",
                  label=sp) for k, sp in enumerate(species)]
    ax.legend(handles=hs, loc="lower left", fontsize=7, framealpha=0.92).set_zorder(30)
    ax.set_title(f"{RIVER}: recordings used in the river test (looking downstream)", loc="left", fontsize=10)
    fig.savefig(out / "map.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
def main():
    b = load_banks()
    ranking = rank_rivers(b)
    print("\nRivers by testable species (both banks >= "
          f"{MIN_PER_BANK} usable songs from >= {MIN_SITES} sites):")
    print(ranking.drop(columns="species").to_string())
    if RIVER == "rank":
        return
    out = OUT / RIVER
    out.mkdir(parents=True, exist_ok=True)
    r = pick(b)
    log(f"{RIVER}: {r.species.nunique()} species, {len(r)} recordings "
        f"({(r.side == 'left').sum()} left bank, {(r.side == 'right').sum()} right bank)")
    r = audio_paths(r)
    r.drop(columns=["path", "file"], errors="ignore").to_csv(out / "recordings.csv", index=False)
    try:
        river_map(r, out)
    except Exception as e:
        log(f"  map skipped: {e}")
    for fset in FEATURE_SETS:
        log(f"== {fset}")
        try:
            run_set(r, fset, out)
        except ImportError as e:
            log(f"  {fset} skipped ({e}); pip install birdnet")
    log(f"Done. Outputs in {out}")


if __name__ == "__main__":          # guard needed on Windows (BirdNET uses worker processes)
    main()
