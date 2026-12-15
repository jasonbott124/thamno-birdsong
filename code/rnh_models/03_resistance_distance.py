"""
03_resistance_distance.py  --  Thamno-2026 / Keitt analysis (2026-12-14)

Pairwise effective resistance ("resistance distance", McRae 2006) between recording sites,
computed the way Circuitscape's pairwise mode does it, but in Python:

  * Every raster cell is a node. Each cell is joined to its 4 neighbours (N, S, E, W) by a
    resistor of resistance  mean(R_a, R_b) * edge_length_km  (Circuitscape's "average
    resistance" connection; edge length E-W shrinks with cos(latitude)).
    Why 4 neighbours and average RESISTANCE (not Circuitscape's default 8 neighbours with
    average CONDUCTANCE): with the river burned as a 1-cell line, average conductance lets
    current pass a high-resistance cell almost for free (1/2 of a land edge), and diagonal
    links let it jump the line. Both would hide the barrier we want to test.
  * Effective resistance between nodes i and j:  R_ij = X_ii + X_jj - 2 X_ij, with
    X = inverse of the grounded graph Laplacian (one node grounded), restricted to the
    site nodes. The Laplacian is factorised once (sparse LU) and solved for every site.
    This is the same quantity Circuitscape.jl computes; Circuitscape.jl itself was not used
    because Julia's package servers were not reachable from the machine that ran this.

Sites: recordings rounded to the raster cell (0.05 deg). Recordings in the same cell get
resistance 0 between them.
FIX (2026-12-14, after the first run): many recordings are made at river-side sites, and
37% of recording cells were river cells. A node inside a high-resistance cell carries that
cell's resistance into every pair (first run: median pairwise resistance 84 for pairs with a
"wet" node vs 37 for dry-dry pairs; cor(resistance, geo) only 0.16). Such recordings are now
snapped to the nearest land cell (centre closest to the recording's exact coordinates,
searched within SNAP_CELLS), which keeps them on their own bank. Table: rec_nodes.csv.

Inputs:  OUT/resistance/resistance_R*.tif, OUT/song/recordings.csv (from 01_song_distances.py)
Outputs: OUT/resistance/rec_nodes.csv (recording id -> node cell)
         OUT/resistance/cells.csv (cell id, row, col, lon, lat)
         OUT/resistance/resistance_distance_R*.npy  (cells x cells, in "km of land" units)
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import scipy.sparse as sp
from scipy.sparse.linalg import splu

ROOT = Path(os.environ.get("THAMNO_ROOT") or next(
    (p for p in Path(__file__).resolve().parents if (p / "data").is_dir() and (p / "output").is_dir()),
    Path.home() / "Desktop" / "Thamno-2026"))      # the Thamno-2026 folder
OUT = Path(os.environ.get("THAMNO_OUT", ROOT / "output" / "run_2026-12-14"))

if (OUT / "CLOUD_RUN.txt").exists():   # never write into the cloud run's folder
    raise SystemExit(f"{OUT} holds the 2026-12-14 cloud run (CLOUD_RUN.txt). Set THAMNO_OUT to a new folder.")
CHUNK = 200
SNAP_CELLS = 6                           # search radius (cells) for the nearest land cell


def laplacian(R, transform):
    h, w = R.shape
    cell = transform.a
    lat = transform.f - (np.arange(h) + 0.5) * cell
    ew_km = cell * 111.32 * np.cos(np.radians(lat))          # per row
    ns_km = cell * 110.57
    idx = np.arange(h * w).reshape(h, w)
    # E-W edges
    a1, b1 = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    r1 = 0.5 * (R[:, :-1] + R[:, 1:]) * ew_km[:, None]
    # N-S edges
    a2, b2 = idx[:-1, :].ravel(), idx[1:, :].ravel()
    r2 = 0.5 * (R[:-1, :] + R[1:, :]) * ns_km
    a = np.concatenate([a1, a2]); b = np.concatenate([b1, b2])
    g = 1.0 / np.concatenate([r1.ravel(), r2.ravel()])
    n = h * w
    A = sp.coo_matrix((np.r_[g, g], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    L = sp.diags(np.asarray(A.sum(axis=1)).ravel()) - A
    return L.tocsc()


def effective_resistance(L, nodes, ground):
    keep = np.ones(L.shape[0], bool); keep[ground] = False
    newidx = np.cumsum(keep) - 1
    Lg = L[keep][:, keep].tocsc()
    t = time.time()
    lu = splu(Lg, permc_spec="COLAMD")
    print(f"  LU done in {time.time() - t:.0f} s (n={Lg.shape[0]}, nnz L+U={lu.L.nnz + lu.U.nnz})")
    pos = newidx[nodes]
    k = len(nodes)
    X = np.zeros((k, k))
    for s in range(0, k, CHUNK):
        cols = pos[s:s + CHUNK]
        B = np.zeros((Lg.shape[0], len(cols)))
        B[cols, np.arange(len(cols))] = 1.0
        Y = lu.solve(B)
        X[:, s:s + CHUNK] = Y[pos, :]
    d = np.diag(X)
    Rm = d[:, None] + d[None, :] - 2 * X
    Rm = 0.5 * (Rm + Rm.T)
    np.fill_diagonal(Rm, 0)
    return np.maximum(Rm, 0)


def main():
    rdir = OUT / "resistance"
    rec = pd.read_csv(OUT / "song" / "recordings.csv")
    rec = rec[rec.in_analysis]                           # only recordings used in the models
    tifs = sorted(rdir.glob("resistance_R*.tif"))
    with rasterio.open(tifs[0]) as src:
        tr, h, w = src.transform, src.height, src.width
    col = np.floor((rec.lon - tr.c) / tr.a).astype(int)
    row = np.floor((tr.f - rec.lat) / -tr.e).astype(int)
    ok = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    if (~ok).any():
        print(f"  {int((~ok).sum())} recordings outside the raster")
    with rasterio.open(rdir / "water_width_m.tif") as src:
        water = src.read(1) > 0
    snapped = 0
    for k in np.where(ok)[0]:
        r0, c0 = row.iloc[k], col.iloc[k]
        if not water[r0, c0]:
            continue
        rr, cc = np.mgrid[max(0, r0 - SNAP_CELLS):min(h, r0 + SNAP_CELLS + 1),
                          max(0, c0 - SNAP_CELLS):min(w, c0 + SNAP_CELLS + 1)]
        land = ~water[rr, cc]
        if not land.any():
            continue
        clon = tr.c + (cc + 0.5) * tr.a
        clat = tr.f + (rr + 0.5) * tr.e
        d2 = (clon - rec.lon.iloc[k]) ** 2 + (clat - rec.lat.iloc[k]) ** 2
        d2[~land] = np.inf
        q = np.unravel_index(np.argmin(d2), d2.shape)
        row.iloc[k], col.iloc[k] = rr[q], cc[q]
        snapped += 1
    print(f"  {snapped} recordings in river cells snapped to the nearest land cell")
    cid = row * w + col
    pd.DataFrame(dict(id=rec.id.values[ok], cell=cid[ok].values)).to_csv(rdir / "rec_nodes.csv", index=False)
    cells = pd.DataFrame(dict(cell=np.unique(cid[ok])))
    cells["row"], cells["col"] = cells.cell // w, cells.cell % w
    cells["lon"] = tr.c + (cells.col + 0.5) * tr.a
    cells["lat"] = tr.f + (cells.row + 0.5) * tr.e
    cells.to_csv(rdir / "cells.csv", index=False)
    print(f"{len(rec)} recordings in {len(cells)} raster cells")
    for f in tifs:
        with rasterio.open(f) as src:
            R = src.read(1).astype("float64")
        t = time.time()
        L = laplacian(R, tr)
        ground = 0                                   # corner cell; any node gives the same R_ij
        if ground in set(cells.cell):
            ground = h * w - 1
        Rm = effective_resistance(L, cells.cell.values, ground)
        out = rdir / f"resistance_distance_{f.stem.split('_')[1]}.npy"
        np.save(out, Rm.astype("float32"))
        print(f"{f.name}: {out.name} done in {time.time() - t:.0f} s; "
              f"median off-diagonal {np.median(Rm[np.triu_indices(len(Rm), 1)]):.4g}")


if __name__ == "__main__":
    main()
