"""
07_figures.py  --  Thamno-2026 / Keitt analysis (2026-12-14)

Figures for the report (OUT/figures/):
  fig1_resistance_map.png     resistance surface (R_MAX 1000) with the recording nodes
  fig2_species_effects.png    per-species S_resist (BirdNET Euclidean, R_MAX 1000) +/- 1.96 jackknife SE,
                              with the brms M1 shrunken estimates, grouped by genus
  fig3_r2_resist_vs_geo.png   variance in song distance explained by resistance vs geographic distance
  fig4_tapajos.png            Tapajós river jump (% of same-bank song distance) across feature sets and checks
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(os.environ.get("THAMNO_ROOT") or next(
    (p for p in Path(__file__).resolve().parents if (p / "data").is_dir() and (p / "output").is_dir()),
    Path.home() / "Desktop" / "Thamno-2026"))      # the Thamno-2026 folder
OUT = Path(os.environ.get("THAMNO_OUT", ROOT / "output" / "run_2026-12-14"))

if (OUT / "CLOUD_RUN.txt").exists():   # never write into the cloud run's folder
    raise SystemExit(f"{OUT} holds the 2026-12-14 cloud run (CLOUD_RUN.txt). Set THAMNO_OUT to a new folder.")
FIG = OUT / "figures"
BLUE, ORANGE, GREY = "#2a6f97", "#d9822b", "#8a8a8a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def fig1():
    with rasterio.open(OUT / "resistance" / "resistance_R1000.tif") as src:
        R = src.read(1); b = src.bounds
    cells = pd.read_csv(OUT / "resistance" / "cells.csv")
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(np.where(R > 1, R, np.nan), extent=(b.left, b.right, b.bottom, b.top), cmap="Blues",
                   norm=LogNorm(vmin=2, vmax=1000), interpolation="nearest")
    ax.set_facecolor("#f4f1ea")
    ax.scatter(cells.lon, cells.lat, s=5, color=ORANGE, lw=0, label=f"recording nodes ({len(cells)} cells)")
    cb = fig.colorbar(im, ax=ax, shrink=0.7); cb.set_label("cell resistance (land = 1)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.legend(loc="lower left", frameon=False)
    ax.set_title("Resistance surface (SWORD v17c river widths, 0.05°, R_MAX = 1000)", loc="left")
    fig.savefig(FIG / "fig1_resistance_map.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def fig2():
    t = pd.read_csv(OUT / "models" / "species_for_brms.csv").sort_values(["genus", "S_resist"])
    est = OUT / "brms" / "M1_S_resist_R1000_species_estimates.csv"
    br = pd.read_csv(est).set_index("species") if est.exists() else None
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(6.5, 0.16 * len(t) + 1.2))
    ax.errorbar(t.S_resist, y, xerr=1.96 * t.se_resist, fmt="o", ms=3, color=GREY, lw=0.8,
                label="per-species estimate ± 1.96 jackknife SE")
    if br is not None:
        ax.plot(br.loc[t.species, "Estimate"], y, "D", ms=3.5, color=BLUE, label="brms M1 (shrunken)")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(t.species, fontsize=5.5, style="italic")
    ax.set_xlabel("S = standardized slope of song distance on resistance distance")
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2); ax.set_ylim(-1, len(t))
    fig.savefig(FIG / "fig2_species_effects.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def fig3():
    t = pd.read_csv(OUT / "models" / "species_for_brms.csv")
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.scatter(t.r2_geo, t.r2_resist, s=14, color=BLUE, alpha=0.8, lw=0)
    m = max(t.r2_geo.max(), t.r2_resist.max()) * 1.05
    ax.plot([0, m], [0, m], color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("R² song ~ geographic distance"); ax.set_ylabel("R² song ~ resistance distance")
    ax.set_title(f"{(t.r2_resist > t.r2_geo).sum()} of {len(t)} species above the 1:1 line", loc="left", fontsize=9)
    fig.savefig(FIG / "fig3_r2_resist_vs_geo.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def fig4():
    rt = ROOT / "output" / "river_test" / "Tapajós"
    rows = []
    for fset in ("librosa", "birdnet"):
        t = pd.read_csv(rt / f"river_test_{fset}.csv")
        p = t[t.species.str.startswith("ALL")].iloc[0]
        rows.append((f"{fset} (original)", p.jump_pct, p.p_river))
    c = pd.read_csv(OUT / "tapajos" / "checks.csv")
    c = c[c.species.str.startswith("ALL")]
    for _, r in c.iterrows():
        rows.append((f"{r.feature_set}: {r.check}", r.jump_pct, r.p_river))
    d = pd.DataFrame(rows, columns=["label", "jump", "p"])
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    cols = [ORANGE if "librosa" in l else BLUE for l in d.label]
    ax.barh(np.arange(len(d)), d.jump, color=cols)
    for k, (j, p) in enumerate(zip(d.jump, d.p)):
        ax.text(j + (0.2 if j >= 0 else -0.2), k, f"p = {p:.3f}", va="center", ha="left" if j >= 0 else "right", fontsize=7)
    ax.set_yticks(np.arange(len(d))); ax.set_yticklabels(d.label, fontsize=7.5); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Tapajós river jump, pooled 5 species (% of mean same-bank song distance)")
    xl = max(abs(d.jump).max() * 1.6, 1); ax.set_xlim(-xl, xl)
    fig.savefig(FIG / "fig4_tapajos.png", dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4):
        f(); print("wrote", f.__name__)
