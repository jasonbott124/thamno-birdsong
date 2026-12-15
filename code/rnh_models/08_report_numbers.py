"""
08_report_numbers.py  --  Thamno-2026 / Keitt analysis (2026-12-14)

Collects every number quoted in report/antbird_song_report.md from the output files, so the
report can be checked line by line. Writes OUT/report_numbers.txt.
"""
import glob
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
L = []


def p(*a):
    L.append(" ".join(str(x) for x in a))


def main():
    rec = pd.read_csv(OUT / "song" / "recordings.csv")
    a = rec[rec.in_analysis]
    p("## Data")
    p("embedded recordings", len(rec), "species", rec.species.nunique(), "genera", rec.genus.nunique())
    p("with target-species windows", int(rec.target_hit.sum()))
    p("analysis set recordings", len(a), "species", a.species.nunique(), "genera", a.genus.nunique(),
      "sites", a.site.nunique(), "recordists", a.rec.nunique())
    per = a.groupby("species").size()
    p("recordings per species: min", per.min(), "median", per.median(), "max", per.max())
    p("quality A", int((a.q == "A").sum()), "B", int((a.q == "B").sum()))
    g = rec.groupby("genus").agg(n=("id", "size"), hit=("target_hit", "sum"))
    g["frac"] = g.hit / g.n
    p("lowest target-hit genera:", "; ".join(f"{k} {int(r.hit)}/{int(r.n)}" for k, r in g.sort_values("frac").head(3).iterrows()))
    nodes = pd.read_csv(OUT / "resistance" / "rec_nodes.csv"); cells = pd.read_csv(OUT / "resistance" / "cells.csv")
    p("nodes (cells)", len(cells))
    p("\n## Per-species MRM")
    t = pd.read_csv(OUT / "models" / "species_mrm.csv")
    for (m, r), s in t.groupby(["song_metric", "raster"]):
        p(f"{m}/{r}: n={len(s)} S_resist median {s.S_resist.median():.3f} IQR {s.S_resist.quantile(.25):.3f}..{s.S_resist.quantile(.75):.3f} "
          f">0 {int((s.S_resist > 0).sum())}; p<.05 raw {int((s.p_resist < .05).sum())} BH {int((s.p_resist_bh < .05).sum())} Holm {int((s.p_resist_holm < .05).sum())}; "
          f"S_geo median {s.S_geo.median():.3f}; geo p<.05 raw {int((s.p_geo < .05).sum())} BH {int((s.p_geo_bh < .05).sum())} Holm {int((s.p_geo_holm < .05).sum())}; "
          f"partial resist median {s.S_resist_partial.median():.3f} p<.05 raw {int((s.p_resist_partial < .05).sum())} BH {int((s.p_resist_partial_bh < .05).sum())}; "
          f"R2 resist>geo {int((s.r2_resist > s.r2_geo).sum())}; median cor(resist,geo) {s.cor_resist_geo.median():.3f}; "
          f"median R2 resist {s.r2_resist.median():.4f} geo {s.r2_geo.median():.4f}")
    m = t[(t.song_metric == "euclid") & (t.raster == "R1000")]
    top = m.sort_values("S_resist", ascending=False).head(5)
    p("top 5 S_resist (euclid R1000):", "; ".join(f"{r.species} {r.S_resist:.3f} (BH p {r.p_resist_bh:.4f})" for _, r in top.iterrows()))
    c = t[t.raster == "R1000"].pivot(index="species", columns="song_metric", values="S_resist")
    p("cor(S_resist euclid, cosine) R1000:", f"{np.corrcoef(c.euclid, c.cosine)[0, 1]:.3f}")
    lc = OUT / "models" / "log_distance_check.txt"
    if lc.exists():
        p("\n## log-distance check"); p(lc.read_text().strip())
    p("\n## brms")
    for f in sorted(glob.glob(str(OUT / "brms" / "*_fixed.csv"))):
        d = pd.read_csv(f)
        for _, r in d.iterrows():
            p(Path(f).stem, r.term, f"est {r.Estimate:.3f} [{r['l-95% CI']:.3f}, {r['u-95% CI']:.3f}] Rhat {r.Rhat:.3f} bulkESS {r.Bulk_ESS:.0f}")
    cv = OUT / "brms" / "convergence.csv"
    if cv.exists():
        p(pd.read_csv(cv).round(4).to_string(index=False))
    for f in sorted(glob.glob(str(OUT / "brms" / "M*_summary.txt"))):
        txt = Path(f).read_text().splitlines()
        for k, line in enumerate(txt):
            if line.startswith("~") or line.strip().startswith("sd(") or line.strip().startswith("sigma"):
                p(Path(f).stem, line.strip())
    p("\n## Tapajós")
    rt = ROOT / "output" / "river_test" / "Tapajós"
    for fset in ("librosa", "birdnet"):
        x = pd.read_csv(rt / f"river_test_{fset}.csv"); x = x[x.species.str.startswith("ALL")].iloc[0]
        p(f"original {fset}: jump {x.jump_pct:.2f}% p_river {x.p_river} p_geo {x.p_geo} pairs {x.pairs}")
    hb = pd.read_csv(OUT / "tapajos" / "holm_bh.csv")
    for fset, s in hb.groupby("feature_set"):
        p(f"{fset}: per-species p_river min raw {s.p_river.min()} -> Holm {s.p_river_holm.min()} BH {s.p_river_bh.min()}; "
          f"species with raw p<.05 {int((s.p_river < .05).sum())}, BH<.05 {int((s.p_river_bh < .05).sum())}; "
          f"geo BH<.05 {int((s.p_geo_bh < .05).sum())}")
    ck = pd.read_csv(OUT / "tapajos" / "checks.csv")
    for _, r in ck[ck.species.str.startswith("ALL")].iterrows():
        p(f"{r.check} / {r.feature_set}: jump {r.jump_pct}% p_river {r.p_river} p_geo {r.p_geo} pairs {r.pairs}")
    ov = pd.read_csv(OUT / "tapajos" / "distance_overlap.csv").query("feature_set == 'birdnet'")
    p("overlap: median same-bank km", ov.same_bank_km_median.tolist(), "median cross-bank km", ov.cross_bank_km_median.tolist())
    p("\n## Earlier librosa Mantel (output/song_vs_geo)")
    mm = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "output" / "song_vs_geo" / "[A-Z]*" / "mantel.csv"))])
    s = mm[mm.p < .05]
    p(f"species {len(mm)}, p<.05 {len(s)}, r range {s.mantel_r.min()}..{s.mantel_r.max()}")
    al = pd.read_csv(ROOT / "output" / "song_vs_geo" / "_all_antbirds" / "mantel.csv")
    p("pooled:", al.to_dict("records"))
    (OUT / "report_numbers.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
