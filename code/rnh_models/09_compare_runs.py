"""
09_compare_runs.py  --  Thamno-2026 / Keitt analysis

Proof-check: compares a PC re-run (THAMNO_OUT) with the 2026-12-14 cloud run
(output/run_2026-12-14, marked by CLOUD_RUN.txt). Reads both folders and writes
THAMNO_OUT/COMPARISON.md. Writes nothing in the cloud folder.

Expected:
  * song distances, resistance rasters/matrices and the permutation tables should match to
    rounding (same data, same seeds; small float differences across OS/BLAS are possible)
  * brms posteriors are Monte-Carlo estimates: expect agreement to ~0.01-0.02, not exactly
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("THAMNO_ROOT") or next(
    (p for p in Path(__file__).resolve().parents if (p / "data").is_dir() and (p / "output").is_dir()),
    Path.home() / "Desktop" / "Thamno-2026"))
PC = Path(os.environ["THAMNO_OUT"])
CLOUD = Path(os.environ.get("THAMNO_CLOUD", ROOT / "output" / "run_2026-12-14"))
TABLES = ["song/recordings.csv", "models/species_mrm.csv", "models/log_distance_check.csv",
          "models/pairs_for_brms.csv", "tapajos/holm_bh.csv", "tapajos/checks.csv", "tapajos/distance_overlap.csv",
          "resistance/rec_nodes.csv", "resistance/cells.csv"]
ARRAYS = ["resistance/resistance_distance_R1000.npy", "resistance/resistance_distance_R100.npy"]
BRMS = ["M1_S_resist_R1000", "M2_S_resist_partial_R1000", "M3_S_resist_R100", "M4_pairwise_R1000"]


def main():
    L = [f"# PC vs cloud comparison\n\nPC run: `{PC}`  \nCloud run: `{CLOUD}`\n",
         "| file | status | max abs difference |", "|---|---|---|"]
    ok_all = True
    for f in TABLES:
        a, b = CLOUD / f, PC / f
        if not b.exists():
            L.append(f"| {f} | missing in PC run | |"); ok_all = False; continue
        x, y = pd.read_csv(a), pd.read_csv(b)
        if x.shape != y.shape:
            L.append(f"| {f} | shape differs {x.shape} vs {y.shape} | |"); ok_all = False; continue
        num = x.select_dtypes("number").columns
        d = float(np.nanmax(np.abs(x[num].values.astype(float) - y[num].values.astype(float)))) if len(num) else 0.0
        txt = [c for c in x.columns if c not in num]
        same_txt = all((x[c].astype(str) == y[c].astype(str)).all() for c in txt)
        ok = d < 1e-6 and same_txt
        ok_all &= ok
        L.append(f"| {f} | {'match' if ok else 'DIFFERS'}{'' if same_txt else ' (text columns differ)'} | {d:.3g} |")
    for f in ARRAYS:
        b = PC / f
        if not b.exists():
            L.append(f"| {f} | missing in PC run | |"); ok_all = False; continue
        d = float(np.abs(np.load(CLOUD / f).astype(float) - np.load(b).astype(float)).max())
        ok = d < 1e-3                                   # float32 storage, sparse solver round-off
        ok_all &= ok
        L.append(f"| {f} | {'match' if ok else 'DIFFERS'} | {d:.3g} |")
    L += ["", "## brms fixed effects (Monte-Carlo: expect agreement to ~0.01–0.02)", "",
          "| model | term | cloud estimate [95% CrI] | PC estimate [95% CrI] | difference |", "|---|---|---|---|---|"]
    for m in BRMS:
        a, b = CLOUD / "brms" / f"{m}_fixed.csv", PC / "brms" / f"{m}_fixed.csv"
        if not b.exists():
            L.append(f"| {m} | | | not run on PC | |"); continue
        x, y = pd.read_csv(a).set_index("term"), pd.read_csv(b).set_index("term")
        for t in x.index:
            if t in y.index:
                fmt = lambda r: f"{r.Estimate:.3f} [{r['l-95% CI']:.3f}, {r['u-95% CI']:.3f}]"
                L.append(f"| {m} | {t} | {fmt(x.loc[t])} | {fmt(y.loc[t])} | {y.loc[t].Estimate - x.loc[t].Estimate:+.3f} |")
    L += ["", f"**Deterministic outputs {'all match' if ok_all else 'DO NOT all match — see table'}.**"]
    (PC / "COMPARISON.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
