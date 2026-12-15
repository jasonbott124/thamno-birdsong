"""
02_resistance_raster.py  --  Thamno-2026 / Keitt analysis (2026-12-14)

Builds the resistance surface for the Circuitscape-style analysis.

Source water layer: SWORD v17c river reaches (Altenau et al. 2021, doi:10.1029/2021WR030054),
as already clipped to the Amazon box in output/amazon_maps/amazon_rivers.gpkg (layer
"sword_reaches", made by amazon_river_maps.py from data/geodata/netcdf/sa_sword_v17c.nc).
SWORD maps rivers >= ~30 m wide and carries a width (width_m) per reach. Version used: v17c build
0.0.15 (Nov 2026; data/geodata/v17c_release_notes.md). Zenodo concept DOI 10.5281/zenodo.3898569
(https://doi.org/10.5281/zenodo.3898569). License: as stated on the Zenodo record (CC BY 4.0 for
earlier versions; Jason: confirm for v17c).
Why SWORD and not JRC Global Surface Water: the JRC tiles were not reachable from the
machine that ran this (network blocked), while SWORD was already on Jason's PC. JRC
occurrence would be the natural next variant (rebuild with a different WATER_SOURCE).

Raster: regular lon/lat grid, CELL_DEG = 0.05 deg (~5.5 km at the equator), over the
SWORD clip box (-80..-44 E, -20..6.5 N).

Resistance per cell:
    R = 1 + (R_MAX - 1) * min(1, width_m / cell_width_m)
i.e. land = 1, and a river cell's resistance rises linearly with the share of the cell's
width that is water, up to R_MAX for rivers as wide as the cell. Where several reaches
fall in a cell, the widest is used. Ghost reaches (SWORD type 6) are dropped.
Sensitivity: R_MAX = 100 and 1000 (two rasters).

Lines are burned with all_touched=True so every river is a 4-connected chain of cells;
03_resistance_distance.py uses 4-neighbour connections, so a river cannot be crossed
diagonally "between" two cells.

Outputs (OUT/resistance/): resistance_R100.tif, resistance_R1000.tif, water_width_m.tif,
resistance_meta.json
"""
import json
import os
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin

CELL_DEG = 0.05
BBOX = (-80.0, -20.0, -44.0, 6.5)          # lon_min, lat_min, lon_max, lat_max
R_MAX_VALUES = (100, 1000)

ROOT = Path(os.environ.get("THAMNO_ROOT") or next(
    (p for p in Path(__file__).resolve().parents if (p / "data").is_dir() and (p / "output").is_dir()),
    Path.home() / "Desktop" / "Thamno-2026"))      # the Thamno-2026 folder
OUT = Path(os.environ.get("THAMNO_OUT", ROOT / "output" / "run_2026-12-14"))

if (OUT / "CLOUD_RUN.txt").exists():   # never write into the cloud run's folder
    raise SystemExit(f"{OUT} holds the 2026-12-14 cloud run (CLOUD_RUN.txt). Set THAMNO_OUT to a new folder.")
GPKG = ROOT / "output" / "amazon_maps" / "amazon_rivers.gpkg"


def main():
    out = OUT / "resistance"
    out.mkdir(parents=True, exist_ok=True)
    r = gpd.read_file(GPKG, layer="sword_reaches")
    n0 = len(r)
    r = r[(r["type"] != 6) & r.width_m.notna() & (r.width_m > 0)]
    print(f"SWORD reaches: {n0}, used: {len(r)} (dropped ghost type 6 / missing width)")
    w, h = int(round((BBOX[2] - BBOX[0]) / CELL_DEG)), int(round((BBOX[3] - BBOX[1]) / CELL_DEG))
    tr = from_origin(BBOX[0], BBOX[3], CELL_DEG, CELL_DEG)
    # burn widest last so it wins: sort by width ascending
    r = r.sort_values("width_m")
    width = rasterize(zip(r.geometry, r.width_m.astype("float32")), out_shape=(h, w), transform=tr,
                      fill=0, all_touched=True, dtype="float32", merge_alg=rasterio.enums.MergeAlg.replace)
    lat = BBOX[3] - (np.arange(h) + 0.5) * CELL_DEG
    cell_w_m = CELL_DEG * 111_320 * np.cos(np.radians(lat))[:, None]          # E-W cell width
    frac = np.minimum(1.0, width / cell_w_m)
    prof = dict(driver="GTiff", height=h, width=w, count=1, crs="EPSG:4326", transform=tr,
                compress="deflate", dtype="float32")
    with rasterio.open(out / "water_width_m.tif", "w", **prof) as dst:
        dst.write(width, 1)
    meta = dict(source="SWORD v17c build 0.0.15 reaches (Altenau et al. 2021), via output/amazon_maps/amazon_rivers.gpkg",
                source_url="https://doi.org/10.5281/zenodo.3898569", license="see Zenodo record (CC BY 4.0 for earlier versions)",
                cell_deg=CELL_DEG, bbox=BBOX, shape=[h, w], n_reaches_used=int(len(r)),
                water_cells=int((width > 0).sum()),
                formula="R = 1 + (R_MAX - 1) * min(1, width_m / cell_width_m)", rasters={})
    for rmax in R_MAX_VALUES:
        R = (1 + (rmax - 1) * frac).astype("float32")
        f = out / f"resistance_R{rmax}.tif"
        with rasterio.open(f, "w", **prof) as dst:
            dst.write(R, 1)
        meta["rasters"][f.name] = dict(R_MAX=rmax, max=float(R.max()),
                                       mean_water=float(R[width > 0].mean()))
        print(f"{f.name}: water cells {int((width > 0).sum())}, mean R on water {R[width > 0].mean():.1f}, max {R.max():.0f}")
    (out / "resistance_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
