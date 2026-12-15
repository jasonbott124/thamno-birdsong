# thamno-birdsong

Antbird (Thamnophilidae) song variation across Amazonian rivers. The defining question is how permeable Amazonian rivers are to antbirds, and whether species-level variation in birdsong across a river can be used to measure that permeability. Because antbird song is innate, song differences across a river should reflect how much crossing turns into gene flow.
Advisor: Dr. Timothy Keitt, UT Austin.

Hypotheses, in order:

- **H1** song distance increases with geographic distance (tested: librosa features and BirdNET embeddings)
- **H2** song distance increases with resistance distance, a circuit-theory distance in which rivers are high-resistance cells (tested: BirdNET embeddings)
- **H3** song changes abruptly across individual rivers, beyond what distance alone predicts (started: Tapajós)
- **H4** the size of that cross-river jump grows with river width or number of channels and shrinks toward the headwaters (not yet tested)

## Pipeline structure

```mermaid
flowchart TD
  subgraph A["A. Rivers"]
    A1["amazon_river_maps.py<br/>SWORD + GRWL + HydroSHEDS"]
  end
  subgraph B["B. Recordings and banks"]
    B1["xc_pull_metadata.py<br/>Xeno-canto metadata"]
    B2["plot_xc_coverage.py"]
    B3["xc_banks_map.py<br/>trace 19 focal rivers, assign banks"]
    B4["gbif_pull_metadata.py<br/>Macaulay / FNJV metadata"]
    B5["combined_banks.py<br/>testable pairs, request lists"]
    B6["plot_archives_map.py"]
  end
  subgraph C["C. Song features"]
    C1["genus_song_clusters.py<br/>audio download + librosa features"]
    C2["birdnet_embed.py<br/>BirdNET embeddings"]
    C3["feature_quality.py<br/>feature diagnostics"]
  end
  subgraph D["D. Song vs distance and rivers"]
    D1["song_vs_geo_distance.py<br/>H1: Mantel tests"]
    D2["river_bank_test.py<br/>H3: cross-river jump"]
  end
  subgraph E["E. Resistance and hierarchical models (rnh_models/)"]
    E1["01 song distances"] --> E2["02 resistance raster"] --> E3["03 resistance distance"]
    E3 --> E4["04 per-species MRM (H1, H2)"] --> E5["05 brms hierarchical models"]
    E4 --> E6["06 Tapajós checks (H3)"] --> E7["07 figures, 08 report numbers, 09 compare runs"]
  end
  A1 --> B3
  B1 --> B2
  B1 --> B3 --> B5
  B4 --> B5 --> B6
  B3 --> C1 --> C2
  C1 --> C3
  C1 --> D1
  C2 --> D1
  C1 --> D2
  C2 --> D2
  A1 --> E2
  C2 --> E1
  D2 --> E6
```

| Stage | What it produces | Scripts |
|---|---|---|
| A. Rivers | River network with widths and channel counts (`amazon_rivers.gpkg`) | `amazon_river_maps.py` |
| B. Recordings and banks | Xeno-canto metadata, recordings assigned to a bank of one of 19 focal rivers, "testable" species–river pairs, Macaulay request lists | `xc_pull_metadata.py`, `plot_xc_coverage.py`, `xc_banks_map.py`, `gbif_pull_metadata.py`, `combined_banks.py`, `plot_archives_map.py` |
| C. Song features | Audio, 24 librosa features per recording, BirdNET embeddings, feature diagnostics | `genus_song_clusters.py`, `birdnet_embed.py`, `feature_quality.py` |
| D. Song vs distance and rivers | H1 Mantel tests per species/genus/pooled; H3 cross-river test on one river | `song_vs_geo_distance.py`, `river_bank_test.py` |
| E. Resistance and hierarchical models | Resistance raster and resistance distances, per-species MRM (H1, H2), brms hierarchical models, Tapajós robustness checks, figures and report numbers | `rnh_models/01`–`09` |

## Folder layout

```
Thamno-2026/
  code/main_workflow/   stages A-D: rivers, recordings and banks, song features, song vs distance and rivers
  code/rnh_models/      stage E: resistance distance and hierarchical (brms) models
  data/      geodata/ (SWORD, GRWL, HydroSHEDS), xc_metadata/, other_metadata/, audio/   (not in git)
  output/    figures and tables written by the scripts                                 (not in git)
```

Each script finds `Thamno-2026/` by itself. It uses the nearest folder above the script that contains `data/`, and `~/Desktop/Thamno-2026` otherwise. Settings are capital-letter constants at the top of each file. The stage E scripts also read `THAMNO_ROOT` and `THAMNO_OUT` (output folder, default `output/run_2026-12-14`).

## Setup

```
conda env create -f environment.yml
conda activate antbird
pip install birdnet            # BirdNET 2.4, for birdnet_embed.py
```

Stage E's `05_brms_models.R` needs R with `brms` and `data.table` (on Windows, R from CRAN plus the matching Rtools). See `code/rnh_models/HOW_TO_RUN_ON_PC.md`; `run_pc.bat` runs all of stage E in order and skips step 05 if R is missing.

You need a Xeno-canto API key. Set `XENO_CANTO_API_KEY` in your environment, or put the line `XENO_CANTO_API_KEY=yourkey` in `Thamno-2026/.env`. Don't commit the key.

## Scripts in `code/main_workflow/`, stages A-D (run in this order)

| # | Script | What it does | Writes |
|---|---|---|---|
| 1 | `amazon_river_maps.py` | Maps SWORD rivers over HydroSHEDS relief (by width class and by number of channels), with regional close-ups using the GRWL water mask | `output/amazon_maps/` (maps, `amazon_rivers.gpkg`, cached DEM, tables) |
| 2 | `xc_pull_metadata.py` | Pulls Xeno-canto metadata (API v3) for 63 antbird genera | `data/xc_metadata/` |
| 3 | `plot_xc_coverage.py` | Recordings, songs and sites for the top 20 species | `output/xc_coverage/` |
| 4 | `xc_banks_map.py` | Core module: traces 19 focal rivers, assigns recordings to the left or right bank, counts usable songs per species per bank | `output/xc_banks/` (incl. `recording_banks.csv`) |
| 5 | `gbif_pull_metadata.py` | Pulls Macaulay Library and FNJV metadata through GBIF; can merge Macaulay website exports | `data/other_metadata/` |
| 6 | `combined_banks.py` | Runs all archives through the bank rules; finds species × river pairs that become testable with requested audio; writes request lists | `output/combined_banks/` |
| 7 | `plot_archives_map.py` | One map of every recording, by archive | `output/combined_banks/recordings_by_archive_map.png` |
| 8 | `genus_song_clusters.py` | Downloads songs for one genus (or a list, or `"ALL"`), measures librosa features, and runs an exploratory k-means check | `output/genus_clusters/<GENUS>/`, `data/audio/` |
| 9 | `song_vs_geo_distance.py` | H1: song distance vs great-circle distance with a Mantel test, per species, per genus and/or all songs pooled (`LEVELS`) | `output/song_vs_geo/` |
| 10 | `feature_quality.py` | Scores each librosa feature for noise: missing, zero, outliers, species signal, same-site repeatability, correlation with recording conditions | `output/feature_quality/` |
| 11 | `birdnet_embed.py` | One BirdNET (or Perch) embedding per recording, averaged over windows where the model hears the labelled species; `FEATURE_SET` in scripts 8, 9 and 12 switches to these | `output/genus_clusters/<GENUS>/embeddings_<MODEL>.csv` |
| 12 | `river_bank_test.py` | H3 on one river: does song distance jump across the river at the same geographic distance? MRM with permutations, per species and pooled | `output/river_test/<RIVER>/` |

Scripts 6–8 and 12 import `xc_banks_map.py`, so its settings (`STRICT_SONG`, `FOCAL_RIVERS`, thresholds) carry through to them.

## Scripts in `code/rnh_models/`, stage E (run in this order)

| # | Script | What it does |
|---|---|---|
| 01 | `01_song_distances.py` | Collects BirdNET embeddings and metadata; analysis set = recordings where BirdNET detected the labelled species, species with ≥ 10 such recordings from ≥ 5 sites; song distances |
| 02 | `02_resistance_raster.py` | 0.05° resistance raster from SWORD reach widths (land = 1, rivers up to `R_MAX`; 1000 main, 100 sensitivity) |
| 03 | `03_resistance_distance.py` | Pairwise effective (circuit-theory) resistance between recording nodes, as Circuitscape pairwise mode (sparse Laplacian solve) |
| 03b | `03b_check_solver.py` | Checks the solver against an exact dense solution |
| 04 | `04_species_mrm.py` | Per-species MRM: song on resistance (S), on geographic distance, on both; permutation p values, Holm/BH, jackknife SE; pairwise table for brms |
| 04b | `04b_log_distance_check.py` | Does resistance beat log(1 + km)? |
| 05 | `05_brms_models.R` | Hierarchical models in brms: S with genus and species-within-genus effects (M1–M3), and a pairwise model with a multi-membership recording effect (M4) |
| 06 | `06_tapajos_checks.py` | Tapajós cross-river test with Holm/BH, distance-overlap and different-recordist checks |
| 07 | `07_figures.py` | Figures (resistance map, per-species effects, R² comparison, Tapajós) |
| 08 | `08_report_numbers.py` | Every number quoted in the report, in one text file |
| 09 | `09_compare_runs.py` | Compares a PC run with the reference run, file by file |
| — | `download_xc_audio.py` | Re-downloads the Xeno-canto audio from the recording list |
| — | `run_pc.bat` | Runs 01–09 on Windows into a new `output/pc_run_<stamp>/` folder |

## Key definitions

- **Site**: lat/lon rounded to 0.01°.
- **Pure song**: every comma-separated type tag contains "song". Recordings tagged "call, song", and untagged recordings, are left out.
- **Usable song (Xeno-canto)**: pure song, quality A or B, no playback.
- **Bank has data**: at least 5 usable songs from at least 2 sites, within 100 km of the river.
- **"Testable" species–river pair**: both banks of one river have data for one species.
- **Left/right bank**: looking downstream.
- **Resistance distance**: effective resistance between two recording locations on a raster where land = 1 and rivers have resistance up to `R_MAX`.

## Data sources

- Xeno-canto: https://xeno-canto.org (API v3)
- Macaulay Library (Cornell): https://www.macaulaylibrary.org (metadata via GBIF; audio by research request)
- FNJV, Unicamp: https://www2.ib.unicamp.br/fnjv/ (metadata via GBIF)
- SWORD v17c (Altenau et al. 2021); GRWL (Allen & Pavelsky 2018); HydroSHEDS (Lehner et al. 2008)
- BirdNET 2.4 (Kahl et al. 2021)

## AI use statement

Claude (Anthropic) was used to help build and organize this repository. AI assistance helped me write, debug and annotate the analysis code, organize the scripts into the `main_workflow/` and `rnh_models/` folders, manage commits and pull requests, and draft this README and the other documentation (run order, pipeline diagram, setup notes). The research questions, hypotheses, analysis choices and interpretation of results are my own, and I reviewed the code and documentation before committing it.
