# Re-running the 2026-12-14 Keitt analysis on Jason's PC

The cloud run lives in `output\run_2026-12-14\` (marked by `CLOUD_RUN.txt`) and in `Keitt_package\`.
A PC run goes to a **new** folder, `output\pc_run_<date>_<time>\`. The scripts refuse to write to any
folder that holds `CLOUD_RUN.txt`, so the cloud results can't be overwritten.
At the end, `09_compare_runs.py` writes `COMPARISON.md` in the PC folder: PC vs. cloud, file by file.

## One-time setup (Anaconda Prompt)
Uses your existing env "antbird"; add the two geo packages the new scripts need (no-op if present):
```
conda install -n antbird -c conda-forge rasterio pyogrio
```
(env_keitt_windows.yml is only a fallback if that install conflicts.)
For the brms step (05) you also need R: install R from https://cran.r-project.org/bin/windows/base/,
the matching Rtools from https://cran.r-project.org/bin/windows/Rtools/, then in R:
```
install.packages(c("brms", "data.table"))
```
Without R, `run_pc.bat` skips step 05, runs everything else and notes the skip in `logs\TIMES.txt`.

## Start it (in the background)
From an Anaconda Prompt or a normal Command Prompt on the PC (e.g. via remote desktop):
```
start "keitt PC run" /min cmd /c "%USERPROFILE%\Desktop\Thamno-2026\code\keitt_2026-12-14\run_pc.bat"
```
It runs minimized; you can disconnect, but the PC must stay on and logged in.
Expected time: Python steps ~5 min; brms M1-M3 ~5-10 min (compiling); M4 ~1 h.

## Check progress / results
- `output\pc_run_<stamp>\logs\TIMES.txt`: start/end of each step, FAILED / SKIPPED lines
- `output\pc_run_<stamp>\logs\<step>.log`: each script's output
- `output\pc_run_<stamp>\COMPARISON.md`: deterministic outputs should say "match"; brms estimates should
  agree to ~0.01-0.02 (Monte-Carlo noise; Windows/R versions differ from the cloud's R 4.5.3)

## Run order (what run_pc.bat does)
01_song_distances.py, 02_resistance_raster.py, 03_resistance_distance.py, 03b_check_solver.py,
04_species_mrm.py, 04b_log_distance_check.py, 05_brms_models.R, 06_tapajos_checks.py,
07_figures.py, 08_report_numbers.py, 09_compare_runs.py
