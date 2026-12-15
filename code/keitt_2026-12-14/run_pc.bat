@echo off
REM ======================================================================
REM run_pc.bat -- re-runs the 2026-12-14 Keitt analysis ON THIS PC.
REM Output: Thamno-2026\output\pc_run_<date>_<time>\  (a new folder every run)
REM The cloud run in output\run_2026-12-14\ is never touched (the scripts
REM refuse to write to any folder containing CLOUD_RUN.txt).
REM Needs: conda env "antbird" (+ rasterio, pyogrio: see HOW_TO_RUN_ON_PC.md);
REM        for step 05 also R + brms (see HOW_TO_RUN_ON_PC.md). If R is
REM        missing, step 05 is skipped and the rest still runs.
REM ======================================================================
setlocal enabledelayedexpansion
set "ROOT=%USERPROFILE%\Desktop\Thamno-2026"
set "HERE=%~dp0"
for /f %%d in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd_HHmm"') do set "STAMP=%%d"
set "THAMNO_ROOT=%ROOT%"
set "THAMNO_OUT=%ROOT%\output\pc_run_%STAMP%"
set "THAMNO_CODE=%ROOT%\code"
set "THAMNO_CLOUD=%ROOT%\output\run_2026-12-14"
set "PYTHONUTF8=1"
mkdir "%THAMNO_OUT%\logs" 2>nul
set "TL=%THAMNO_OUT%\logs\TIMES.txt"
echo PC run started %date% !time! > "%TL%"

call "%USERPROFILE%\anaconda3\condabin\conda.bat" activate antbird
if errorlevel 1 (echo Could not activate conda env antbird >> "%TL%" & exit /b 1)

for %%s in (01_song_distances 02_resistance_raster 03_resistance_distance 03b_check_solver 04_species_mrm 04b_log_distance_check) do (
  echo %%s start !time! >> "%TL%"
  python "%HERE%%%s.py" > "%THAMNO_OUT%\logs\%%s.log" 2>&1 || echo %%s FAILED >> "%TL%"
  echo %%s end   !time! >> "%TL%"
)

REM ---- step 05: brms (R). Uses Rscript on PATH, else the newest C:\Program Files\R\R-*\bin\Rscript.exe
set "RS="
for /f "delims=" %%r in ('where Rscript 2^>nul') do if not defined RS set "RS=%%r"
if not defined RS for /f "delims=" %%r in ('dir /b /ad /o-n "C:\Program Files\R\R-*" 2^>nul') do if not defined RS set "RS=C:\Program Files\R\%%r\bin\Rscript.exe"
if defined RS (
  echo 05_brms_models start !time! using "%RS%" >> "%TL%"
  "%RS%" "%HERE%05_brms_models.R" > "%THAMNO_OUT%\logs\05_brms_models.log" 2>&1 || echo 05_brms_models FAILED >> "%TL%"
  echo 05_brms_models end   !time! >> "%TL%"
) else (
  echo 05_brms_models SKIPPED: Rscript not found >> "%TL%"
)

for %%s in (06_tapajos_checks 07_figures 08_report_numbers 09_compare_runs) do (
  echo %%s start !time! >> "%TL%"
  python "%HERE%%%s.py" > "%THAMNO_OUT%\logs\%%s.log" 2>&1 || echo %%s FAILED >> "%TL%"
  echo %%s end   !time! >> "%TL%"
)
echo PC run finished %date% !time! >> "%TL%"
echo Done. See "%THAMNO_OUT%\COMPARISON.md"
endlocal
