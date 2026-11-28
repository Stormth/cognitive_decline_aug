@echo off
REM ============================================================
REM Windows self-test: dry-run all scripts (no real data needed)
REM Run from Explorer (double-click) or: scripts\smoke_test.bat
REM All output is toy data written to local outputs/ only.
REM ============================================================
cd /d "%~dp0.."

echo.
echo === Exp0 text baseline ===
python -m src.exp0_baseline.train_text --dry-run
if errorlevel 1 goto fail

echo.
echo === Exp0 audio baseline ===
python -m src.exp0_baseline.train_audio --dry-run
if errorlevel 1 goto fail

echo.
echo === Data preparation (toy) ===
python -m src.data.prepare_data --dry-run
if errorlevel 1 goto fail

echo.
echo === Exp1 generation ===
python -m src.exp1_text_aug.generate --dry-run
if errorlevel 1 goto fail

echo.
echo === Exp1 filtering ===
python -m src.exp1_text_aug.filter --dry-run
if errorlevel 1 goto fail

echo.
echo === Exp1 evaluation (factor sweep + McNemar) ===
python -m src.exp1_text_aug.evaluate --dry-run
if errorlevel 1 goto fail

echo.
echo ============================================================
echo ALL PASSED - chain is working.
echo ============================================================
exit /b 0

:fail
echo.
echo FAILED - see the error above.
exit /b 1
