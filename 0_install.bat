@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python 3.10+ not found on PATH. Install it from python.org
  echo        ^(tick "Add python.exe to PATH"^) and re-run this script.
  exit /b 1
)

if not exist venv\ (
  echo Creating virtual environment...
  python -m venv venv
  if errorlevel 1 (echo ERROR: could not create venv & exit /b 1)
)
call venv\Scripts\activate || (echo ERROR: activate failed & exit /b 1)

echo Upgrading pip...
python -m pip install --upgrade pip --quiet

echo Installing Python dependencies...
pip install -r requirements.txt
if errorlevel 1 (echo ERROR: pip install failed & exit /b 1)

echo Installing the img-vid-ascii package ^(img2ascii / asciiplay / ...^)...
pip install . --quiet
if errorlevel 1 (echo ERROR: package install failed & exit /b 1)

echo Building the optional Rust accelerator ^(rust\ascii_core^)...
where cargo >nul 2>nul
if errorlevel 1 (
  echo Rust toolchain not found - skipping the accelerator.
  echo The tools run on the pure-Python backend ^(fully functional^).
  goto after_rust
)
pip install --quiet maturin
call maturin build --release -m rust\ascii_core\Cargo.toml -i python
if errorlevel 1 (
  echo WARNING: Rust build failed - using the pure-Python backend.
  goto after_rust
)
for %%f in (rust\ascii_core\target\wheels\*.whl) do pip install --quiet --force-reinstall "%%f"
:after_rust

echo Installing FFmpeg via ffmpeg-downloader...
ffdl install
if errorlevel 1 (
  echo WARNING: FFmpeg auto-install failed.
  echo Either install FFmpeg manually and put "ffmpeg" on PATH,
  echo or re-run: ffdl install
)

echo Copying FFmpeg into the installation folder...
python -c "import os, shutil, ffmpeg_downloader as ffdl; src=os.path.dirname(ffdl.ffmpeg_path); dst=os.path.join(os.getcwd(),'ffmpeg'); os.makedirs(dst, exist_ok=True); [shutil.copy2(os.path.join(src,f), dst) for f in os.listdir(src) if f.lower().split('.')[0] in ('ffmpeg','ffplay','ffprobe')]"
if errorlevel 1 (
  echo WARNING: could not copy FFmpeg into the installation folder.
  echo The tools will fall back to ffmpeg-downloader or system PATH.
)
del "%LOCALAPPDATA%\img-vid-ascii\encoder_bench.json" 2>nul

echo.
echo Self-check...
venv\Scripts\python.exe -c "import ascii_common, ascii_converter, ascii_player, ascii_recorder, ascii_window, ascii_desktop, charsets"
if errorlevel 1 (echo ERROR: modules not importable & exit /b 1)
echo Modules OK
venv\Scripts\python.exe -c "import ascii_core; print('Rust accelerator OK')" 2>nul || echo Accelerator: pure-Python backend
where img2ascii >nul 2>nul && echo CLI entry points OK (img2ascii / asciiplay / ascii2video / asciiwin / asciidesk)

echo.
echo ============ Installation complete ============
echo Console player:  1_play_ascii.bat "video.mp4"  (live ASCII in terminal;
echo                  W save .ascii, V save .mp4, P frame .png, R frame .txt)
echo                  1_play_ascii.bat "file.ascii" (play a saved file)
echo Scripts:         img2ascii / asciiplay / ascii2video / asciiwin / asciidesk
echo Help:            run any tool without arguments for the full help
exit /b 0
