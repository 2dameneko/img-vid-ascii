@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  echo Run 0_install.bat first.
  exit /b 1
)
venv\Scripts\python.exe .\src\ascii_player.py %*
