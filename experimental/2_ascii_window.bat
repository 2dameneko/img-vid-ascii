@echo off
chcp 65001 >nul
cd /d "%~dp0.."
rem GUI window viewer (no console window): pythonw is bundled with the venv.
start "" venv\Scripts\pythonw.exe .\src\ascii_window.py %*
