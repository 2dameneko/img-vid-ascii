@echo off
chcp 65001 >nul
cd /d "%~dp0.."
rem ASCII desktop mirror: shows the screen under this window as ASCII.
start "" venv\Scripts\pythonw.exe .\src\ascii_desktop.py %*
