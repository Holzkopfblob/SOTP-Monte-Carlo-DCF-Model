# Startet das SOTP-Pult (http://localhost:8502) neben der Streamlit-App. Fenster offen lassen; Schliessen beendet es.
# Aufruf: Rechtsklick > Mit PowerShell ausfuehren, oder:  powershell -File scripts\start_web.ps1
# Pfade wie die Streamlit-App: infrastructure/paths.py (Standard Vault 05_PRIVAT/Finanzen, per SOTP_* ueberschreibbar).
$repo = Split-Path -Parent $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
Set-Location $repo
$Host.UI.RawUI.WindowTitle = "SOTP-Pult (localhost:8502) - Fenster schliessen beendet es"
& "$repo\.venv\Scripts\python.exe" -X utf8 -m uvicorn web.app:app --port 8502
