# Startet die SOTP-App (Pult, http://localhost:8501) mit dem echten Depot. Fenster offen lassen; Schliessen beendet sie.
# Aufruf: Rechtsklick > Mit PowerShell ausfuehren, oder:  powershell -File scripts\start_app.ps1
# Depot- und Datenpfade: infrastructure/paths.py (Standard Vault 05_PRIVAT/Finanzen, per SOTP_* ueberschreibbar).
$repo = Split-Path -Parent $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
Set-Location $repo
$Host.UI.RawUI.WindowTitle = "SOTP-App (localhost:8501) - Fenster schliessen beendet die App"
& "$repo\.venv\Scripts\python.exe" -X utf8 -m uvicorn web.app:app --port 8501
