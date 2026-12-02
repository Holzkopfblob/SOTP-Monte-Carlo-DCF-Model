import pandas as pd

from application.calibration_service import missing_actuals


def test_missing_actuals():
    termine = pd.DataFrame([
        ("CRM", "2026-12-02", "Q3 FY27 (nachbörslich)", "geschätzt"),   # fällig, kein Eintrag ⇒ melden
        ("MRVL", "2026-12-01", "Q3 FY27", "geschätzt"),                 # Eintrag am 02.12. ⇒ nicht
        ("DTE.DE", "2026-11-12", "Q3 2026 9M", "erledigt"),             # erledigt ⇒ nicht
        ("NVDA", "2026-12-03", "10-Q Q3 FY27", "geschätzt"),            # Zukunft ⇒ nicht
        ("VOW3.DE", "2026-11-30", "Bewertung prüfen", "geschätzt"),      # keine Meldung ⇒ nicht
    ], columns=["ticker", "datum", "ereignis", "status"]).assign(aktion="")
    real = pd.DataFrame({"firma": ["Marvell", "Salesforce"], "erfasst_am": ["2026-12-02", "2026-11-01"]})
    pos = [{"firma": "Marvell Technology, Inc.", "ticker": "MRVL"}, {"firma": "Salesforce, Inc.", "ticker": "CRM"},
           {"firma": "NVIDIA Corporation", "ticker": "NVDA"}]
    out = missing_actuals(termine, real, pos, "2026-12-02")
    assert out["ticker"].tolist() == ["CRM"]
    assert out["letzter_ist"].tolist() == ["2026-11-01"]
