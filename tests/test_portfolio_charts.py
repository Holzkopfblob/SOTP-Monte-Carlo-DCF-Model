"""Portfolio-Diagramme: Filter auf Titel mit Gewicht, Alpha um 0, Heatmap nach Gruppe und ohne Zahlenflut."""
import numpy as np
import pandas as pd

from presentation.charts.portfolio import ZAHLEN_BIS


def _t():
    return pd.DataFrame({
        "Firma": ["A AG", "B Inc.", "C SE", "Cash (EUR)"], "Gruppe": ["Telko", None, "Telko", None],
        "Ist-Gewicht": [0.2, 0.0, 0.0, 0.8], "Ziel-Gewicht": [0.1, 0.0, 0.3, 0.6],
        "Vorsprung p. a.": [0.004, 0.009, -0.002, np.nan], "Rendite p. a.": [0.082, 0.087, 0.076, np.nan],
        "Hürde p. a.": [0.078, 0.078, 0.078, np.nan]})








