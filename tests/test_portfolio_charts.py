"""Portfolio-Diagramme: Filter auf Titel mit Gewicht, Alpha um 0, Heatmap nach Gruppe und ohne Zahlenflut."""
import numpy as np
import pandas as pd

from presentation.charts.portfolio import ZAHLEN_BIS, corr_heatmap, holdings_chart, mit_gewicht, return_chart


def _t():
    return pd.DataFrame({
        "Firma": ["A AG", "B Inc.", "C SE", "Cash (EUR)"], "Gruppe": ["Telko", None, "Telko", None],
        "Ist-Gewicht": [0.2, 0.0, 0.0, 0.8], "Ziel-Gewicht": [0.1, 0.0, 0.3, 0.6],
        "Vorsprung p. a.": [0.004, 0.009, -0.002, np.nan], "Rendite p. a.": [0.082, 0.087, 0.076, np.nan],
        "Hürde p. a.": [0.078, 0.078, 0.078, np.nan]})


def test_mit_gewicht_laesst_beobachtungen_und_cash_weg():
    assert list(mit_gewicht(_t())["Firma"]) == ["A AG", "C SE"]
    assert list(mit_gewicht(_t(), alle=True)["Firma"]) == ["A AG", "B Inc.", "C SE"]


def test_return_chart_zeichnet_alpha_nicht_rendite():
    fig = return_chart(_t())
    xs = sorted(float(x) for tr in fig.data for x in tr.x)
    assert xs == [-0.002, 0.004]                                     # Alpha, B (ohne Gewicht) fehlt
    assert {tr.name for tr in fig.data} == {"Alpha ≥ 0 (schlägt den ETF)", "Alpha < 0"}
    assert len([x for tr in return_chart(_t(), alle=True).data for x in tr.x]) == 3


def test_heatmap_filtert_sortiert_nach_gruppe_und_spart_zahlen():
    names = ["A AG", "B Inc.", "C SE"]
    corr = pd.DataFrame(np.eye(3), index=names, columns=names)
    fig = corr_heatmap(corr, _t())
    assert list(fig.data[0].x) == ["A", "C"]                          # Gruppe Telko als Block, B ohne Gewicht fehlt
    big = [f"F{i}" for i in range(ZAHLEN_BIS + 1)]
    assert corr_heatmap(pd.DataFrame(np.eye(len(big)), index=big, columns=big)).data[0].text is None


def test_holdings_chart_beschriftet_erst_ab_einem_euro():
    held = pd.DataFrame({"Firma": ["A AG", "B AG"], "Gewinn €": [0.4, -87.0], "Gewinn %": [0.01, -0.044],
                         "Wert €": [40.0, 1900.0], "Gewicht": [0.004, 0.19]})
    fig = holdings_chart(held)
    assert list(fig.data[0].y) == ["B", "A"] and fig.data[0].text[1] == ""
