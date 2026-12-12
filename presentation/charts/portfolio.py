"""Diagramme der Portfolio-Ansicht (Plotly, Farben aus presentation.theme).

Farbregeln (dataviz-Skill, validiert): Ist = secondary (orange), Ziel = primary (blau); das Paar besteht die
CVD-Prüfung, Orange liegt unter 3:1 Kontrast ⇒ Werte immer zusätzlich als Beschriftung/Tabelle.
Polarität (Kauf/Verkauf, Upside +/−, Korrelation) = dieselben zwei Pole, Mitte neutral.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from presentation.format import num, pct, short_name

from presentation.charts.common import COLORS, TEMPLATE, hex_to_rgba, p1_p99_range
from presentation.theme.tokens import GRID, INK_MUTED, LINE, PLOTLY_FONT

IST, ZIEL = COLORS["secondary"], COLORS["primary"]
POS, NEG, MID = COLORS["primary"], COLORS["secondary"], GRID
FONT = PLOTLY_FONT
MUTED = INK_MUTED
ZERO = "#c3c9d3"          # Nulllinie: etwas kräftiger als das Gitter
ZAHLEN_BIS = 15           # Heatmap: Zahlen in den Zellen nur bis zu so vielen Titeln, sonst nur im Hover


def _layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(template=TEMPLATE, height=height, font=FONT, margin=dict(l=8, r=16, t=36, b=8),
                      plot_bgcolor="white", paper_bgcolor="white", hoverlabel=dict(font_size=13), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=LINE)
    return fig


def mit_gewicht(t: pd.DataFrame, alle: bool = False) -> pd.DataFrame:
    """Titel ohne Cash; ohne *alle* nur gehaltene oder zum Kauf vorgesehene (Ist oder Ziel > 0)."""
    d = t[t["Firma"] != CASH]
    return d if alle else d[(d["Ist-Gewicht"].abs() > 1e-4) | (d["Ziel-Gewicht"].abs() > 1e-4)]


# Gruppenfarben: dataviz-Referenzpalette in fester Reihenfolge, je Gruppe fest zugeordnet (Farbe folgt der Gruppe,
# nicht dem Rang). Validiert (validate_palette.js, light): CVD worst 9,1, Normalsicht 19,6; Kontrast < 3:1 bei
# Aqua/Gelb/Magenta ⇒ Rechtecke immer mit Namen und Prozent beschriftet. Cash = neutrales Grau.
GROUP_COLORS = {
    "Telko": "#2a78d6", "Halbleiter/Elektronik": "#eb6834", "Industrie": "#1baf7a", "Gesundheit": "#eda100",
    "Software/IT": "#e87ba4", "Auto": "#008300", "Konsum": "#6250d6",
}
EXTRA_COLORS = ["#e34948", "#8a6d3b", "#4b5563"]     # weitere Gruppen (selten); mehr ⇒ in „Sonstige“ falten
CASH_COLOR = "#a3abb8"
CASH = "Cash (EUR)"


_short = short_name


def group_weights(t: pd.DataFrame) -> pd.DataFrame:
    """Ist- und Ziel-Gewicht je Gruppe (Cash als eigene Zeile), Anzahl Titel > 0,5 % je Seite."""
    d = t.copy()
    d["Gruppe"] = np.where(d["Firma"] == CASH, CASH, d["Gruppe"].fillna("Ohne Gruppe"))
    g = d.groupby("Gruppe")[["Ist-Gewicht", "Ziel-Gewicht"]].sum()
    return g.loc[(g.abs() > 1e-4).any(axis=1)]


def _group_color(name: str, others: list[str]) -> str:
    if name == CASH:
        return CASH_COLOR
    if name in GROUP_COLORS:
        return GROUP_COLORS[name]
    return EXTRA_COLORS[others.index(name) % len(EXTRA_COLORS)]


def group_treemaps(t: pd.DataFrame) -> go.Figure:
    """Zwei Rechtecke (Ist | Ziel), Fläche = Gewicht: Gruppen, darin die Titel. Farbe folgt der Gruppe, Cash grau."""
    d = t.copy()
    d["Gruppe"] = np.where(d["Firma"] == CASH, CASH, d["Gruppe"].fillna("Ohne Gruppe"))
    others = sorted(x for x in d["Gruppe"].unique() if x not in GROUP_COLORS and x != CASH)
    fig = go.Figure()
    for i, (col, label) in enumerate((("Ist-Gewicht", "Ist"), ("Ziel-Gewicht", "Ziel"))):
        s = d[d[col] > 1e-4]
        g = s.groupby("Gruppe")[col].sum()
        # Cash ist ein einzelnes Rechteck ohne Untertitel
        blatt = s[s["Gruppe"] != CASH]
        ids = [*g.index, *(f"{x}/{f}" for x, f in zip(blatt["Gruppe"], blatt["Firma"]))]
        namen = [*("Cash" if x == CASH else x for x in g.index), *(_short(f) for f in blatt["Firma"])]
        eltern = [""] * len(g) + list(blatt["Gruppe"])
        werte = [*g.astype(float), *blatt[col].astype(float)]
        farben = [_group_color(x, others) for x in [*g.index, *blatt["Gruppe"]]]
        x0 = 0.0 if i == 0 else 0.51
        fig.add_treemap(ids=ids, labels=namen, parents=eltern, values=werte, branchvalues="total", name=label,
                        marker=dict(colors=farben, line=dict(color="white", width=1)),
                        text=[pct(v, 1) for v in werte], textinfo="label+text", tiling=dict(pad=1),
                        hovertemplate=label + " · %{label}<br>%{text} vom Depot<extra></extra>",
                        pathbar=dict(visible=False), domain=dict(x=[x0, x0 + 0.49], y=[0, 1]))
        # Ist: jeder gehaltene Titel (auch Reste), wie im Dumbbell; Ziel: nur Titel über 0,5 %.
        n = int((d.loc[d["Firma"] != CASH, col] > (0 if col == "Ist-Gewicht" else 0.005)).sum())
        fig.add_annotation(text=f"<b>{label}</b> · {n} Titel", x=x0, y=1.0, xref="paper", yref="paper", showarrow=False,
                           xanchor="left", yanchor="bottom", font=dict(size=14, color="#1f2633"))
    _layout(fig, 520)
    return fig


def dumbbell_chart(t: pd.DataFrame) -> go.Figure:
    """Ist → Ziel je Titel: grauer Punkt = Ist, farbiger Punkt = Ziel (blau aufstocken, orange abbauen), Linie dazwischen.
    Sortiert nach Ziel; Cash unten. Gehaltene Titel immer (auch 25-€-Reste verlangen eine Entscheidung), Beobachtungen
    nur mit Ziel ≥ 0,5 % (sonst ~85 Zeilen ohne Aussage)."""
    d = t[(t["Ist-Gewicht"].abs() > 0) | (t["Ziel-Gewicht"].abs() >= 0.005)].copy()
    cash = d[d["Firma"] == CASH]
    d = pd.concat([cash, d[d["Firma"] != CASH].sort_values(["Ziel-Gewicht", "Ist-Gewicht"])])
    names = [_short(n) for n in d["Firma"]]
    ist, ziel = d["Ist-Gewicht"].to_numpy(), d["Ziel-Gewicht"].to_numpy()
    up = ziel > ist + 1e-3
    down = ziel < ist - 1e-3
    fig = go.Figure()
    for mask, color in ((up, POS), (down, NEG)):
        xs, ys = [], []
        for n, a_, b_ in zip(np.array(names)[mask], ist[mask], ziel[mask]):
            xs += [a_, b_, None]
            ys += [n, n, None]
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=hex_to_rgba(color, 0.45), width=2),
                        hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=ist, y=names, mode="markers", name="Ist",
                    marker=dict(size=10, color="#a3abb8", line=dict(color="white", width=2)),
                    hovertemplate="%{y}<br>Ist: %{x:.1%}<extra></extra>")
    zc = np.where(up, POS, np.where(down, NEG, "#5b6475"))
    fig.add_scatter(x=ziel, y=names, mode="markers+text", name="Ziel", showlegend=False,
                    marker=dict(size=12, color=zc, line=dict(color="white", width=2)),
                    text=[f"{pct(z, 0)}" if abs(z - i) > 1e-3 or z > 0.004 else "" for z, i in zip(ziel, ist)],
                    textposition="middle right", textfont=dict(color=MUTED, size=12), cliponaxis=False,
                    customdata=np.column_stack([ist, ziel - ist]),
                    hovertemplate="%{y}<br>Ziel: %{x:.1%} (Ist %{customdata[0]:.1%}, Δ %{customdata[1]:+.1%})<extra></extra>")
    # Legendeneinträge für die Richtung (Farbe nie allein: Legende + Prozent-Beschriftung)
    for color, label in ((POS, "Ziel · aufstocken"), (NEG, "Ziel · abbauen")):
        fig.add_scatter(x=[None], y=[None], mode="markers", name=label, marker=dict(size=12, color=color))
    fig.update_layout(legend=dict(orientation="h", y=1.06, x=0, title=None))
    hi = float(max(ist.max(initial=0), ziel.max(initial=0)))
    fig.update_xaxes(tickformat=".0%", title=None, range=[-0.012, hi * 1.12 + 0.01])   # Luft links: Punkte bei 0 % frei
    fig.update_yaxes(title=None, categoryorder="array", categoryarray=names, showgrid=True, ticksuffix="  ")
    return _layout(fig, max(320, 30 * len(names) + 90))


def wealth_chart(samples: dict, stats_ist: dict, stats_ziel: dict, horizon: int) -> go.Figure:
    """Verteilung des Depotwerts in *horizon* Jahren: Ist vs. Ziel als Dichtekurven, P5/P50/P95 markiert."""
    # P1–P99 over Ist and Ziel together; today's value always stays in view.
    lo, hi = p1_p99_range(np.concatenate([np.asarray(v) for v in samples.values()]), stats_ziel["start"])
    grid = np.linspace(lo, hi, 160)
    fig = go.Figure()
    for key, color in (("Ist", IST), ("Ziel", ZIEL)):
        dens, edges = np.histogram(samples[key], bins=grid, density=True)
        x = (edges[:-1] + edges[1:]) / 2
        dens = np.convolve(dens, np.ones(5) / 5, mode="same")
        fig.add_scatter(x=x, y=dens, name=key, mode="lines", line=dict(color=color, width=2),
                        fill="tozeroy", fillcolor=hex_to_rgba(color, 0.12),
                        hovertemplate=key + ": %{x:,.0f} €<extra></extra>")
    top = 0
    for tr in fig.data:
        top = max(top, max(tr.y))
    start = stats_ziel["start"]
    fig.add_vline(x=start, line=dict(color=MUTED, width=1, dash="dot"))
    fig.add_annotation(x=start, y=top * 1.05, text=f"heute {num(start, 0)} €", showarrow=False,
                       font=dict(color=MUTED, size=12), yanchor="bottom")
    for q, label in (("p5", "P5"), ("p50", "P50"), ("p95", "P95")):
        fig.add_vline(x=stats_ziel[q], line=dict(color=ZIEL, width=1, dash="dash"))
        left = stats_ziel[q] < start          # label points away from the "heute" line, never across it
        fig.add_annotation(x=stats_ziel[q], y=top * 0.92, text=f"{label} {num(stats_ziel[q], 0)} €", showarrow=False,
                           font=dict(color=MUTED, size=11), xanchor="right" if left else "left",
                           xshift=-4 if left else 4)
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.1, x=0, title=None))
    fig.update_xaxes(title=f"Depotwert in {horizon} Jahren (€, P1–P99)", tickformat=",.0f", range=[lo, hi])
    fig.update_yaxes(showticklabels=False, title=None, showgrid=False)
    return _layout(fig, 360)


def holdings_chart(held: pd.DataFrame) -> go.Figure:
    """Bestand: Gewinn/Verlust je Position in € (Balken, blau/orange), nach Gewinn sortiert (größter Verlust unten);
    Text = € und % vom Einstand, erst ab 1 € (sonst Rauschen); ohne Einstand grau."""
    d = held.assign(_g=held["Gewinn €"].fillna(0.0)).sort_values("_g")
    names = [_short(n) for n in d["Firma"]]
    g = d["_g"]
    fig = go.Figure()
    fig.add_bar(y=names, x=g, orientation="h",
                marker=dict(color=["#c3c9d3" if np.isnan(v) else POS if v >= 0 else NEG for v in d["Gewinn €"]],
                            cornerradius=4),
                text=["Einstand fehlt" if np.isnan(v) else
                      f"{num(v, 0, signed=True)} € ({pct(pc, 1, signed=True)})" if abs(v) >= 1 else ""
                      for v, pc in zip(d["Gewinn €"], d["Gewinn %"])],
                textposition="outside", cliponaxis=False, textfont=dict(color=MUTED, size=12),
                customdata=np.column_stack([d["Wert €"], d["Gewicht"], d["Gewinn %"].fillna(0.0)]),
                hovertemplate="%{y}<br>Gewinn: %{x:,.0f} € (%{customdata[2]:+.1%})<br>"
                              "Wert %{customdata[0]:,.0f} € · %{customdata[1]:.1%} des Depots<extra></extra>")
    fig.add_vline(x=0, line=dict(color=ZERO, width=1))
    fig.update_layout(showlegend=False, bargap=0.4)
    # Room for the outside labels so the longest bar's text never runs into the company names.
    lo, hi = float(min(g.min(), 0.0)), float(max(g.max(), 0.0))
    pad = 0.45 * max(hi - lo, 1.0)
    fig.update_xaxes(tickformat=",.0f", title="Gewinn/Verlust seit Kauf (€)",
                     range=[lo - (pad if lo < 0 else 0), hi + (pad if hi > 0 else 0)])
    fig.update_yaxes(categoryorder="array", categoryarray=names)
    return _layout(fig, max(260, 28 * len(names) + 90))


def return_chart(t: pd.DataFrame, alle: bool = False) -> go.Figure:
    """Faktor-Modus: Alpha p. a. je Titel um 0 (Rendite zum Kurs − Messlatte ETF), blau > 0, orange < 0, Text mit
    Vorzeichen (Farbe nie allein). Länge = Alpha, nicht Rendite: Die Rendite liegt bei allen nahe der Messlatte, der
    Unterschied wäre ab 0 gezeichnet unsichtbar. Ohne *alle* nur Titel mit Ist oder Ziel > 0."""
    d = mit_gewicht(t, alle).sort_values("Vorsprung p. a.")
    names = [_short(n) for n in d["Firma"]]
    a = d["Vorsprung p. a."]
    fig = go.Figure()
    for mask, color, label in ((a >= 0, POS, "Alpha ≥ 0 (schlägt den ETF)"), (a < 0, NEG, "Alpha < 0")):
        s = d[mask]
        fig.add_bar(y=[_short(n) for n in s["Firma"]], x=s["Vorsprung p. a."], orientation="h", name=label,
                    marker=dict(color=color, cornerradius=4),
                    text=["0,0 %" if abs(v) < 5e-4 else pct(v, 1, signed=True) for v in s["Vorsprung p. a."]],
                    textposition="outside",
                    cliponaxis=False, textfont=dict(color=MUTED, size=12),
                    customdata=np.column_stack([s["Rendite p. a."], s["Hürde p. a."], s["Ist-Gewicht"],
                                                s["Ziel-Gewicht"]]),
                    hovertemplate="%{y}<br>Alpha p. a.: %{x:+.2%}<br>Rendite p. a. %{customdata[0]:.1%} · "
                                  "Messlatte %{customdata[1]:.1%}<br>Ist %{customdata[2]:.1%} → Ziel "
                                  "%{customdata[3]:.1%}<extra></extra>")
    fig.add_vline(x=0, line=dict(color=ZERO, width=1))
    lo, hi = float(min(a.min() if len(a) else 0.0, 0.0)), float(max(a.max() if len(a) else 0.0, 0.0))
    pad = 0.3 * max(hi - lo, 0.002)        # Platz für die Beschriftung außen, nur auf Seiten mit Werten
    fig.update_layout(legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None), bargap=0.35,
                      barmode="overlay")
    fig.update_xaxes(tickformat="+.1%", title="Alpha p. a. (Rendite zum Kurs − Messlatte ETF)",
                     range=[lo - (pad if lo < 0 else pad * 0.1), hi + (pad if hi > 0 else pad * 0.1)])
    fig.update_yaxes(categoryorder="array", categoryarray=names)
    return _layout(fig, max(300, 26 * len(names) + 110))


def upside_chart(t: pd.DataFrame, alle: bool = False) -> go.Figure:
    """Altmodus: Potenzial (fairer Wert / Kurs − 1) je Titel, Pole blau (+) / orange (−); Raute = erwartet über den
    Horizont. Ohne *alle* nur Titel mit Ist oder Ziel > 0."""
    d = mit_gewicht(t, alle).sort_values("Upside P50")
    names = [_short(n) for n in d["Firma"]]
    fig = go.Figure()
    fig.add_bar(y=names, x=d["Upside P50"], orientation="h", name="Potenzial",
                marker=dict(color=[POS if v >= 0 else NEG for v in d["Upside P50"]], cornerradius=4),
                text=[f"{pct(v, 0, signed=True)}" for v in d["Upside P50"]], textposition="outside", cliponaxis=False,
                textfont=dict(color=MUTED, size=12), hovertemplate="%{y}<br>Potenzial: %{x:+.0%}<extra></extra>")
    fig.add_scatter(y=names, x=d["E[R] Horizont"], mode="markers", name="Erwartet über den Horizont",
                    marker=dict(symbol="diamond", size=10, color="#1f2633", line=dict(color="white", width=2)),
                    hovertemplate="%{y}<br>Erwartet: %{x:+.0%}<extra></extra>")
    fig.add_vline(x=0, line=dict(color=ZERO, width=1))
    fig.update_layout(legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None), bargap=0.35)
    fig.update_xaxes(tickformat="+.0%", title=None)
    return _layout(fig, max(300, 26 * len(names) + 110))


def risk_contribution_chart(t: pd.DataFrame) -> go.Figure:
    """Beitrag je Gruppe zum Verlust in den schlechtesten 5 % der Szenarien (Expected Shortfall, Euler-Zerlegung,
    relativ zu Cash), Ist (orange) gegen Ziel (blau). Positiv = trägt zum Verlust bei; Werte als Beschriftung."""
    d = t[t["Firma"] != CASH].copy()
    d["Gruppe"] = d["Gruppe"].fillna("Ohne Gruppe")
    g = -d.groupby("Gruppe")[["P5-Beitrag Ist €", "P5-Beitrag Ziel €"]].sum()
    g = g.loc[(g.abs() > 0.5).any(axis=1)].sort_values("P5-Beitrag Ziel €")
    fig = go.Figure()
    for col, label, color in (("P5-Beitrag Ist €", "Ist", IST), ("P5-Beitrag Ziel €", "Ziel", ZIEL)):
        fig.add_bar(y=g.index, x=g[col], orientation="h", name=label, marker=dict(color=color, cornerradius=4),
                    text=[f"{num(v, 0)} €" if abs(v) >= 0.5 else "" for v in g[col]], textposition="outside",
                    cliponaxis=False,
                    textfont=dict(color=MUTED, size=12),
                    hovertemplate=label + " · %{y}<br>Verlustbeitrag: %{x:,.0f} €<extra></extra>")
    fig.add_vline(x=0, line=dict(color="#c3c9d3", width=1))
    fig.update_layout(barmode="group", bargap=0.3, legend=dict(orientation="h", y=1.08, x=0, title=None))
    hi = float(max(g.to_numpy().max(initial=0), 1.0))
    lo = float(min(g.to_numpy().min(initial=0), 0.0))
    fig.update_xaxes(tickformat=",.0f", title="Beitrag zum Verlust im schlechtesten 5-%-Fall (€)",
                     range=[lo * 1.3, hi * 1.3])
    return _layout(fig, max(280, 52 * len(g) + 100))


def corr_heatmap(corr: pd.DataFrame, t: pd.DataFrame | None = None, alle: bool = False) -> go.Figure:
    """Korrelation der Wochenrenditen (EUR) als divergierende Heatmap um 0. Mit *t*: ohne *alle* nur Titel mit Ist
    oder Ziel > 0, nach Gruppe sortiert (gemeinsame Branchenrisiken stehen als Block beieinander). Zahlen in den
    Zellen nur bis ZAHLEN_BIS Titel, darüber nur im Hover."""
    if t is not None:
        d = mit_gewicht(t, alle).assign(_g=lambda x: x["Gruppe"].fillna("~"))
        order = [n for n in d.sort_values(["_g", "Firma"])["Firma"] if n in corr.index]
        corr = corr.loc[order, order]
    short = [_short(n) for n in corr.index]
    zahlen = len(short) <= ZAHLEN_BIS
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=short, y=short, zmin=-1, zmax=1, zmid=0,
        colorscale=[[0, NEG], [0.5, MID], [1, POS]], xgap=2, ygap=2,
        text=np.round(corr.values, 2) if zahlen else None, texttemplate="%{text:.2f}" if zahlen else None,
        textfont=dict(size=11),
        hovertemplate="%{y} ↔ %{x}: %{z:.2f}<extra></extra>",
        colorbar=dict(thickness=10, len=0.8, title=dict(text="ρ", side="top"))))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, tickangle=-40)
    return _layout(fig, max(380, 20 * len(short) + 160))


ETF_FARBE = COLORS["neutral"]   # Messlatte: grau gestrichelt, das Depot bleibt die eine Akzentfarbe


def verlauf_chart(v: pd.DataFrame) -> go.Figure:
    """Entwicklung in €: Depotwert (blau) gegen dieselben Käufe/Verkäufe im Weltmarkt-ETF (grau gestrichelt);
    netto investiert als feine Stufenlinie. Abstand Depot − ETF = Vorsprung der Auswahl in €. Unten (orange Fläche):
    Rückgang des Ergebnisses vom bisherigen Hoch in € (geldgewichtet: kleine Anfangsbeträge bleiben klein)."""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06)
    fig.add_scatter(x=v.index, y=v["Netto investiert €"], name="Netto investiert", mode="lines",
                    line=dict(color=ZERO, width=1.5, shape="hv"),
                    hovertemplate="Netto investiert %{y:,.0f} €<extra></extra>", row=1, col=1)
    fig.add_scatter(x=v.index, y=v["ETF gleiche Käufe €"], name="ETF bei gleichen Käufen", mode="lines",
                    line=dict(color=ETF_FARBE, width=2, dash="dash"),
                    hovertemplate="ETF bei gleichen Käufen %{y:,.0f} €<extra></extra>", row=1, col=1)
    fig.add_scatter(x=v.index, y=v["Depot €"], name="Depot (Aktien)", mode="lines", line=dict(color=POS, width=2.5),
                    customdata=v["Depot €"] - v["ETF gleiche Käufe €"],
                    hovertemplate="Depot %{y:,.0f} € (%{customdata:+,.0f} € zum ETF)<extra></extra>", row=1, col=1)
    fig.add_scatter(x=v.index, y=v["Rückgang vom Hoch €"], name="Rückgang vom Ergebnis-Hoch", mode="lines",
                    fill="tozeroy", line=dict(color=NEG, width=1), fillcolor=hex_to_rgba(NEG, 0.25),
                    customdata=v["Rückgang vom Hoch"],
                    hovertemplate="Rückgang vom Ergebnis-Hoch %{y:,.0f} € (%{customdata:.1%})<extra></extra>",
                    row=2, col=1)
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.08, x=0))
    fig.update_yaxes(tickformat=",.0f", ticksuffix=" €", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(tickformat=",.0f", ticksuffix=" €", title="vom Hoch", row=2, col=1)
    return _layout(fig, 460)


def ergebnis_chart(v: pd.DataFrame) -> go.Figure:
    """Ergebnis in € seit Start: Depot (blau) gegen dasselbe Geld an denselben Tagen im ETF (grau gestrichelt).
    Abstand der Linien = was die Auswahl gegenüber dem ETF gebracht oder gekostet hat."""
    ni = v["Netto investiert €"]
    d, e = v["Depot €"] - ni, v["ETF gleiche Käufe €"] - ni
    fig = go.Figure()
    fig.add_scatter(x=v.index, y=e, name="Stattdessen im ETF", mode="lines",
                    line=dict(color=ETF_FARBE, width=2, dash="dash"), hovertemplate="ETF %{y:+,.0f} €<extra></extra>")
    fig.add_scatter(x=v.index, y=d, name="Depot", mode="lines", line=dict(color=POS, width=2.5), customdata=d - e,
                    hovertemplate="Depot %{y:+,.0f} € (%{customdata:+,.0f} € zum ETF)<extra></extra>")
    fig.add_hline(y=0, line=dict(color=ZERO, width=1))
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.08, x=0))
    fig.update_yaxes(tickformat="+,.0f", ticksuffix=" €", title="Ergebnis")
    return _layout(fig, 340)


def beitrag_chart(b: pd.Series, namen: dict[str, str]) -> go.Figure:
    """Wasserfall (waagrecht): Ergebnis € je Titel seit Start, größter Gewinn oben, Verluste unten, Summe als letzter
    Balken = Ergebnis des Depots. Blau Gewinn, orange Verlust; verkaufte Titel zählen mit."""
    summe = float(b.sum())
    b = b[b.abs() >= 0.5].sort_values(ascending=False)   # Titel unter 0,5 € fallen weg, zählen aber in der Summe
    y = [_short(namen.get(t, t)) for t in b.index]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=[*y, "Summe"], x=[*b.to_numpy(), summe],   # Summe absolut: inkl. Kleinstbeträge
        measure=["relative"] * len(b) + ["absolute"],
        increasing=dict(marker=dict(color=POS)), decreasing=dict(marker=dict(color=NEG)),
        totals=dict(marker=dict(color=MUTED)), connector=dict(line=dict(color=GRID, width=1)),
        text=[f"{num(v, 0, signed=True)} €" for v in b] + [f"{num(summe, 0, signed=True)} €"],
        textposition="outside", cliponaxis=False, textfont=dict(color=MUTED, size=12),
        hovertemplate="%{y}: %{x:+,.0f} €<extra></extra>"))
    fig.update_layout(showlegend=False)
    lo, hi = float(min(0.0, b.cumsum().min(), summe)), float(max(0.0, b.cumsum().max(), summe))
    pad = 0.25 * max(hi - lo, 1.0)
    fig.update_xaxes(tickformat=",.0f", ticksuffix=" €", range=[lo - pad, hi + pad], title="Ergebnis seit Start (€)")
    fig.update_yaxes(autorange="reversed")         # größter Gewinn oben, Summe unten
    return _layout(fig, max(280, 24 * (len(y) + 1) + 90))


def gewichte_chart(w: pd.DataFrame) -> go.Figure:
    """Gestapelte Flächen: Anteil je Gruppe am Aktiendepot im Zeitverlauf (Farben wie die Gruppen-Rechtecke)."""
    order = [x for x in GROUP_COLORS if x in w.columns] + sorted(x for x in w.columns if x not in GROUP_COLORS)
    others = [x for x in order if x not in GROUP_COLORS]
    fig = go.Figure()
    for g in order:
        fig.add_scatter(x=w.index, y=w[g], name=g, mode="lines", stackgroup="eins", line=dict(width=0.5, color="white"),
                        fillcolor=_group_color(g, others), hovertemplate=g + " %{y:.1%}<extra></extra>")
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=-0.12, x=0))
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    return _layout(fig, 400)


def treffer_chart(jt: pd.DataFrame) -> go.Figure:
    """Treffsicherheit: erwarteter Vorsprung (x) gegen tatsächliche Überrendite zum ETF (y), Zeitbasis wie
    journal_titel (seit dem Lauf bzw. p. a.); gestrichelt: tatsächlich = erwartet.
    Punktgröße = Ziel-Gewicht (gehaltene/gewünschte Titel fallen auf), Farbe = Quadrant: blau Richtung getroffen
    (beide gleiches Vorzeichen), orange verfehlt."""
    d = jt.dropna(subset=["Erwartet", "Überrendite"])
    zeit = "p. a." if jt.attrs.get("pa") else "seit dem Lauf"
    treffer = np.sign(d["Erwartet"]) == np.sign(d["Überrendite"])
    groesse = 8 + 40 * np.sqrt(np.maximum(d["Ziel-Gewicht"].to_numpy(), d["Ist-Gewicht"].to_numpy()) / 0.35)
    fig = go.Figure()
    for mask, color, label in ((treffer, POS, "Richtung getroffen"), (~treffer, NEG, "Richtung verfehlt")):
        s = d[mask]
        fig.add_scatter(x=s["Erwartet"], y=s["Überrendite"], mode="markers", name=label,
                        marker=dict(color=hex_to_rgba(color, 0.75), size=groesse[mask.to_numpy()],
                                    line=dict(color="white", width=1)),
                        text=[_short(f) for f in s["Firma"]],
                        customdata=np.column_stack([s["Ist-Gewicht"], s["Ziel-Gewicht"]]),
                        hovertemplate="%{text}<br>erwartet %{x:+.1%} · tatsächlich %{y:+.1%} zum ETF (" + zeit + ")<br>"
                                      "Ist %{customdata[0]:.1%} · Ziel %{customdata[1]:.1%}<extra></extra>")
    fig.add_hline(y=0, line=dict(color=ZERO, width=1))
    fig.add_vline(x=0, line=dict(color=ZERO, width=1))
    if len(d):
        enden = [float(d["Erwartet"].min()), float(d["Erwartet"].max())]
        fig.add_scatter(x=enden, y=enden, mode="lines", name="wie erwartet", hoverinfo="skip",
                        line=dict(color=ZERO, width=1, dash="dash"))
    fig.update_layout(legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(tickformat="+.1%", title=f"Erwarteter Vorsprung {zeit} (Modell zum Lauf)")
    fig.update_yaxes(tickformat="+.0%", title=f"Tatsächlich gegen ETF {zeit}")
    return _layout(fig, 440)
