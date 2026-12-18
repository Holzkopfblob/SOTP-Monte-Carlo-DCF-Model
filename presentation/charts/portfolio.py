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

from presentation.charts.common import COLORS, TEMPLATE, hex_to_rgba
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


def _group_color(name: str, others: list[str]) -> str:
    if name == CASH:
        return CASH_COLOR
    if name in GROUP_COLORS:
        return GROUP_COLORS[name]
    return EXTRA_COLORS[others.index(name) % len(EXTRA_COLORS)]



def group_treemaps(t: pd.DataFrame) -> go.Figure:
    """Zwei Rechtecke (Ist | Ziel), Fläche = Gewicht: Gruppen, darin die Titel. Farbe folgt der Gruppe, Cash grau.
    *t*: Firma, Gruppe, Ist-Gewicht, Ziel-Gewicht; Cash als Zeile mit Firma = CASH."""
    d = t.copy()
    d["Gruppe"] = np.where(d["Firma"] == CASH, CASH, d["Gruppe"].replace("", np.nan).fillna("Ohne Gruppe"))
    others = sorted(x for x in d["Gruppe"].unique() if x not in GROUP_COLORS and x != CASH)
    fig = go.Figure()
    for i, (col, label) in enumerate((("Ist-Gewicht", "Ist"), ("Ziel-Gewicht", "Ziel"))):
        s = d[d[col] > 1e-4]
        g = s.groupby("Gruppe")[col].sum()
        blatt = s[s["Gruppe"] != CASH]          # Cash ist ein einzelnes Rechteck ohne Untertitel
        ids = [*g.index, *(f"{x}/{f}" for x, f in zip(blatt["Gruppe"], blatt["Firma"]))]
        namen = [*("Cash" if x == CASH else x for x in g.index), *(short_name(f) for f in blatt["Firma"])]
        eltern = [""] * len(g) + list(blatt["Gruppe"])
        werte = [*g.astype(float), *blatt[col].astype(float)]
        farben = [_group_color(x, others) for x in [*g.index, *blatt["Gruppe"]]]
        x0 = 0.0 if i == 0 else 0.51
        fig.add_treemap(ids=ids, labels=namen, parents=eltern, values=werte, branchvalues="total", name=label,
                        marker=dict(colors=farben, line=dict(color="white", width=1)),
                        text=[pct(v, 1) for v in werte], textinfo="label+text", tiling=dict(pad=1),
                        hovertemplate=label + " · %{label}<br>%{text} vom Depot<extra></extra>",
                        pathbar=dict(visible=False), domain=dict(x=[x0, x0 + 0.49], y=[0, 1]))
        fig.add_annotation(text=f"<b>{label}</b> · {len(blatt)} Titel", x=x0, y=1.0, xref="paper", yref="paper",
                           showarrow=False, xanchor="left", yanchor="bottom")
    _layout(fig, 520)
    return fig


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
