"""Research-Kit: gemeinsame Bausteine für SOTP-Analysen und Aktualisierungen.

Ersetzt die in jedem Analyse-Ordner kopierten Helfer (d, segment, _shift, state_of, to_cfg, ui_check …).
Vorlage war Documents/TELKO-SOTP-2026-11/telko_common.py. Firmenskripte enthalten nur noch Fakten und Urteil:

  Erstanalyse:      cfg = build_config(...);  cfg = evaluate(cfg, kurs);  save(cfg, ...)
  Quartals-Update:  steps = [...] + [roll_quarter(old, ...)];  cfg = update_config(old, steps, ...);  evaluate(...)

Muster „Quartal rollen“ (NVIDIA 18.11.2026): Rollt die LTM-Basis ein Quartal weiter, zählt ein unverändertes
Jahr-1-Wachstum das schon eingetretene Quartal doppelt. roll_quarter verschiebt deshalb den Fade-Pfad um ¼ Jahr
(g'(t) = g(t + ¼)); was das Quartal Neues gezeigt hat, steckt allein in der neuen Basis (plan_check zeigt es).
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from application.scenario_service import (
    apply_ops, named_steps_for, preset_patterns, reverse_dcf, run_scenarios, walk,
)
from domain.beta import MARKET_TICKER, blume, ols_2f, shrink_to_zero, term_factor
from domain.checks import INFO, OK, Check, branch_check, result_checks
from domain.models import DEFAULT_INTRA_PARAM_CORR
from infrastructure.config_io import apply_config, build_simulation_config, parse_config_text, summarize_results
from infrastructure import paths
from infrastructure.monte_carlo_engine import MonteCarloEngine

VAULT = paths.bewertungen()
FEST, PERT, NORM, TRI = ("Fest (Deterministisch)", "PERT-Verteilung", "Normalverteilung", "Dreiecksverteilung")
FADE = "Fade-Modell (g konvergiert zum Terminal-Wachstum)"
GORDON = "Gordon Growth Model (Ewige Rente)"
IC = [list(r) for r in DEFAULT_INTRA_PARAM_CORR]
def _erp_aktuell(rueckfall: float = 4.23) -> float:
    """Implizite ERP (Damodaran, monatlich) in %, wie die Messlatte: letzter Abruf in <SOTP_DATA>/erp.json (schreiben
    App und depot_run). Entscheid 23.11.2026: rf ist je Bewertung tagesaktuell, also auch die ERP; Stand steht im
    WACC-Text jeder Bewertung. Rückfall 4,23 % = Damodaran 05.01.2026."""
    try:
        f = paths.data()
        return round(json.loads((f / "erp.json").read_text(encoding="utf-8"))["erp"] * 100, 2)
    except (OSError, KeyError, ValueError):
        return rueckfall


ERP = _erp_aktuell()


# ── Bausteine der Konfiguration ──────────────────────────────────────────────────────────────────────────

def d(p: str, kind: str, *v) -> dict:
    """Verteilungsfelder eines Parameters, z. B. d("s0_rg", PERT, lo, mo, hi)."""
    keys = {FEST: ["fixed"], PERT: ["pert_lo", "pert_mo", "pert_hi"],
            NORM: ["n_mu", "n_sig"], TRI: ["tri_lo", "tri_mo", "tri_hi"]}[kind]
    return {f"{p}_dtype": kind, **{f"{p}_{k}": x for k, x in zip(keys, v)}}


def segment(i, name, rev, yrs, lam, rg, em, em_t, da, da_t, tx, tx_t, cx, cx_t, nwc, nwc_t, wacc_, tvg, *,
            cpr=None, ronic=None, dcx=None, dcx_t=None) -> dict:
    """Ein Segment im Fade-Modell mit Parameter-Fade und Gordon-Endwert; Parameter als (kind, *werte).
    Neue Reinvestition: cpr (c als Verhältnis), ronic (%), dcx (d, %; Standard fest 0) statt cx/nwc (dann None)."""
    if cpr is not None and any(v is not None for v in (cx, cx_t, nwc, nwc_t)):
        raise ValueError("segment: mit cpr müssen cx, cx_t, nwc, nwc_t None sein")
    s = {f"seg_{i}_name": name, f"seg_{i}_basrev": round(rev, 0), f"seg_{i}_fyrs": yrs,
         f"seg_{i}_growth_mode": FADE, f"seg_{i}_fade_speed": lam, f"seg_{i}_param_fade": True,
         f"seg_{i}_tv_method": GORDON, f"seg_{i}_intra_corr": True}
    reinv = ([("cpr", cpr), ("ronic", ronic), ("dcx", dcx or (FEST, 0.0))] if cpr is not None else
             [("cx", cx), ("cx_term", cx_t), ("nwc", nwc), ("nwc_term", nwc_t)])
    if dcx_t is not None:
        if cpr is None:
            raise ValueError("segment: dcx_t gilt nur mit cpr")
        reinv.append(("dcx_term", dcx_t))
    for p, v in [("rg", rg), ("em", em), ("em_term", em_t), ("da", da), ("da_term", da_t),
                 ("tx", tx), ("tx_term", tx_t), *reinv, ("wacc", wacc_), ("tvg", tvg)]:
        if v is not None:
            s.update(d(f"s{i}_{p}", *v))
    for r in range(7):
        for c in range(7):
            s[f"seg_{i}_ic_{r}_{c}"] = IC[r][c]
    return s


def fade_start(year1: float, term: float, lam: float) -> float:
    """Fade-Startwert, mit dem Jahr 1 (= term + (start − term)·e^−λ) den Zielwert trifft."""
    return term + (year1 - term) / math.exp(-lam)


def fade_pert(m1: float, mt: float, lam: float, half: float) -> tuple:
    """PERT für den Fade-STARTWERT: Jahr 1 hat Modus m1 und ein P5–P95-Band von ±half (Regel 14).
    Spannweite = 1,6 × gewünschte P5–P95-Breite des Starts (Faustregel 2.3)."""
    k = math.exp(-lam)
    mo = fade_start(m1, mt, lam)
    span = 1.6 * 2 * half / k
    return (PERT, round(mo - span / 2, 2), round(mo, 2), round(mo + span / 2, 2))


def wacc(rf: float, d_v: float, spread: float, tax: float, beta_u: float, beta_src: str,
         crp: float = 0.0, erp: float = ERP) -> tuple[float, str]:
    """WACC und Herleitungstext: β levered nach Hamada, dann Blume (⅔·β + ⅓), k_e = rf + β·ERP + CRP,
    k_d = (rf + Spread)·(1−t)."""
    d_e = d_v / (1 - d_v)
    beta_l = beta_u * (1 + (1 - tax / 100) * d_e)
    beta = blume(beta_l)
    ke, kd = rf + beta * erp + crp, (rf + spread) * (1 - tax / 100)
    w = (1 - d_v) * ke + d_v * kd
    txt = (f"rf {rf:.2f} % + β {beta:.2f} (Blume aus levered {beta_l:.2f}; unlevered {beta_u}, {beta_src}, "
           f"D/E {d_e:.2f}) × ERP {erp} %"
           + (f" + Länderzuschlag {crp:.1f} pp" if crp else "")
           + f" = k_e {ke:.2f} %; k_d ({rf:.2f} + {spread:.2f}) × {1 - tax / 100:.2f} = {kd:.2f} %; D/V {d_v:.0%} ⇒ {w:.2f} %")
    return round(w, 2), txt


def term_betas(tickers: dict[str, str], years: int = 3) -> dict[str, float]:
    """Zinsfaktor β_z je Ticker ({Ticker: Währung}): EUR-Wochenrenditen, Zwei-Faktor-OLS (Weltmarkt, TERM),
    Spike-and-Slab-Schrumpfung über den ganzen Querschnitt (Depot-Ticker mit übergeben). Für Stress-Szenarien."""
    from infrastructure.market_data import fetch_closes, to_eur
    closes = fetch_closes(list(tickers), years)
    eur = pd.DataFrame({t: to_eur(closes, t, c) for t, c in tickers.items()})
    rets = np.log(eur.resample("W-FRI").last()).diff()
    mkt = np.log(closes[MARKET_TICKER].resample("W-FRI").last()).diff().reindex(rets.index).to_numpy()
    term = term_factor(closes).reindex(rets.index).to_numpy()
    fits = [ols_2f(rets[t].to_numpy(), mkt, term) for t in tickers]
    post, _ = shrink_to_zero(np.array([f["beta_z"] for f in fits]), np.array([f["se_z"] for f in fits]))
    return dict(zip(tickers, np.round(post, 2)))


def shift(pats: list[str], dlt: float) -> list[dict]:
    """Ops: Muster (Glob) um *dlt* verschieben (alle Werte einer Verteilung)."""
    return [{"muster": p, "op": "+", "wert": dlt} for p in pats]


def set_(**kv) -> list[dict]:
    """Ops: Felder auf feste Werte setzen."""
    return [{"muster": k, "op": "=", "wert": v} for k, v in kv.items()]


def standard_szenarien(n_seg: int, cpr: bool = False) -> list[tuple[str, list]]:
    """cpr=True für Segmente mit neuen Kürzeln (s*_cpr): fügt „Kapitalbedarf +25 %“ an. Ohne cpr-Felder trifft das
    Muster nichts (apply_ops wirft), darum nur auf Anforderung."""
    tvg = [f"s{i}_tvg" for i in range(n_seg)]
    em = [f"s{i}_{p}" for i in range(n_seg) for p in ("em", "em_term")]
    return [
        ("WACC −1 pp (inkl. Holding)", shift(["s*_wacc", "bridge_cd"], -1.0)),
        ("WACC +1 pp (inkl. Holding)", shift(["s*_wacc", "bridge_cd"], 1.0)),
        ("TV-g −1 pp (RONIC gleich)", [{"muster": p, "op": "+ronic", "wert": -1.0} for p in tvg]),
        ("Margen −3 pp", shift(em, -3.0)),
        *([("Kapitalbedarf +25 %", [{"muster": "s*_cpr", "op": "*", "wert": 1.25}])] if cpr else []),
    ]


def build_config(*, company, ccy, kurs, stichtag, stand, basis, bilanz, segments, bridge, corr, quellen, qv,
                 szenarien, kd, sektor=None, n_sim=50_000, seed=42) -> dict:
    """Konfiguration (Schema v2) aus Segmenten, Bridge und Korrelationen {(i, j): ρ}; fehlende Paare 0,5.
    *kd*: (Spread %, Steuersatz auf Zinsen %) wie in wacc(), Pflicht; das Portfolio rechnet damit den Hebel der Firma.
    Nettoliquidität ⇒ Spread 0 (Kasse verzinst sich mit rf)."""
    k = len(segments)
    c = {f"corr_{i}_{j}": 1.0 if i == j else corr.get((min(i, j), max(i, j)), 0.5) for i in range(k) for j in range(k)}
    return {
        "schema_version": 2, "saved_at": f"{stichtag}T00:00:00",
        "metadata": {"company": company, "report_currency": ccy, "stichtag": stichtag, "kurs_bei_recherche": kurs,
                     "basis_periode": basis, "bilanzstichtag": bilanz, "stand": stand,
                     **({"sektor": sektor} if sektor else {}),
                     "kd": {"spread_pct": kd[0], "steuer_pct": kd[1]}},
        "ui_state": {
            "setup": {"setup_n_sim": n_sim, "setup_seed": seed, "setup_n_seg": k, "setup_mid_year": True,
                      "setup_ext_bridge": True, "setup_sampling": "Pseudo-Random (Standard)",
                      "setup_corr_enable": k > 1},
            "bridge": bridge, "segments": segments, "correlation": c},
        "quellen": quellen, "quellenverzeichnis": qv,
        "szenarien": [{"name": nm, "ops": o} for nm, o in szenarien],
    }


# ── Aktualisierung einer bestehenden Bewertung ──────────────────────────────────────────────────────────

def state_of(cfg: dict) -> dict:
    return {k: v for k, v in apply_config(cfg, {}).items() if k != "cfg_passthrough"}


def _write_back(old: dict, state: dict) -> dict:
    cfg = copy.deepcopy(old)
    ui = cfg["ui_state"]
    for block in [ui["setup"], ui["bridge"], ui.get("correlation", {}), *ui["segments"]]:
        for k in block:
            if k in state:
                block[k] = state[k]
    cfg.pop("ergebnis", None)
    return cfg


def update_config(old: dict, steps: list[tuple[str, list]], *, stichtag: str, kurs: float, stand: str,
                  metadata: dict | None = None, quellen: dict | None = None, qv: dict | None = None) -> dict:
    """Neue Version = alte + benannte Schritte (Ops). Die Schritte landen als ``ueberleitung`` (mit ``von``) im JSON."""
    falsch = {"bilanz", "basis"} & set(metadata or {})      # MRVL/CRM 12/2026: alter Bilanzstichtag galt still weiter
    if falsch:
        raise ValueError(f"metadata: {sorted(falsch)} unbekannt, gemeint sind bilanzstichtag und basis_periode")
    if stichtag < str(old["metadata"]["stichtag"])[:10]:   # sonst gilt die alte Version weiter als jüngste
        raise ValueError(f"Stichtag {stichtag} liegt vor dem der Ausgangsversion ({old['metadata']['stichtag']})")
    st = state_of(old)
    for _, ops in steps:
        st, _ = apply_ops(st, ops)
    cfg = _write_back(old, st)
    cfg["saved_at"] = f"{stichtag}T00:00:00"
    cfg["metadata"].update(stichtag=stichtag, kurs_bei_recherche=kurs, stand=stand, **(metadata or {}))
    cfg["quellen"].update(quellen or {})
    cfg["quellenverzeichnis"].update(qv or {})
    cfg["ueberleitung"] = [{"name": n, "von": old["metadata"]["stichtag"], "ops": o} for n, o in steps]
    return cfg


def _fade(sg: dict, i: int, p: str = "rg") -> tuple[float, float, float]:
    """(λ, Startwert-Modus, Endwert-Modus) des Wachstums-Fades eines Segments."""
    m = lambda q: sg.get(f"s{i}_{q}_pert_mo", sg.get(f"s{i}_{q}_fixed", sg.get(f"s{i}_{q}_tri_mo",  # noqa: E731
                                                                                 sg.get(f"s{i}_{q}_n_mu"))))
    return sg[f"seg_{i}_fade_speed"], m(p), m("tvg")


def roll_quarter(old: dict, quarters: float = 1.0) -> tuple[str, list]:
    """Überleitungsschritt: Wachstumspfad um *quarters* Quartale verschieben, g0' = g_T + (g0 − g_T)·e^(−λ·q/4).
    Verschiebt alle Werte der Startverteilung um dasselbe Δ (Form bleibt). Nur Wachstum; Margen bleiben Urteil."""
    ops, txt = [], []
    for i, sg in enumerate(old["ui_state"]["segments"]):
        lam, g0, gt = _fade(sg, i)
        dlt = round((g0 - gt) * (math.exp(-lam * quarters / 4) - 1), 1)
        k = math.exp(-lam)
        txt.append(f"{gt + (g0 - gt) * k:.0f}→{gt + (g0 + dlt - gt) * k:.0f} %")
        ops += shift([f"s{i}_rg"], dlt)
    return f"Wachstumspfad um {quarters:g} Quartal(e) verschoben, Jahr 1: " + ", ".join(txt), ops


def plan_check(old: dict, base_old: list[float], base_new: list[float], quarters: float = 1.0) -> list[tuple]:
    """Ist-Basis gegen die Basis, die der alte Modalpfad nach *quarters* Quartalen erwartet.
    *base_old*: alte LTM je Segment (ggf. mit korrigierter Aufteilung). Rückgabe: (Name, alt, erwartet, Ist, Abw.)."""
    rows = []
    for i, (bo, bn) in enumerate(zip(base_old, base_new)):
        sg = old["ui_state"]["segments"][i]
        lam, g0, gt = _fade(sg, i)
        exp_ = bo * (1 + (gt + (g0 - gt) * math.exp(-lam)) / 100) ** (quarters / 4)
        rows.append((sg[f"seg_{i}_name"], bo, exp_, bn, bn / exp_ - 1))
    return rows


# ── Rechnen, prüfen, speichern ──────────────────────────────────────────────────────────────────────────

def setze_basis_marge(cfg: dict, pct: float, quelle: str, quartale: int = 4, einmal: float = 0.0) -> None:
    """Gemessene Konzernmarge (EBITDA in % vom Umsatz, Definition der Analyse, KEINE Jahr-1-Annahme) über die letzten
    *quartale* bis zum Bilanzstichtag. *einmal*: darin herausgerechnete Einmalposten in Mio. (+ = Aufwand entfernt).
    ``scripts/realisierungen_sec.py`` leitet daraus den Definitionsabstand zur SEC-Marge ab."""
    if not quelle or quartale not in (1, 2, 3, 4):
        raise ValueError("basis_marge braucht eine Quelle und 1–4 Quartale")
    cfg["metadata"]["basis_marge"] = {"pct": round(float(pct), 2), "quartale": quartale, "einmal_mio": float(einmal),
                                      "ende": str(cfg["metadata"]["bilanzstichtag"])[:10], "quelle": quelle}


def basis_marge_von(cfg: dict) -> dict | None:
    """Feld nur, wenn es zum Bilanzstichtag gehört: update_config übernimmt die Metadaten der alten Version."""
    m = cfg.get("metadata") or {}
    b = m.get("basis_marge")
    return b if b and b["ende"] == str(m.get("bilanzstichtag"))[:10] else None


def evaluate(cfg: dict, kurs: float, *, old: dict | None = None, rdcf: list[tuple] | None = None,
             ist_fcff: float | None = None, basis_marge: dict | None = None, verbose: bool = True) -> dict:
    """Import-Check wie die App, Engine-Lauf, Checks, Szenarien, Reverse DCF und (mit *old*) Überleitung.
    *rdcf*: [(Name, Muster | None für alle WACC, lo, hi)]; Standard WACC −6…+20 pp. Schreibt ``ergebnis``.
    *ist_fcff*: Ist-FCFF Jahr 1 (Mio.) für C11, landet wie in der App in ``metadata.ist_fcff_jahr1``.
    *basis_marge*: gemessene EBITDA-Marge des Konzerns in der Definition der Analyse, siehe ``setze_basis_marge``."""
    out = print if verbose else (lambda *a, **k: None)
    if basis_marge:
        setze_basis_marge(cfg, **basis_marge)
    elif not basis_marge_von(cfg):
        out("  ⚠ basis_marge fehlt oder gehört zu einem anderen Bilanzstichtag: Ist-Margen später nicht automatisch vergleichbar")
    if ist_fcff:
        cfg["metadata"]["ist_fcff_jahr1"] = float(ist_fcff)
    parse_config_text(f"```json\n{json.dumps(cfg, ensure_ascii=False)}\n```")
    sc = build_simulation_config(cfg)
    r = MonteCarloEngine(sc).run()
    cfg["ergebnis"] = summarize_results(r, kurs=kurs)
    p, ccy = cfg["ergebnis"]["preis_je_aktie"], cfg["metadata"].get("report_currency", "")
    out(f"=== {cfg['metadata']['company']} · {cfg['metadata']['stand']} ===\n"
        f"P5/P50/P95 {p['p5']:.2f} / {p['p50']:.2f} / {p['p95']:.2f} {ccy} (Mittel {p['mean']:.2f}); Kurs {kurs}; "
        f"P(> Kurs) {np.mean(r.price_per_share > kurs):.1%}")
    for name, ev in r.segment_evs.items():
        out(f"  {name}: EV P50 {np.median(ev):,.0f}; TV/EV {np.median(r.segment_tv_ev_ratios[name]):.0%}")
    for ch in result_checks(sc, r, cfg["metadata"], ist_fcff=cfg["metadata"].get("ist_fcff_jahr1")):
        if ch.status != "ok" and "✅" not in str(ch.status):
            out(f"  {ch.status} C{ch.id} {ch.name}: {ch.detail}")
    from application.reinvest_benchmark import benchmark
    try:
        bench = benchmark()
    except (OSError, KeyError, ValueError) as e:  # Panel fehlt oder unlesbar: Check 13 entfällt, Bewertung läuft weiter
        c13 = [Check("13", "Kapitalbedarf vs. Branche", INFO, f"Panel nicht verfügbar ({type(e).__name__})")]
    else:
        c13 = branch_check(sc.segments, cfg["metadata"].get("sektor"), bench)
    for ch in c13:
        if ch.status != OK:
            out(f"  {ch.status} C{ch.id} {ch.name}: {ch.detail}")
    if "irr" in cfg["ergebnis"]:
        i = cfg["ergebnis"]["irr"]
        out(f"  IRR P5/P50/P95 {i['p5']:.1%} / {i['p50']:.1%} / {i['p95']:.1%}")
    if old is not None:
        w = walk(old, cfg, named_steps_for(old, cfg))
        out(f"\n=== Überleitung {old['metadata']['stichtag']} → {cfg['metadata']['stichtag']} ===")
        for z in w["zeilen"]:
            out(f"  {z['schritt']:85} P50 {z['p50']:8.2f}" + ("" if z["delta"] is None else f"  Δ {z['delta']:+.2f}"))
        out(f"  schließt auf {w['p50_b']:.2f}: {w['schliesst']}")
        cfg["ergebnis"]["ueberleitung"] = w
    state = state_of(cfg)
    res = run_scenarios(state, cfg.get("szenarien", []))
    out("\n=== Szenarien ===")
    for z in res["zeilen"]:
        note = "; ".join(filter(None, [z["fehler"], "Δ mit Rauschen" if z["rauschen"] else "", *z["warnungen"]]))
        out(f"  {z['name']:80} P50 {z['p50']:8.2f} (Δ {z['delta']:+7.2f})" + (f"  [{note}]" if note else ""))
    rd_all = {}
    for name, pats, lo, hi in rdcf or [("WACC alle Segmente + Holding", None, -6.0, 20.0)]:
        pats = pats or preset_patterns("WACC alle Segmente + Holding", state)
        rd = reverse_dcf(state, pats, kurs, lo, hi)
        rd_all[name] = rd
        out(f"\n=== Reverse DCF ({name}) ===\n{rd.get('status')}: Δ {rd.get('delta', float('nan')):+.2f} pp "
            + ", ".join(f"{k} {v:.2f}" for k, v in (rd.get("implizit") or {}).items()) + (rd.get("detail") or ""))
    first = next(iter(rd_all))
    cfg["ergebnis"].update(szenarien=res, reverse_dcf={**rd_all[first], "hebel": first})
    return cfg


def parallel(fn, items: list, workers: int | None = None):
    """Massenläufe (Neubewertungen) auf mehrere Kerne verteilen: liefert (item, Ergebnis | Exception) in
    Fertigstellungsreihenfolge. *fn* muss auf Modulebene stehen (Pickle), das aufrufende Skript braucht unter Windows
    ``if __name__ == "__main__":``. Standard: alle Kerne bis auf zwei (App und System bleiben bedienbar)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it): it for it in items}
        for fut in as_completed(futs):
            exc = fut.exception()
            yield futs[fut], exc if exc else fut.result()


def save(cfg: dict, out_path: Path, vault_name: str | None = None) -> None:
    """JSON in den Analyse-Ordner und (mit *vault_name*) ins Bewertungsarchiv; kanonisch ist das Archiv."""
    text = json.dumps(cfg, ensure_ascii=False, indent=2)
    Path(out_path).write_text(text, encoding="utf-8")
    if vault_name:
        (VAULT / vault_name).write_text(text, encoding="utf-8")


def ui_check(cfg_path: str | Path) -> float:
    """App-Abgleich: rechnet die Konfiguration über denselben Weg wie die Firmenseite des Pults
    (web.daten.simuliere: MonteCarloEngine(build_simulation_config(cfg))) und gibt den P50 zurück. Muss dem
    gespeicherten ``ergebnis`` auf den Cent entsprechen. Name aus der Zeit des Eingabe-Assistenten, externe Analyse-Skripte rufen ihn."""
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    return float(np.median(MonteCarloEngine(build_simulation_config(cfg)).run().price_per_share))


# ── Neue Firma: wiederkehrende Helfer (vorher je Analyse-Ordner kopiert, 20.11.2026) ─────────────────────────────
DATA = paths.data()
FIN = VAULT.parent


def ltm(fy: float, ytd_neu: float, ytd_alt: float) -> float:
    """LTM = Geschäftsjahr + laufendes Teiljahr − Vorjahres-Teiljahr."""
    return fy + ytd_neu - ytd_alt


def beta_u(branche: str, datei: str = "damodaran_beta_global_2026-01.csv") -> float:
    """Damodaran Global, unlevered, cash-korrigiert (aus betaGlobal.xls Jan. 2026, einmalig nach CSV)."""
    import csv
    with open(DATA / datei, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if r["branche"] == branche:
                return round(float(r["beta_u_cash"]), 2)
    raise KeyError(branche)


def aufnahme(ticker: str, firma: str, gruppe: str, *, isin: str, ir_url: str, ordner: str, quellen: dict,
             termine: list[tuple[str, str, str]], fakten: list[tuple], waehrung: str = "EUR", cik: str = "",
             sektor: str | None = None, stichtag: str, kaufsteuer_pct: float | None = None) -> None:
    """Abschluss einer Erstanalyse: Depot-Beobachtung (Backup daneben), firmen/termine/fakten.csv.
    termine: (datum, ereignis, aktion); fakten: (periode, periode_ende, segment|"" , feld, wert, quellen-key)."""
    import shutil

    from domain.base_rates import GRUPPEN, SEKTOREN
    if gruppe not in GRUPPEN:
        raise ValueError(f"Gruppe „{gruppe}“ steht nicht in GRUPPEN (domain/base_rates.py)")
    if (sektor or gruppe) not in {n for *_, n in SEKTOREN} | {"Sonstige"}:
        raise ValueError(f"„{sektor or gruppe}“ ist kein Sektor aus SEKTOREN: sektor= angeben")
    depot, r = paths.depot(), paths.research()
    shutil.copy(depot, FIN / f"depot_backup_{stichtag}_vor_{ticker.split('.')[0].lower()}.json")
    d = json.loads(depot.read_text(encoding="utf-8"))
    assert not any(p["ticker"] == ticker for p in d["positionen"]), ticker
    d["positionen"].append({"firma": firma, "ticker": ticker, "stueck": 0.0, "datei": "", "einstand_eur": None,
                            "kaufdatum": "", "gruppe": gruppe, "sektor": sektor or gruppe}
                           | ({"kaufsteuer_pct": kaufsteuer_pct} if kaufsteuer_pct else {}))
    depot.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(r / "firmen.csv", "a", encoding="utf-8") as f:
        f.write(f"{ticker};{firma};{sektor or gruppe};{gruppe};{waehrung};{cik};{isin};{ir_url};{ordner}\n")
    with open(r / "termine.csv", "a", encoding="utf-8") as f:
        for datum, ereignis, aktion in termine:
            f.write(f'{ticker};{datum};{ereignis};"{aktion}";geschätzt\n')
    with open(r / "fakten.csv", "a", encoding="utf-8") as f:
        for per, ende, seg, feld, wert, q in fakten:
            f.write(f"{ticker};{per};{ende};{'segment' if seg else 'konzern'};{seg};{feld};{wert};Mio. {waehrung};"
                    f"{quellen[q]};primär geprüft;{stichtag}\n")
