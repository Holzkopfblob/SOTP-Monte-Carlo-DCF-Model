# Beta-/WACC-Regel: Umsetzungsplan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (Native, kein Subagent: Nutzerregel). Steps mit `- [ ]`.

**Goal:** Vier vorab festgelegte Beta-/WACC-Varianten dokumentieren (C), an den 16 Februar-Bewertungen erproben (A) und eine eingefrorene Regel samt Quartals-Auswertung vorbereiten (B).

**Architecture:** Neuer Ordner `C:\Users\westphal\Documents\KALIBRIERUNG-2026-12\beta_wacc\` neben `markt_wacc.py`. Reine Funktionen in `varianten.py` (WACC je Variante, Interpolation von P50 aus `ergebnis.szenarien`), Auswertung in `rueckwaerts_test.py`, Einfrieren und Quartalsauswertung in `vorwaerts_test.py`. Modellcode (`domain/beta.py`, `application/research_kit.py`) bleibt unverändert.

**Tech Stack:** Python (Repo-venv, `-X utf8`), numpy/pandas/scipy, Yahoo-Kurse über `infrastructure.market_data.fetch_closes`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-11-beta-wacc-regel-design.md`

## Global Constraints
- Höchstens 4 Varianten: V0 Blume ⅔/⅓, V1 rohes β, V2 stärkere Schrumpfung (Gewicht aus Literatur gesetzt), V3 = V0 mit β_u ≥ 0,5. Festlegung in Task 1, vor jedem Test.
- Zielgröße: Überrendite gegen EUNL.DE in EUR über 3 und 6 Monate, angepasste Kurse. Statistik: Spearman, Bootstrap über Firmen.
- Kein Bewertungs-JSON, kein Modellcode wird verändert. Nichts pushen. Commits nur im Documents-Repo.
- Ergebnisse als Vault-Notiz unter `06_INVEST/SOTP-Modell/`; `05_PRIVAT` bleibt unberührt.

## Review Focus
- Firma ohne Kurs oder zu kurzer Kursverlauf: wird mit Grund ausgelassen, nicht als 0 gezählt.
- P50-Interpolation außerhalb ±1 pp: Warnung und Anteil der Fälle im Bericht, keine stille Extrapolation.
- Mehrere Bewertungen derselben Firma: je Firma und Horizont nur die erste (keine überlappenden „unabhängigen“ Beobachtungen).
- Währung: Überrendite in EUR (USD-Titel mit Wechselkurs).
- Tests mit n < 10: Bericht nennt „nicht aussagekräftig“ statt eines p-Werts.

### Task 1: C Literatur-Prior und Variantenliste
**Files:** Create `06_INVEST/SOTP-Modell/Beta-WACC-Regel Literatur 2026-12-11.md` (Vault, Holzkopf).
**Produces:** feste Liste V0–V3 mit Parametern, die Tasks 2–4 importieren.
- [ ] Belege prüfen und notieren: Blume 1971, Vasicek 1973, Black/Jensen/Scholes 1972, Frazzini/Pedersen 2014, Berk/DeMarzo (Schuldenbeta), Damodaran. Je Variante Quelle, Begründung, Parameter (V2-Gewicht und V3-Grenze aus Literatur, nicht aus unseren Kursen).
- [ ] Prüfen: Quellenangaben am Original, nichts aus dem Gedächtnis (Vault-Regel „Quellen geprüft“). Offene Belege markieren.
- [ ] Commit des Vault-Teils nur nach den Vault-Routinen (`vault-check.py`), nicht pushen.

### Task 2: `varianten.py`
**Files:** Create `beta_wacc/varianten.py`, Test `beta_wacc/test_varianten.py`.
**Interfaces — Produces:**
`wacc_variante(variante: str, beta_u: float, d_v: float, spread: float, tax: float, rf: float, erp: float, crp: float = 0.0) -> float` (WACC in %);
`p50_bei_wacc(zeilen: list[dict], basis_p50: float, delta_pp: float) -> tuple[float, bool]` (zweiter Wert True, wenn außerhalb ±1 pp extrapoliert).
- [ ] Test: V0 für β_u 1,0, D/V 0,2, tax 25, rf 4,87, erp 4,23 ergibt denselben Wert wie `application.research_kit.wacc` (Ist-Funktion als Referenz).
- [ ] Test: `p50_bei_wacc` mit Zeilen „WACC −1 pp“ / „WACC +1 pp“ liefert bei delta 0 das Basis-P50, bei ±1 den Zeilenwert, bei 2 pp `True`.
- [ ] Test: V3 hebt β_u 0,33 auf 0,5; V1 lässt β unverändert.
- [ ] Implementieren (nutzt `domain.beta.blume`, `relever`-Logik wie `wacc`).

### Task 3: `rueckwaerts_test.py` (A): ENTFÄLLT
Grund: Februar-JSONs ohne Ergebnisse (siehe Spec). Die Auswertungsfunktionen (Spearman, Bootstrap, Überrendite) werden stattdessen in Task 4 gebaut. Unten stehende Schritte bleiben nur als Vorlage für Task 4.

**Files:** Create `beta_wacc/rueckwaerts_test.py`, Test `beta_wacc/test_rueckwaerts.py`.
**Interfaces — Consumes:** Task 2. **Produces:** Funktion `lauf(horizonte=(3, 6)) -> pd.DataFrame` und Bericht `beta_wacc/ergebnis_A.md`.
- [ ] Erst erkunden: In den 16 Februar-JSONs `quellen.s0_wacc` und `szenarien.zeilen` lesen; klären, ob β_u, D/E, Spread und Steuer je Segment sauber auslesbar sind. Wenn nein, Lücke dokumentieren und nur auswertbare Firmen nehmen.
- [ ] Test: Spearman und Bootstrap-Funktion auf bekannten Daten (perfekte Rangordnung ergibt 1, Zufall ergibt etwa 0).
- [ ] Je Firma: Lücke log(P50_Variante / Kurs_Bewertungsdatum), Überrendite 3 und 6 Monate, Spearman gesamt und je Beta-Tercil, Bootstrap-Intervall.
- [ ] Bericht mit n je Variante, Ausschlussgründen, Extrapolationsanteil und dem Satz „nicht aussagekräftig“ bei n < 10.
- [ ] Commit im Documents-Repo.

### Task 4: `vorwaerts_test.py` (B, Grundgerüst)
**Files:** Create `beta_wacc/regel_eingefroren.json`, `beta_wacc/vorwaerts_test.py`, `beta_wacc/protokoll.csv`.
**Interfaces — Consumes:** Tasks 2–3.
- [ ] `regel_eingefroren.json`: Variante V0 (Status quo), Datum 11.12.2026, Prüfregel (zwei Quartale in Folge besser, Bootstrap-Intervall schließt V0 nicht mehr ein), Hash der Datei im Vault-Protokoll.
- [ ] Skript: liest alle Bewertungen ab Einfrierdatum, rechnet dieselben Kennzahlen wie A und hängt je Lauf eine Zeile (Datum, Variante, n, Spearman, Spread, Intervall) an `protokoll.csv`.
- [ ] Test: zweiter Lauf am selben Tag überschreibt nicht, sondern wird verworfen (Protokoll bleibt eindeutig je Datum und Variante).
- [ ] Erinnerung: Eintrag in `sotp-modell`-Memory „Quartalsauswertung Beta-Regel, erste ab März 2027“.
- [ ] Commit im Documents-Repo.

## Selbstprüfung
Spec-Abdeckung: C = Task 1, A = Task 3, B = Task 4, Variantenfunktionen = Task 2, Datenlücken im Rahmen = Review Focus. Namen (`wacc_variante`, `p50_bei_wacc`, `lauf`) sind in Tasks 2–4 gleich.
