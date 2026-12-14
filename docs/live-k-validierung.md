# Live-k: Validierung

Lauf 2026-12-14 · 104 Intervalle aus 104 Firmen · Prior k 0.143 (SE 0.072), τ 0.1 · Prognose-Kanal aus (H1, H2 nicht bestanden)

| Prüfung | Ergebnis | Kriterium |
|---|---|---|
| Simulation Rendite-Kanal, k = 0.00, Abdeckung | 89.3% | bestanden |
| … Verzerrung (nicht prüfbar bei dieser MC-Genauigkeit) | -0.186 (MC-SE 0.182) | – |
| Simulation Rendite-Kanal, k = 0.14, Abdeckung | 90.5% | bestanden |
| … Verzerrung (nicht prüfbar bei dieser MC-Genauigkeit) | +0.135 (MC-SE 0.177) | – |
| Simulation Rendite-Kanal, k = 0.30, Abdeckung | 90.1% | bestanden |
| … Verzerrung (nicht prüfbar bei dieser MC-Genauigkeit) | -0.117 (MC-SE 0.181) | – |
| Simulation Posterior, k aus dem Prior (heute ≈ Prior, daher wenig aussagekräftig) | Abdeckung 90-%-Intervall 89.5% | bestanden |
| Placebo (Vorsprünge permutiert) | Mittel δ̂ -0.0001, SE 0.123 | bestanden |
| Power: SE(k_post) nach weiteren 0 Monaten | SE Rendite-Kanal 5.747, SE Posterior 0.123 | – |
| Power: SE(k_post) nach weiteren 3 Monaten | SE Rendite-Kanal 1.805, SE Posterior 0.123 | – |
| Power: SE(k_post) nach weiteren 12 Monaten | SE Rendite-Kanal 0.938, SE Posterior 0.122 | – |
| Power: SE(k_post) nach weiteren 36 Monaten | SE Rendite-Kanal 0.546, SE Posterior 0.120 | – |

**Gesamt: bestanden**
