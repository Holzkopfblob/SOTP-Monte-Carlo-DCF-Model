// Theme-Wahl (hell/dunkel/System) und Plotly-Figures aus [data-fig]-Elementen.
(function () {
  const root = document.documentElement;
  try { const t = localStorage.getItem("pult-theme"); if (t) root.dataset.theme = t; } catch (e) {}

  const css = (name) => getComputedStyle(root).getPropertyValue(name).trim();
  const dunkel = () => css("color-scheme") === "dark";

  function plot(el) {
    let fig;
    try { fig = JSON.parse(el.dataset.fig); } catch (e) { return; }
    const lay = fig.layout || {};
    // Figures kommen mit weißem Plotly-Template; im Dunkelmodus Flächen durchsichtig, Schrift/Gitter aus den Tokens.
    if (dunkel()) {
      Object.assign(lay, { paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)" });
      lay.font = Object.assign({}, lay.font, { color: css("--ink") });
      for (const k of Object.keys(lay)) if (/^[xy]axis/.test(k)) Object.assign(lay[k], { gridcolor: css("--grid"), zerolinecolor: css("--line") });
      if (!lay.xaxis) lay.xaxis = { gridcolor: css("--grid") };
      if (!lay.yaxis) lay.yaxis = { gridcolor: css("--grid") };
      // Titel, Legende, Linien und Beschriftungen holen ihre Farbe aus dem Template, nicht aus layout.font.
      const t = (lay.template = lay.template || {}).layout = (lay.template.layout || {});
      const ink = css("--ink"), muted = css("--ink-muted");
      t.title = Object.assign({}, t.title, { font: Object.assign({}, (t.title || {}).font, { color: ink }) });
      t.legend = Object.assign({}, t.legend, { font: Object.assign({}, (t.legend || {}).font, { color: muted }) });
      t.shapedefaults = { line: { color: muted } };
      t.annotationdefaults = Object.assign({}, t.annotationdefaults, { arrowcolor: muted, font: { color: ink } });
      t.hoverlabel = { bgcolor: css("--surface-alt"), bordercolor: css("--line"), font: { color: ink } };
      for (const a of lay.annotations || []) if (!(a.font && a.font.color)) a.font = Object.assign({}, a.font, { color: ink });
    } else {
      Object.assign(lay, { paper_bgcolor: "rgba(0,0,0,0)" });
    }
    if (lay.title) lay.title = Object.assign(typeof lay.title === "string" ? { text: lay.title } : lay.title, { pad: { l: 16 } });   // Karte hat keinen Innenabstand
    el.style.height = (lay.height || 450) + "px";   // resize misst am Container: Höhe der Figure dort festhalten
    Plotly.react(el, fig.data, lay, { responsive: true, displayModeBar: false })
      .then(() => requestAnimationFrame(() => Plotly.Plots.resize(el)));   // Breite erst nach dem Raster-Layout
  }
  const alle = (root_ = document) => root_.querySelectorAll("[data-fig]").forEach(plot);

  // Alle Tabellen mit Kopfzeile sortieren: Klick auf die Spalte = auf, ab, ursprüngliche Reihenfolge. Delegiert,
  // damit auch per htmx nachgeladene Tabellen gehen. data-sort überschreibt den sichtbaren Text.
  const wert = (tr, i) => {
    const td = tr.cells[i];
    if (!td) return "";
    const feld = td.querySelector("input:not([type=hidden]),select");
    const roh = (td.dataset.sort ?? (feld ? feld.value : td.textContent)).trim();
    if (roh === "" || roh === "–") return "";
    if (td.dataset.sort !== undefined) return isNaN(Number(roh)) ? roh : Number(roh);
    const z = roh.replace(/[\s€%+]/g, "").replace("−", "-");            // deutsche Zahlen: 1.297,80 · +30,8 %
    return /^-?(\d{1,3}(\.\d{3})+|\d+)(,\d+)?$/.test(z) ? Number(z.replace(/\./g, "").replace(",", ".")) : roh;
  };
  document.addEventListener("click", (e) => {
    const th = e.target.closest("th");
    const kopf = th && th.parentElement, tabelle = th && th.closest("table");
    if (!tabelle || kopf !== tabelle.rows[0] || [...kopf.cells].some((c) => c.tagName !== "TH") || !th.textContent.trim()) return;
    const zeilen = [...tabelle.rows].slice(1).filter((tr) => tr.cells.length === kopf.cells.length);
    zeilen.forEach((tr, i) => { if (tr.dataset.nr === undefined) tr.dataset.nr = i; });
    const vorher = th.getAttribute("aria-sort");
    const neu = vorher === "ascending" ? "descending" : vorher === "descending" ? null : "ascending";
    [...kopf.cells].forEach((c) => c.removeAttribute("aria-sort"));
    if (neu) th.setAttribute("aria-sort", neu);
    const i = th.cellIndex, r = neu === "descending" ? -1 : 1;
    zeilen.sort((a, b) => {
      if (!neu) return a.dataset.nr - b.dataset.nr;
      const x = wert(a, i), y = wert(b, i);
      if (x === "" || y === "") return (x === "") - (y === "");              // Leeres immer unten
      return r * (typeof x === "number" && typeof y === "number" ? x - y
        : String(x).localeCompare(String(y), "de", { numeric: true }));
    });
    zeilen.forEach((tr) => tr.parentElement.appendChild(tr));
  });

  // Suchfeld: filtert die Zeilen im Ziel; eingeklappte Teile öffnen sich während der Suche.
  document.addEventListener("input", (e) => {
    const ziel = e.target.dataset.suche && document.querySelector(e.target.dataset.suche);
    if (!ziel) return;
    const q = e.target.value.trim().toLowerCase();
    ziel.querySelectorAll("tbody tr:has(td)").forEach((tr) => { tr.hidden = !(e.target.hasAttribute("data-ganz") ? tr : tr.cells[0]).textContent.toLowerCase().includes(q); });
    ziel.querySelectorAll("details").forEach((d) => { d.open = q !== ""; });
  });

  // Transaktionsformular: Stück × Kurs = Gesamt, in beide Richtungen.
  document.addEventListener("input", (e) => {
    const f = e.target.form;
    const g = f && f.querySelector("[data-gesamt]");
    if (!g || !["stueck", "kurs_eur"].includes(e.target.name) && e.target !== g) return;
    const n = (x) => {                                 // wie pflege._zahl: „2.000“ und „1.297,80“ gelten nicht als Zahl
      const s = x.value.trim().replace(",", ".");
      return !s || /^\d{1,3}(\.\d{3})+$/.test(s) ? NaN : Number(s);
    };
    const st = f.elements.stueck, ku = f.elements.kurs_eur;
    const z = (v) => String(+v.toFixed(6)).replace(/^\d{1,3}\.\d{3}$/, "$&0");   // 2.345 → 2.3450, sonst mehrdeutig
    if (e.target === g) { if (n(st) > 0) ku.value = n(g) >= 0 ? z(n(g) / n(st)) : ""; }   // sonst bliebe ein Kurs aus halber Eingabe stehen
    else g.value = n(st) >= 0 && n(ku) >= 0 ? z(n(st) * n(ku)) : "";
  });

  window.pultTheme = function () {
    const jetzt = root.dataset.theme || (dunkel() ? "dark" : "light");
    root.dataset.theme = jetzt === "dark" ? "light" : "dark";
    try { localStorage.setItem("pult-theme", root.dataset.theme); } catch (e) {}
    alle();
  };
  document.addEventListener("DOMContentLoaded", () => alle());
  document.addEventListener("htmx:afterSwap", (e) => alle(e.target));
})();
