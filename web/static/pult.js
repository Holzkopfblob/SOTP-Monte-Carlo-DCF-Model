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

  window.pultTheme = function () {
    const jetzt = root.dataset.theme || (dunkel() ? "dark" : "light");
    root.dataset.theme = jetzt === "dark" ? "light" : "dark";
    try { localStorage.setItem("pult-theme", root.dataset.theme); } catch (e) {}
    alle();
  };
  document.addEventListener("DOMContentLoaded", () => alle());
  document.addEventListener("htmx:afterSwap", (e) => alle(e.target));
})();
