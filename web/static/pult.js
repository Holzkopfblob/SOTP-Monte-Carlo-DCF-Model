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
    } else {
      Object.assign(lay, { paper_bgcolor: "rgba(0,0,0,0)" });
    }
    Plotly.react(el, fig.data, lay, { responsive: true, displayModeBar: false });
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
