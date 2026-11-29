"""Base layout helpers shared by Streamlit entry points.

Look "Research-Pult": colours and fonts come from .streamlit/config.toml (native theming); the CSS here only
shapes what the theme cannot: metric cards, tabs, the sidebar navigation, page header and wizard stepper.
Selectors use Streamlit's data-testid hooks (stable across releases) – no generated class names.
"""

from __future__ import annotations

from html import escape

import streamlit as st

from presentation.theme.tokens import (
    ACCENT, APP_LAYOUT, APP_SIDEBAR_STATE, INK, INK_FAINT, INK_MUTED, LINE, SURFACE_ALT,
)

_HEAD = "'IBM Plex Sans Condensed', 'IBM Plex Sans', sans-serif"
_MONO = "'IBM Plex Mono', Consolas, monospace"


def configure_page(
    *,
    page_title: str,
    page_icon: str,
    layout: str = APP_LAYOUT,
    initial_sidebar_state: str = APP_SIDEBAR_STATE,
) -> None:
    """Configure Streamlit page settings for an app entry point."""
    st.set_page_config(
        page_title=page_title,
        page_icon=page_icon,
        layout=layout,
        initial_sidebar_state=initial_sidebar_state,
    )


def inject_global_styles(*, metric_border_color: str = ACCENT) -> None:  # noqa: ARG001 – kept for callers
    """Inject shared global CSS."""
    st.markdown(
        f"""
<style>
    .block-container {{ padding-top: 2rem; padding-bottom: 4rem; max-width: 1480px; }}
    h1, h2, h3, h4, h5 {{ letter-spacing: -0.01em; text-wrap: balance; }}
    h2 {{ font-size: 1.55rem !important; }}
    h3 {{ font-size: 1.2rem !important; padding-top: 1.25rem !important; }}
    h5 {{ font-size: 0.78rem !important; text-transform: uppercase; letter-spacing: 0.09em !important;
          color: {INK_MUTED}; font-family: {_MONO} !important; font-weight: 500 !important;
          padding-top: 1rem !important; }}
    [data-testid="stCaptionContainer"] {{ color: {INK_FAINT}; }}

    /* Metric cards: hairline card, eyebrow label, large tabular figure. */
    div[data-testid="stMetric"] {{
        background: #fff; border: 1px solid {LINE} !important; border-radius: 10px;
        padding: 14px 18px 12px; box-shadow: 0 1px 2px rgba(20, 28, 43, .04);
    }}
    [data-testid="stMetricLabel"] p {{
        font-family: {_MONO}; font-size: 0.7rem !important; text-transform: uppercase;
        letter-spacing: 0.08em; color: {INK_MUTED};
    }}
    [data-testid="stMetricValue"] {{
        font-family: {_HEAD}; font-weight: 600; font-size: 1.85rem; letter-spacing: -0.015em;
        font-variant-numeric: tabular-nums; color: {INK};
    }}
    [data-testid="stMetricDelta"] {{ font-size: 0.82rem; font-variant-numeric: tabular-nums; }}
    [data-testid="stTable"], [data-testid="stDataFrame"] {{ font-variant-numeric: tabular-nums; }}

    /* Tabs: quiet underline bar, active tab in ink with a cobalt rule. */
    .stTabs [data-baseweb="tab-list"] {{ gap: 2px; border-bottom: 1px solid {LINE}; }}
    .stTabs [data-baseweb="tab"] {{ padding: 10px 16px; font-weight: 500; color: {INK_MUTED}; }}
    .stTabs [data-baseweb="tab"][aria-selected="true"] {{ color: {INK}; }}
    .stTabs [data-baseweb="tab-highlight"] {{ background: {ACCENT}; height: 2px; }}
    .stTabs [data-baseweb="tab-border"] {{ display: none; }}

    div[data-testid="stExpander"] details {{ border-radius: 10px; }}
    div[data-testid="stExpander"] summary p {{ font-weight: 600; }}
    button[kind="primary"] {{ font-weight: 600; letter-spacing: .01em; }}

    /* Sidebar navigation: radio rendered as a list of rail items. */
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
    [data-testid="stSidebar"] [data-testid="stRadio"],
    [data-testid="stSidebar"] [data-testid="stRadio"] > div {{ width: 100% !important; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {{ box-sizing: border-box; width: 100% !important; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {{ gap: 2px; align-items: stretch; width: 100%; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {{
        margin: 0; padding: 9px 12px; border-radius: 8px; width: 100%; cursor: pointer;
        transition: background .15s ease;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {{ display: none; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {{ background: rgba(255,255,255,.05); }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {{
        background: rgba(143, 176, 255, .14); box-shadow: inset 2px 0 0 #8fb0ff;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {{
        color: #fff; font-weight: 600;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:focus-visible) {{ outline: 2px solid #8fb0ff; }}
    [data-testid="stSidebar"] [data-testid="stMetric"] {{ background: #172235; border-color: #26344d !important; box-shadow: none; }}
    [data-testid="stSidebar"] [data-testid="stMetricValue"] {{ color: #fff; }}
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] p {{ color: #8f9bb3; }}
    [data-testid="stSidebar"] hr {{ border-color: #26344d; }}

    /* Brand, page header, stepper, order tickets (own markup below). */
    .sotp-brand {{ display: flex; align-items: center; gap: 10px; padding: 4px 4px 18px; }}
    .sotp-brand b {{ font-family: {_HEAD}; font-size: 1.12rem; color: #fff; letter-spacing: -0.01em; display: block; }}
    .sotp-brand span {{ font-family: {_MONO}; font-size: .66rem; color: #8f9bb3; letter-spacing: .08em; text-transform: uppercase; }}
    .sotp-eyebrow {{ font-family: {_MONO}; font-size: .78rem; letter-spacing: .04em; color: {ACCENT};
                    margin: 0 0 6px; line-height: 1.4; }}
    .sotp-title {{ font-family: {_HEAD}; font-weight: 700; font-size: 2.1rem; line-height: 1.1; color: {INK};
                  letter-spacing: -0.02em; margin: 0; text-wrap: balance; }}
    .sotp-lede {{ color: {INK_MUTED}; margin: 6px 0 0; max-width: 72ch; }}
    [data-testid="stMarkdownContainer"] ol.sotp-steps {{ display: flex; flex-wrap: wrap; row-gap: 8px; list-style: none;
        padding: 0 !important; margin: 14px 0 22px !important; }}
    [data-testid="stMarkdownContainer"] ol.sotp-steps li {{ display: flex; align-items: center; gap: 8px;
        margin: 0 !important; padding: 0 !important; color: {INK_FAINT}; font-weight: 500; font-size: .9rem; }}
    .sotp-steps li + li::before {{ content: ""; width: 36px; height: 1px; background: {LINE}; margin: 0 12px; }}
    .sotp-steps i {{ font-style: normal; font-family: {_MONO}; font-size: .75rem; width: 24px; height: 24px;
                    border-radius: 50%; display: grid; place-items: center; border: 1px solid {LINE}; }}
    .sotp-steps .done {{ color: {INK_MUTED}; }}
    .sotp-steps .done i {{ background: {SURFACE_ALT}; color: {ACCENT}; border-color: {SURFACE_ALT}; }}
    .sotp-steps .now {{ color: {INK}; font-weight: 600; }}
    .sotp-steps .now i {{ background: {ACCENT}; color: #fff; border-color: {ACCENT}; }}
    .sotp-ticket {{ display: grid; grid-template-columns: auto 1fr auto; gap: 4px 12px; align-items: baseline;
                   padding: 12px 14px; border: 1px solid {LINE}; border-radius: 10px; margin-bottom: 8px; background: #fff; }}
    .sotp-ticket .side {{ font-family: {_MONO}; font-size: .68rem; font-weight: 600; letter-spacing: .08em;
                         padding: 2px 7px; border-radius: 4px; }}
    .sotp-ticket .buy {{ background: #e6edfb; color: #1b4399; }}
    .sotp-ticket .sell {{ background: #fdeee3; color: #9a4a12; }}
    .sotp-ticket .name {{ font-weight: 600; color: {INK}; min-width: 0; }}
    .sotp-ticket .amt {{ font-family: {_HEAD}; font-weight: 600; font-size: 1.15rem; font-variant-numeric: tabular-nums; }}
    .sotp-ticket .meta {{ grid-column: 1 / -1; font-size: .82rem; color: {INK_MUTED}; font-variant-numeric: tabular-nums; }}
    .sotp-ticket .meta b {{ color: {INK}; font-weight: 600; }}
    @media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; }} }}
</style>
""",
        unsafe_allow_html=True,
    )


# Monte-Carlo glyph: a simulated value distribution with the median marked – the app's one idea in 26 px.
_GLYPH = (
    '<svg width="30" height="30" viewBox="0 0 30 30" aria-hidden="true">'
    '<rect width="30" height="30" rx="7" fill="#2457c5"/>'
    '<path d="M4 23 C9 23 10 8 15 8 S21 23 26 23 Z" fill="#8fb0ff" fill-opacity=".35"/>'
    '<path d="M4 23 C9 23 10 8 15 8 S21 23 26 23" fill="none" stroke="#fff" stroke-width="1.6"/>'
    '<line x1="15" y1="8" x2="15" y2="23" stroke="#fff" stroke-width="1.2" stroke-dasharray="1.5 1.5"/>'
    '</svg>'
)


def render_app_header(*, title: str, caption: str) -> None:
    """Brand block at the top of the sidebar rail (call inside ``with st.sidebar``)."""
    st.markdown(
        f'<div class="sotp-brand">{_GLYPH}<div><b>{escape(title)}</b><span>{escape(caption)}</span></div></div>',
        unsafe_allow_html=True,
    )


def page_header(title: str, *, eyebrow: str = "", lede: str = "", target=None) -> None:
    """Page title block: mono eyebrow, condensed headline, optional one-line lede."""
    # <div>, not <p>: Streamlit styles every markdown <p> and would override the sizes.
    html = (f'<div class="sotp-eyebrow">{escape(eyebrow)}</div>' if eyebrow else "") + f'<div class="sotp-title">{escape(title)}</div>'
    if lede:
        html += f'<div class="sotp-lede">{escape(lede)}</div>'
    (target or st).markdown(f"<div>{html}</div>", unsafe_allow_html=True)


def render_stepper(labels: list[str], current: int) -> None:
    """Wizard progress as a numbered sequence (the order is the information here)."""
    items = []
    for i, label in enumerate(labels):
        cls, mark = ("done", "✓") if i < current else ("now", str(i + 1)) if i == current else ("", str(i + 1))
        items.append(f'<li class="{cls}"{" aria-current=step" if i == current else ""}><i>{mark}</i>{escape(label)}</li>')
    st.markdown(f'<ol class="sotp-steps">{"".join(items)}</ol>', unsafe_allow_html=True)
