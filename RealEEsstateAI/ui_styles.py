"""Central AI Estate theme and shared control styles."""

import streamlit as st


AI_ESTATE_CSS = """
<style>
:root {
  --ae-bg: #F5F0E8;
  --ae-secondary: #E8DCC8;
  --ae-card: #FFFCF7;
  --ae-primary: #4B2E24;
  --ae-deep: #2D1B14;
  --ae-mocha: #795548;
  --ae-sand: #C5A880;
  --ae-gold: #B08D57;
  --ae-muted: #6B5548;
  --ae-border: #D9C9B4;
  --ae-success: #2F6B4F;
  --ae-error: #A52A2A;
  --ae-warning: #8A5A18;
}

html, body, [class*="css"] {
  font-family: Inter, "Segoe UI", Arial, sans-serif;
  color: var(--ae-deep);
  background: var(--ae-bg);
}

h1, h2, h3, h4 {
  font-family: "Playfair Display", Georgia, serif !important;
  color: var(--ae-deep) !important;
  font-weight: 700 !important;
  line-height: 1.25 !important;
  overflow-wrap: anywhere;
}

[data-testid="stAppViewContainer"] {
  background: linear-gradient(145deg, #F5F0E8 0%, #E8DCC8 100%);
}
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {
  background: transparent !important;
}
[data-testid="stMainBlockContainer"], .block-container {
  box-sizing: border-box;
  width: 100%;
  min-width: 0;
  max-width: 1180px;
  margin: 0 auto;
  padding-top: 1.25rem;
  padding-bottom: 3rem;
}
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
[data-testid="stHorizontalBlock"],
[data-testid="stColumn"] {
  box-sizing: border-box;
  min-width: 0;
  max-width: 100%;
}
[data-testid="stSidebar"] {
  background: var(--ae-card);
  border-right: 1px solid var(--ae-border);
}

p, label, span, small, li, td, th, caption {
  color: var(--ae-deep);
}
[data-testid="stMarkdownContainer"] p,
[data-testid="stCaptionContainer"] p {
  color: var(--ae-muted);
}
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
  color: var(--ae-deep) !important;
  -webkit-text-fill-color: var(--ae-deep) !important;
  opacity: 1 !important;
}

[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stContainer"],
div[data-testid="stExpander"] {
  background: var(--ae-card);
  border: 1px solid var(--ae-border) !important;
  border-radius: 14px !important;
  box-shadow: 0 8px 24px rgba(75, 46, 36, 0.07);
}
div[data-testid="stExpander"] summary {
  color: var(--ae-deep) !important;
  font-weight: 700;
}

.stButton button,
.stFormSubmitButton button,
[data-testid="stDownloadButton"] button,
[data-testid="stCameraInput"] button,
[data-testid="stFileUploader"] button,
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-tertiary"] {
  min-height: 44px;
  min-width: 44px;
  border-radius: 10px !important;
  border: 1px solid var(--ae-primary) !important;
  padding: 0.62rem 1rem !important;
  font-weight: 700 !important;
  line-height: 1.25 !important;
  white-space: normal !important;
  overflow-wrap: anywhere;
  transition: background 160ms ease, border-color 160ms ease,
              transform 160ms ease, box-shadow 160ms ease !important;
}
.stButton button,
.stFormSubmitButton button,
[data-testid="stBaseButton-primary"],
[data-testid="stDownloadButton"] button,
[data-testid="stCameraInput"] button,
[data-testid="stFileUploader"] button {
  background: var(--ae-primary) !important;
  color: #fff !important;
  -webkit-text-fill-color: #fff !important;
  box-shadow: 0 5px 14px rgba(75, 46, 36, 0.16) !important;
}
.stButton button,
.stButton button *,
.stButton button p,
.stButton button span,
.stFormSubmitButton button,
.stFormSubmitButton button *,
.stFormSubmitButton button p,
.stFormSubmitButton button span,
[data-testid="stDownloadButton"] button,
[data-testid="stDownloadButton"] button *,
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primary"] *,
[data-testid="stBaseButton-primary"] p,
[data-testid="stBaseButton-primary"] span {
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  opacity: 1 !important;
}
[data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-tertiary"] {
  background: var(--ae-secondary) !important;
  color: var(--ae-primary) !important;
  -webkit-text-fill-color: var(--ae-primary) !important;
  border-color: var(--ae-sand) !important;
}
[data-testid="stBaseButton-secondary"] *,
[data-testid="stBaseButton-secondary"] p,
[data-testid="stBaseButton-secondary"] span,
[data-testid="stBaseButton-tertiary"] *,
[data-testid="stBaseButton-tertiary"] p,
[data-testid="stBaseButton-tertiary"] span {
  color: var(--ae-primary) !important;
  -webkit-text-fill-color: var(--ae-primary) !important;
  opacity: 1 !important;
}
.stButton button:hover:not(:disabled),
.stFormSubmitButton button:hover:not(:disabled),
[data-testid="stDownloadButton"] button:hover:not(:disabled),
[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
  background: var(--ae-deep) !important;
  border-color: var(--ae-deep) !important;
  transform: translateY(-1px);
  box-shadow: 0 9px 20px rgba(75, 46, 36, 0.20) !important;
}
.stButton button:focus-visible,
[data-testid="stLinkButton"] a:focus-visible,
input:focus-visible,
textarea:focus-visible,
select:focus-visible,
[role="tab"]:focus-visible {
  outline: 3px solid var(--ae-gold) !important;
  outline-offset: 2px;
}
.stButton button:disabled,
[data-testid="stBaseButton-primary"]:disabled,
[data-testid="stBaseButton-secondary"]:disabled {
  background: #CFC3B2 !important;
  color: #6B6259 !important;
  -webkit-text-fill-color: #6B6259 !important;
  border-color: #BCAE9C !important;
  opacity: 0.78;
  cursor: not-allowed;
  box-shadow: none !important;
}

[data-testid="stLinkButton"] a {
  min-height: 44px;
  width: 100%;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  justify-content: center;
  border: 1px solid var(--ae-primary);
  border-radius: 10px;
  background: var(--ae-primary);
  color: #fff !important;
  padding: 0.62rem 1rem;
  font-weight: 700;
  line-height: 1.25;
  text-align: center;
  text-decoration: none;
  white-space: normal;
  overflow-wrap: anywhere;
}
[data-testid="stLinkButton"] a:hover {
  background: var(--ae-deep);
  color: #fff !important;
}
[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a,
[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a *,
[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a p,
[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a span,
[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a [data-testid="stMarkdownContainer"],
[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a [data-testid="stMarkdownContainer"] p {
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  opacity: 1 !important;
}

input, textarea, [data-baseweb="select"] > div,
[data-baseweb="input"] > div {
  background: var(--ae-card) !important;
  color: var(--ae-deep) !important;
  border-color: var(--ae-border) !important;
  border-radius: 10px !important;
}
input::placeholder, textarea::placeholder {
  color: #9A8778 !important;
  opacity: 1;
}
[data-baseweb="select"] span,
[data-baseweb="select"] div {
  color: var(--ae-deep) !important;
  -webkit-text-fill-color: var(--ae-deep) !important;
}
[role="listbox"] {
  background: var(--ae-card) !important;
  border: 1px solid var(--ae-border) !important;
}
[role="option"][aria-selected="true"] {
  background: var(--ae-secondary) !important;
  color: var(--ae-deep) !important;
}

[data-testid="stTabs"] [role="tab"] {
  color: var(--ae-muted) !important;
  border-radius: 8px 8px 0 0;
}
[data-testid="stTabs"] [aria-selected="true"] {
  color: var(--ae-primary) !important;
  border-bottom-color: var(--ae-primary) !important;
  font-weight: 700;
}
[data-testid="stAlert"] {
  box-sizing: border-box;
  display: flex;
  width: 100%;
  max-width: 100%;
  min-width: 0;
  border-radius: 10px;
  border: 1px solid var(--ae-border);
  white-space: normal !important;
  overflow-wrap: anywhere !important;
}
[data-testid="stAlert"] > div,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
  box-sizing: border-box;
  min-width: 0 !important;
  max-width: 100% !important;
  white-space: normal !important;
  overflow-wrap: anywhere !important;
  word-break: normal;
  line-height: 1.5;
}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
  margin: 0 !important;
}
[data-testid="stMetric"] {
  background: var(--ae-card);
  border: 1px solid var(--ae-border);
  border-radius: 14px;
  padding: 1rem;
  box-shadow: 0 6px 18px rgba(75, 46, 36, 0.06);
}
[data-testid="stText"],
[data-testid="stText"] * {
  color: var(--ae-deep) !important;
  -webkit-text-fill-color: var(--ae-deep) !important;
  opacity: 1 !important;
  white-space: normal !important;
  overflow-wrap: anywhere;
  line-height: 1.45;
}
div[data-testid="stMarkdownContainer"] {
  color: var(--ae-deep);
}
div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] li,
div[data-testid="stMarkdownContainer"] span {
  color: var(--ae-deep) !important;
  -webkit-text-fill-color: var(--ae-deep) !important;
}
.ae-property-title {
  color: var(--ae-deep) !important;
  font-family: Georgia, serif;
  font-size: 1.08rem;
  font-weight: 700;
  line-height: 1.35;
  margin-bottom: 0.35rem;
  overflow-wrap: anywhere;
}
.ae-property-meta {
  color: var(--ae-muted) !important;
  font-size: 0.92rem;
  line-height: 1.45;
  margin-bottom: 0.32rem;
  white-space: normal;
  overflow-wrap: anywhere;
}
.ae-property-meta strong {
  color: var(--ae-deep) !important;
}
[data-testid="stDataFrame"],
[data-testid="stDataEditor"] {
  border: 1px solid var(--ae-border);
  border-radius: 12px;
  overflow: hidden;
  background: var(--ae-card);
  color: var(--ae-deep);
}
[data-testid="stDataFrame"] * {
  color: var(--ae-deep) !important;
  background-color: transparent !important;
  -webkit-text-fill-color: var(--ae-deep) !important;
}
[data-testid="stDataFrame"] [role="columnheader"],
[data-testid="stDataFrame"] [role="rowheader"] {
  background: var(--ae-secondary) !important;
  color: var(--ae-deep) !important;
  font-weight: 700;
}
[data-testid="stDataFrame"] [role="gridcell"] {
  background: var(--ae-card) !important;
  color: var(--ae-deep) !important;
  white-space: normal !important;
  overflow-wrap: anywhere;
  border-color: var(--ae-border) !important;
}
[data-testid="stTable"] *,
[data-testid="stTable"] {
  background: var(--ae-card) !important;
  color: var(--ae-deep) !important;
  -webkit-text-fill-color: var(--ae-deep) !important;
}

[role="progressbar"] > div > div {
  background: var(--ae-sand) !important;
}

.topbar,
.hero-shell,
.hero-copy,
.metric-card,
.user-nav-box,
.summary-card {
  background: var(--ae-card) !important;
  border: 1px solid var(--ae-border) !important;
  color: var(--ae-deep) !important;
  box-shadow: 0 8px 24px rgba(75, 46, 36, 0.07) !important;
}
[data-testid="stSidebar"] .stButton button,
[data-testid="stSidebar"] .stButton button *,
[data-testid="stSidebar"] .stButton button p,
[data-testid="stSidebar"] .stButton button span {
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
}
.hero-shell {
  background: linear-gradient(135deg, #FFFCF7 0%, #E8DCC8 100%) !important;
}
.main-title {
  background: none !important;
  -webkit-background-clip: initial !important;
  background-clip: initial !important;
  color: var(--ae-deep) !important;
  -webkit-text-fill-color: var(--ae-deep) !important;
}
.subtitle,
.metric-value,
.metric-label,
.summary-value,
.summary-label,
.top-context,
.top-context-kicker {
  color: var(--ae-deep) !important;
  -webkit-text-fill-color: var(--ae-deep) !important;
}
.stSlider [data-baseweb="slider"] [role="slider"] {
  background: var(--ae-primary) !important;
  border-color: var(--ae-primary) !important;
}
.stSlider [data-baseweb="slider"] [data-testid="stTickBar"] {
  background: var(--ae-border) !important;
}

/* Dedicated destructive action styling */
[class*="st-key-del_btn"] button,
[class*="st-key-admin_listing_reject"] button {
  background: var(--ae-error) !important;
  border-color: var(--ae-error) !important;
  color: #fff !important;
  -webkit-text-fill-color: #fff !important;
}
[class*="st-key-admin_listing_approve"] button,
.st-key-save_valuation button {
  background: var(--ae-success) !important;
  border-color: var(--ae-success) !important;
  color: #fff !important;
  -webkit-text-fill-color: #fff !important;
}

iframe[title*="folium"] {
  border: 1px solid var(--ae-border);
  border-radius: 14px;
  min-height: 380px;
}

.ae-brand {
  display: inline-flex;
  align-items: center;
  gap: 0.55rem;
  font-family: Georgia, serif;
  font-weight: 700;
  color: var(--ae-primary);
  letter-spacing: 0.04em;
}
.ae-brand-mark {
  width: 34px;
  height: 34px;
  border: 1.5px solid var(--ae-gold);
  border-radius: 8px;
  background: var(--ae-card);
  display: inline-grid;
  place-items: center;
}

@media (max-width: 768px) {
  .block-container {
    padding: 0.75rem 0.65rem 2rem !important;
  }
  [data-testid="stHorizontalBlock"] {
    flex-wrap: wrap;
  }
  [data-testid="stHorizontalBlock"] [data-testid="column"] {
    width: 100% !important;
    flex: 1 1 100% !important;
  }
  [data-testid="stTabs"] [data-baseweb="tab-list"] {
    overflow-x: auto;
    flex-wrap: nowrap;
  }
  [data-testid="stTabs"] [data-baseweb="tab"] {
    white-space: nowrap;
  }
  .stButton button,
  [data-testid="stLinkButton"] a {
    width: 100%;
  }
  iframe[title*="folium"] {
    min-height: 320px;
  }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
  }
}

/* Keep Streamlit's markdown-based button labels from inheriting body text color. */
[data-testid="stAppViewContainer"] [data-testid="stButton"] > button,
[data-testid="stAppViewContainer"] [data-testid="stButton"] > button *,
[data-testid="stAppViewContainer"] [data-testid="stButton"] > button [data-testid="stMarkdownContainer"],
[data-testid="stAppViewContainer"] [data-testid="stButton"] > button [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] [data-testid="stFormSubmitButton"] > button,
[data-testid="stAppViewContainer"] [data-testid="stFormSubmitButton"] > button *,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"],
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"] *,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] p {
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  opacity: 1 !important;
}
[data-testid="stAppViewContainer"] [data-testid="stSidebar"] [data-testid="stButton"] > button,
[data-testid="stAppViewContainer"] [data-testid="stSidebar"] [data-testid="stButton"] > button *,
[data-testid="stAppViewContainer"] [data-testid="stSidebar"] [data-testid="stButton"] > button [data-testid="stMarkdownContainer"] p {
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
}
[data-testid="stAppViewContainer"] [data-testid="stButton"] > button:disabled,
[data-testid="stAppViewContainer"] [data-testid="stButton"] > button:disabled *,
[data-testid="stAppViewContainer"] [data-testid="stButton"] > button:disabled [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] [data-testid="stFormSubmitButton"] > button:disabled,
[data-testid="stAppViewContainer"] [data-testid="stFormSubmitButton"] > button:disabled *,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"]:disabled,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"]:disabled * {
  color: #5B524A !important;
  -webkit-text-fill-color: #5B524A !important;
  opacity: 1 !important;
}
</style>
"""


def inject_button_visibility_css() -> None:
    """Inject the central AI Estate design system across all pages."""
    st.markdown(AI_ESTATE_CSS, unsafe_allow_html=True)
