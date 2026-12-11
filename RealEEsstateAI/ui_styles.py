"""Shared high-contrast button and interactive control styles for AI Estate."""

import streamlit as st

BUTTON_VISIBILITY_CSS = """
<style>
/* ==========================================================================
   UNIVERSAL HIGH-CONTRAST BUTTON VISIBILITY SYSTEM (Streamlit 1.51+)
   Ensures all action, download, form, camera, and upload buttons remain
   clearly visible regardless of help tooltips, dark/light theme, or cards.
   ========================================================================== */

[data-testid="stAppViewContainer"] [data-testid="stButton"] button,
[data-testid="stAppViewContainer"] .stButton button,
[data-testid="stAppViewContainer"] [data-testid="stFormSubmitButton"] button,
[data-testid="stAppViewContainer"] .stFormSubmitButton button,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-secondary"],
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-tertiary"] {
    background: #0D9488 !important;
    background-color: #0D9488 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 1px solid rgba(147, 197, 253, 0.55) !important;
    border-radius: 12px !important;
    min-height: 44px !important;
    padding: 0.5rem 1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em !important;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.22) !important;
    opacity: 1 !important;
    cursor: pointer !important;
    transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease !important;
}

[data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"],
[data-testid="stAppViewContainer"] .stButton button[kind="primary"],
[data-testid="stAppViewContainer"] [data-testid="stButton"] button[kind="primary"] {
    background: #2563EB !important;
    background-color: #2563EB !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 1px solid rgba(186, 230, 253, 0.65) !important;
    box-shadow: 0 10px 24px rgba(14, 165, 233, 0.28) !important;
}

[data-testid="stAppViewContainer"] [data-testid="stDownloadButton"] button,
[data-testid="stAppViewContainer"] .stDownloadButton button {
    background: #16A34A !important;
    background-color: #16A34A !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 1px solid rgba(167, 243, 208, 0.55) !important;
    border-radius: 12px !important;
    min-height: 44px !important;
    padding: 0.5rem 1rem !important;
    font-weight: 700 !important;
    box-shadow: 0 8px 20px rgba(5, 150, 105, 0.25) !important;
    opacity: 1 !important;
}

[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a,
[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a:link,
[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a:visited {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.5rem !important;
    width: 100% !important;
    min-height: 46px !important;
    box-sizing: border-box !important;
    padding: 0.65rem 0.85rem !important;
    border: 1px solid #0f766e !important;
    border-radius: 10px !important;
    background: #0f766e !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    font-weight: 700 !important;
    line-height: 1.25 !important;
    text-align: center !important;
    text-decoration: none !important;
    white-space: normal !important;
}

[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a:hover {
    background: #115e59 !important;
    border-color: #115e59 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a *,
[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a p {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a:focus-visible {
    outline: 3px solid #5eead4 !important;
    outline-offset: 2px !important;
}

[data-testid="stAppViewContainer"] [data-testid="stCameraInput"] button,
[data-testid="stAppViewContainer"] [data-testid="stFileUploader"] button {
    background: #0D9488 !important;
    background-color: #0D9488 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 1px solid rgba(96, 165, 250, 0.65) !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* High-specificity text & icon rule so global p/span theme colors never hide button labels */
[data-testid="stAppViewContainer"] [data-testid="stButton"] button *,
[data-testid="stAppViewContainer"] [data-testid="stButton"] button [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] .stButton button *,
[data-testid="stAppViewContainer"] .stButton button [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] [data-testid="stDownloadButton"] button *,
[data-testid="stAppViewContainer"] [data-testid="stDownloadButton"] button [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] [data-testid="stFormSubmitButton"] button *,
[data-testid="stAppViewContainer"] [data-testid="stFormSubmitButton"] button [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"] *,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-secondary"] *,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-tertiary"] *,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-tertiary"] [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] [data-testid="stCameraInput"] button *,
[data-testid="stAppViewContainer"] [data-testid="stFileUploader"] button * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    fill: currentColor !important;
}

/* Hover / focus states */
[data-testid="stAppViewContainer"] [data-testid="stButton"] button:hover:not(:disabled),
[data-testid="stAppViewContainer"] .stButton button:hover:not(:disabled),
[data-testid="stAppViewContainer"] [data-testid="stDownloadButton"] button:hover:not(:disabled),
[data-testid="stAppViewContainer"] [data-testid="stFormSubmitButton"] button:hover:not(:disabled),
[data-testid="stAppViewContainer"] [data-testid="stCameraInput"] button:hover:not(:disabled),
[data-testid="stAppViewContainer"] [data-testid="stFileUploader"] button:hover:not(:disabled) {
    filter: brightness(1.1) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 10px 24px rgba(29, 78, 216, 0.32) !important;
}

[data-testid="stAppViewContainer"] [data-testid="stButton"] button:focus-visible,
[data-testid="stAppViewContainer"] [data-testid="stDownloadButton"] button:focus-visible {
    outline: 3px solid #93c5fd !important;
    outline-offset: 2px !important;
}

/* Disabled buttons remain legible and clearly distinguishable */
[data-testid="stAppViewContainer"] [data-testid="stButton"] button:disabled,
[data-testid="stAppViewContainer"] [data-testid="stButton"] button[disabled],
[data-testid="stAppViewContainer"] .stButton button:disabled,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"]:disabled,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-secondary"]:disabled {
    background: #475569 !important;
    background-color: #475569 !important;
    color: #f1f5f9 !important;
    -webkit-text-fill-color: #f1f5f9 !important;
    border: 1px solid #94a3b8 !important;
    opacity: 0.78 !important;
    cursor: not-allowed !important;
    box-shadow: none !important;
    transform: none !important;
}

[data-testid="stAppViewContainer"] [data-testid="stButton"] button:disabled *,
[data-testid="stAppViewContainer"] [data-testid="stButton"] button:disabled [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] .stButton button:disabled *,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-primary"]:disabled *,
[data-testid="stAppViewContainer"] [data-testid="stBaseButton-secondary"]:disabled * {
    color: #f1f5f9 !important;
    -webkit-text-fill-color: #f1f5f9 !important;
}

/* Specialized action buttons */
[data-testid="stAppViewContainer"] [class*="st-key-del_btn_"] button,
[data-testid="stAppViewContainer"] [class*="st-key-admin_listing_reject"] button {
    background: #DC2626 !important;
    background-color: #DC2626 !important;
    border: 1px solid rgba(252, 165, 165, 0.55) !important;
}

[data-testid="stAppViewContainer"] .st-key-reset_property_form button,
[data-testid="stAppViewContainer"] .st-key-btn_clear_all_camera_gallery button {
    background: #64748B !important;
    background-color: #64748B !important;
    border: 1px solid rgba(203, 213, 225, 0.55) !important;
}

[data-testid="stAppViewContainer"] [class*="st-key-admin_listing_approve"] button,
[data-testid="stAppViewContainer"] .st-key-save_valuation button {
    background: #16A34A !important;
    background-color: #16A34A !important;
    border: 1px solid rgba(134, 239, 172, 0.55) !important;
}

[data-testid="stAppViewContainer"] .st-key-nav_home_btn button {
    background: #0D9488 !important;
    background-color: #0D9488 !important;
    border: 1px solid rgba(153, 246, 228, 0.45) !important;
}

</style>
"""


def inject_button_visibility_css() -> None:
    """Inject high-contrast button CSS across all portals and dashboards."""
    st.markdown(BUTTON_VISIBILITY_CSS, unsafe_allow_html=True)
