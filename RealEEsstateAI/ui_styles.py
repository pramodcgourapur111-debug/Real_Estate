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
    background: linear-gradient(135deg, #1d4ed8 0%, #0284c7 100%) !important;
    background-color: #1d4ed8 !important;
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
    background: linear-gradient(135deg, #0ea5e9 0%, #1d4ed8 100%) !important;
    background-color: #0284c7 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 1px solid rgba(186, 230, 253, 0.65) !important;
    box-shadow: 0 10px 24px rgba(14, 165, 233, 0.28) !important;
}

[data-testid="stAppViewContainer"] [data-testid="stDownloadButton"] button,
[data-testid="stAppViewContainer"] .stDownloadButton button {
    background: linear-gradient(135deg, #059669 0%, #0d9488 100%) !important;
    background-color: #059669 !important;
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

[data-testid="stAppViewContainer"] [data-testid="stCameraInput"] button,
[data-testid="stAppViewContainer"] [data-testid="stFileUploader"] button {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%) !important;
    background-color: #1e293b !important;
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
[data-testid="stAppViewContainer"] .st-key-admin_login_submit button,
[data-testid="stAppViewContainer"] [class*="st-key-del_btn_"] button,
[data-testid="stAppViewContainer"] .st-key-btn_clear_all_camera_gallery button {
    background: linear-gradient(135deg, #dc2626 0%, #991b1b 100%) !important;
    background-color: #dc2626 !important;
    border: 1px solid rgba(252, 165, 165, 0.55) !important;
}

[data-testid="stAppViewContainer"] .st-key-nav_home_btn button {
    background: linear-gradient(135deg, #0f766e 0%, #115e59 100%) !important;
    background-color: #0f766e !important;
    border: 1px solid rgba(153, 246, 228, 0.45) !important;
}

[data-testid="stAppViewContainer"] .st-key-btn_quick_demo_user button,
[data-testid="stAppViewContainer"] .st-key-broker_demo_login_btn button,
[data-testid="stAppViewContainer"] .st-key-btn_quick_demo_admin button {
    background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
    background-color: #059669 !important;
    border: 1px solid rgba(110, 231, 183, 0.55) !important;
}
</style>
"""


def inject_button_visibility_css() -> None:
    """Inject high-contrast button CSS across all portals and dashboards."""
    st.markdown(BUTTON_VISIBILITY_CSS, unsafe_allow_html=True)
