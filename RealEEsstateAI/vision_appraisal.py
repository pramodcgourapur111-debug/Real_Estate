"""Evidence-safe wrapper for the existing general-purpose ResNet-18 pipeline."""

from __future__ import annotations

from typing import Any

import streamlit as st


@st.cache_resource
def load_real_estate_vision_model() -> dict[str, Any]:
    """Expose the current generic model metadata; no real-estate model is trained."""
    from vision_module import get_model_metadata

    return get_model_metadata()


def appraise_photo(image_bytes: bytes) -> dict[str, Any]:
    """Return generic vision evidence and explicitly disable unsupported appraisal tags."""
    from photo_analyzer import analyze_single_photo

    generic = analyze_single_photo(image_bytes)
    metadata = load_real_estate_vision_model()
    return {
        "generic_analysis": generic,
        "model_type": metadata.get("model_type", "generic_imagenet"),
        "real_estate_classifier_available": False,
        "room_category": "Not classified",
        "condition_score": None,
        "condition_label": "Requires human inspection",
        "amenity_tags": [],
        "defect_tags": [],
        "price_modifier_pct": 0.0,
        "modifier_reason": (
            "No validated real-estate room/condition model is available. "
            "Generic ImageNet labels cannot support property-specific tags or price adjustments."
        ),
    }


def render_supplemental_photo_notice() -> None:
    st.info(
        "ResNet-18 currently provides generic ImageNet labels and image-quality "
        "signals only. Room classification, defect detection, finish scoring, and "
        "photo-based price adjustments are disabled until validated real-estate "
        "training data and a calibrated model are available."
    )
