"""Compatibility helpers for genuine property-image analysis.

Property values are estimated only by the verified structured-data model in
``price_model.py``. General-purpose image labels are not a price model.
"""

from __future__ import annotations

from typing import Any

from vision_module import analyze_image, analyze_images


def _extract_image_features(image_source: bytes | str) -> dict[str, Any]:
    """Expose actual pretrained visual labels and image-quality signals."""
    return analyze_image(image_source)


def load_image_valuation_model() -> dict[str, Any]:
    """Reject the retired synthetic image-price model explicitly."""
    raise RuntimeError(
        "Image-only property valuation is disabled. Use verified structured "
        "property data with price_model.py; image analysis is supplementary."
    )


def estimate_property_value_from_image(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Reject image-only price estimates instead of returning synthetic values."""
    del args, kwargs
    raise RuntimeError(
        "A photo alone cannot provide a reliable property valuation. Enter "
        "verified structured details and use the INR sale-trained model."
    )


__all__ = [
    "_extract_image_features",
    "analyze_image",
    "analyze_images",
    "estimate_property_value_from_image",
    "load_image_valuation_model",
]
