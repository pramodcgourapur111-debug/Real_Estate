"""Property photo validation, genuine image analysis, and optional structured valuation."""

from __future__ import annotations

import hashlib
from io import BytesIO
from math import ceil

from PIL import Image, UnidentifiedImageError
import pandas as pd
import streamlit as st

from price_model import build_property_features, predict_property_value
from proptech_features import format_indian_rupees
from vision_module import analyze_images

MAX_IMAGE_FILE_SIZE_MB = 15
MAX_PROPERTY_PHOTOS = 6
CONFIDENCE_UNCERTAINTY_THRESHOLD = 0.20


def validate_image_file(uploaded_file) -> tuple[bool, str, dict | None]:
    """Validate an uploaded image's size, decoding, and minimum dimensions."""
    if uploaded_file is None:
        return False, "No file provided.", None

    file_bytes = uploaded_file.getvalue()
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_IMAGE_FILE_SIZE_MB:
        return (
            False,
            f"Image file size ({size_mb:.2f} MB) exceeds the "
            f"{MAX_IMAGE_FILE_SIZE_MB} MB limit.",
            None,
        )
    try:
        image = Image.open(BytesIO(file_bytes))
        image.verify()
        image = Image.open(BytesIO(file_bytes))
        width, height = image.size
        if width < 64 or height < 64:
            return (
                False,
                f"Image resolution ({width}x{height}) is too small; minimum is 64x64.",
                None,
            )
        return True, "", {
            "format": image.format or "Unknown",
            "width": width,
            "height": height,
            "mode": image.mode,
            "size_kb": len(file_bytes) / 1024,
            "aspect_ratio": f"{width}:{height} ({width / max(1, height):.2f})",
        }
    except (OSError, ValueError, UnidentifiedImageError) as error:
        return False, f"Invalid or corrupted image: {error}", None


def analyze_single_photo(image_bytes: bytes) -> dict:
    """Return real ResNet-18 predictions and image-quality heuristics."""
    try:
        result = analyze_images([image_bytes])
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(f"Image analysis failed: {error}") from error

    predictions = [
        {
            "label": item["label"],
            "confidence_pct": round(item["confidence"] * 100, 2),
        }
        for item in result["top_predictions"][:5]
    ]
    top_confidence = predictions[0]["confidence_pct"] / 100 if predictions else 0
    uncertainty_reasons = []
    if top_confidence < CONFIDENCE_UNCERTAINTY_THRESHOLD:
        uncertainty_reasons.append(
            "The top general-purpose ImageNet label has low confidence."
        )
    return {
        "top_predictions": predictions,
        "primary_label": predictions[0]["label"] if predictions else "Unknown",
        "primary_confidence_pct": (
            predictions[0]["confidence_pct"] if predictions else 0.0
        ),
        "quality_score": round(result["quality_score"], 1),
        "stars": max(1, min(5, ceil(result["quality_score"] / 20))),
        "brightness": round(result["features"]["image_brightness"], 2),
        "sharpness": round(result["features"]["image_sharpness"], 4),
        "is_uncertain": bool(uncertainty_reasons),
        "uncertainty_reasons": uncertainty_reasons,
        "analysis": result,
    }


def _recommendations(analysis: dict) -> list[str]:
    features = analysis["features"]
    recommendations = []
    if features["image_brightness"] < 0.35:
        recommendations.append(
            "Retake the photo in brighter, even light; current low light limits visual evidence."
        )
    if features["image_sharpness"] < 0.035:
        recommendations.append(
            "Retake the photo with the camera steady and the room in focus."
        )
    if not recommendations:
        recommendations.append(
            "Confirm condition, structural quality, and amenities through an in-person inspection."
        )
    return recommendations


def render_photo_analysis_ui(
    valuation_bundle: dict | None = None,
    *,
    verified_sales: pd.DataFrame | None = None,
) -> None:
    """Analyze uploaded/captured photos; estimate value only with a real model."""
    st.markdown(
        """
        <style>
        .photo-analysis-header {
            background: linear-gradient(135deg, #0b172a, #123149);
            border: 1px solid rgba(37, 99, 235, .35);
            border-radius: 16px;
            padding: 22px 26px;
            margin-bottom: 20px;
        }
        .photo-analysis-header h2 {
            color: #f8fafc !important;
            margin: 0;
        }
        .photo-analysis-header p {
            color: #cbd5e1 !important;
            margin: 8px 0 0;
            line-height: 1.55;
        }
        @media (max-width: 640px) {
            .photo-analysis-header { padding: 18px; }
        }
        </style>
        <div class="photo-analysis-header">
            <h2>Property Photo Analysis</h2>
            <p>General ImageNet labels and photo-quality measurements are supporting evidence,
            not a property-condition inspection or a standalone valuation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    camera_image = st.camera_input(
        "Take a live property photo",
        key="user_photo_camera_input",
    )
    uploaded_images = st.file_uploader(
        "Or upload property photos",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="photo_analysis_uploads",
    )
    image_sources = []
    if camera_image is not None:
        is_valid, error_message, _ = validate_image_file(camera_image)
        if is_valid:
            image_sources.append(("camera-capture.jpg", camera_image.getvalue()))
        else:
            st.error(f"Camera image: {error_message}")
    for uploaded in (uploaded_images or [])[:MAX_PROPERTY_PHOTOS]:
        valid, error_message, _ = validate_image_file(uploaded)
        if valid:
            image_sources.append((uploaded.name, uploaded.getvalue()))
        else:
            st.error(f"{uploaded.name}: {error_message}")
    if len(uploaded_images or []) > MAX_PROPERTY_PHOTOS:
        st.warning(f"Only the first {MAX_PROPERTY_PHOTOS} uploaded photos are analyzed.")
    if not image_sources:
        st.info("Capture or upload at least one valid photo to analyze.")
        st.session_state.pop("latest_image_valuation_result", None)
        return

    image_hashes = [
        hashlib.sha256(content).hexdigest()
        for _, content in image_sources
    ]
    for name, content in image_sources:
        st.image(content, caption=name, use_container_width=True)
    st.markdown("#### Structured property facts")
    col1, col2 = st.columns(2)
    with col1:
        property_type = st.selectbox(
            "Property type",
            [
                "Apartment",
                "Independent House",
                "Villa",
                "Builder Floor",
                "Penthouse",
                "Row House",
                "Commercial Space",
            ],
            key="photo_valuation_property_type",
        )
        city = st.text_input("City", key="photo_valuation_city")
        locality = st.text_input("Locality", key="photo_valuation_locality")
        state = st.text_input("State", key="photo_valuation_state")
        district = st.text_input("District", key="photo_valuation_district")
        taluk = st.text_input("Taluk (optional)", key="photo_valuation_taluk")
        pincode = st.text_input(
            "PIN code (optional)",
            max_chars=6,
            key="photo_valuation_pincode",
        )
        built_area = st.number_input(
            "Built-up area (sq.ft.)",
            min_value=0,
            value=None,
            step=50,
            key="photo_valuation_built_area",
        )
        carpet_area = st.number_input(
            "Carpet area (sq.ft.; 0 if unknown)",
            min_value=0,
            value=0,
            step=50,
            key="photo_valuation_carpet_area",
        )
        bedrooms = st.number_input(
            "Bedrooms", min_value=0, value=None, key="photo_valuation_bedrooms"
        )
        bathrooms = st.number_input(
            "Bathrooms",
            min_value=0.0,
            value=None,
            step=0.5,
            key="photo_valuation_bathrooms",
        )
    with col2:
        property_age = st.number_input(
            "Property age (years)",
            min_value=0,
            value=None,
            key="photo_valuation_age",
        )
        floor_number = st.number_input(
            "Floor number", min_value=0, value=0, key="photo_valuation_floor"
        )
        total_floors = st.number_input(
            "Total floors (0 if unknown)",
            min_value=0,
            value=0,
            key="photo_valuation_total_floors",
        )
        amenities = st.multiselect(
            "Confirmed amenities",
            [
                "Parking",
                "Lift",
                "Security",
                "Gym",
                "Swimming pool",
                "Garden",
                "Clubhouse",
                "Power backup",
                "Water supply",
                "Balcony",
                "Air conditioning",
                "Furnished",
            ],
            key="photo_valuation_amenities",
            help="Select only amenities confirmed for this property.",
        )

    has_valuation_model = (
        valuation_bundle is not None
        and valuation_bundle.get("currency") == "INR"
    )
    uses_visual_quality = (
        has_valuation_model
        and "visual_quality" in valuation_bundle.get("feature_columns", ())
    )
    property_details = {
        "property_type": property_type,
        "city": city,
        "locality": locality,
        "state": state,
        "district": district,
        "taluk": taluk,
        "pincode": pincode,
        "built_up_area_sqft": built_area,
        "carpet_area_sqft": carpet_area or None,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "property_age_years": property_age,
        "floor_number": floor_number,
        "total_floors": total_floors or None,
        "amenities": amenities,
    }
    valuation_input_error = None
    try:
        build_property_features(
            property_details,
            require_complete_location=True,
        )
    except (TypeError, ValueError) as error:
        valuation_input_error = str(error)
    if has_valuation_model and valuation_input_error:
        st.info(f"Photo analysis can continue; valuation input needs attention: {valuation_input_error}")
    if not has_valuation_model:
        st.info(
            "No verified, recent INR sales model is available. Images can still be "
            "analyzed, but no property price will be invented."
        )
    analyze_button = st.button(
        "Analyze photos"
        if not has_valuation_model or valuation_input_error
        else "Analyze photos and estimate value",
        type="primary",
        use_container_width=True,
        key="btn_run_image_valuation",
    )
    signature = (
        tuple(image_hashes),
        property_type,
        city.strip(),
        locality.strip(),
        built_area,
        carpet_area,
        bedrooms,
        bathrooms,
        property_age,
        floor_number,
        total_floors,
        tuple(amenities),
        bool(has_valuation_model),
        bool(uses_visual_quality),
        valuation_input_error,
    )
    if analyze_button:
        try:
            with st.spinner("Analyzing the uploaded images..."):
                image_analysis = analyze_images(
                    [content for _, content in image_sources]
                )
                valuation = None
                if has_valuation_model and not valuation_input_error:
                    valuation = predict_property_value(
                        valuation_bundle,
                        property_details,
                        visual_analysis=image_analysis,
                        verified_sales=verified_sales,
                    )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            st.session_state.pop("latest_image_valuation_result", None)
            st.error(f"Photo analysis or valuation failed: {error}")
            return
        st.session_state["latest_image_valuation_result"] = {
            "image_analysis": image_analysis,
            "valuation": valuation,
            "signature": signature,
        }

    result = st.session_state.get("latest_image_valuation_result")
    if not result or result.get("signature") != signature:
        return

    image_analysis = result["image_analysis"]
    features = image_analysis["features"]
    st.markdown("---")
    st.markdown("### Image observations")
    from vision_appraisal import load_real_estate_vision_model

    try:
        vision_metadata = load_real_estate_vision_model()
    except RuntimeError as error:
        st.caption(f"Vision model metadata is unavailable: {error}")
    else:
        st.caption(
            f"Backbone: {vision_metadata['architecture']} "
            f"({vision_metadata['model_type']}); real-estate fine-tuned: "
            f"{vision_metadata['real_estate_finetuned']}."
        )
    image_metrics = st.columns(3)
    image_metrics[0].metric("Photo clarity heuristic", f"{image_analysis['quality_score']:.0f}/100")
    image_metrics[1].metric("Brightness", f"{features['image_brightness']:.2f}")
    image_metrics[2].metric("Sharpness", f"{features['image_sharpness']:.3f}")
    st.caption(
        "Clarity, brightness, and sharpness describe the photo only; they do not "
        "measure property condition or construction quality."
    )
    st.markdown("**General ImageNet labels (not verified room or amenity detections)**")
    st.write(
        " · ".join(
            f"{item['label']} ({item['confidence'] * 100:.1f}%)"
            for item in image_analysis["top_predictions"][:5]
        )
    )
    st.caption(
        "ImageNet labels are generic object guesses, not verified room, condition, "
        "finish, or amenity detections."
    )
    st.markdown("**Next steps**")
    for recommendation in _recommendations(image_analysis):
        st.markdown(f"- {recommendation}")

    valuation = result["valuation"]
    if valuation is None:
        return
    st.markdown("### Structured property estimate")
    price_columns = st.columns(3)
    price_columns[0].metric(
        "Estimated value",
        format_indian_rupees(valuation["predicted_value"]),
    )
    price_columns[1].metric(
        "90% residual range",
        f"{format_indian_rupees(valuation['lower_bound'])} – "
        f"{format_indian_rupees(valuation['upper_bound'])}",
    )
    price_columns[2].metric(
        "Estimated / built-up sq.ft.",
        format_indian_rupees(valuation["price_per_sqft"]),
    )
    price_columns[0].caption(
        f"Model uncertainty: ±{valuation['uncertainty_pct']:.1f}% "
        "of the point estimate."
    )
    if uses_visual_quality:
        st.caption(
            "The verified-sale model was trained with a visual-quality feature, "
            "so this photo's clarity score is included as an input. It measures "
            "the photo, not property condition, room type, defects, finish, or amenities."
        )
    else:
        st.caption(
            "The current verified-sale model was not trained with visual-quality "
            "data, so photos do not change this estimate. The generic ImageNet "
            "model cannot verify property condition, room type, defects, finish, "
            "or amenities."
        )
    benchmark = valuation_bundle.get("location_benchmarks", {}).get(city.strip())
    if benchmark and benchmark["records"] >= 5:
        city_rate = benchmark["median_price_per_sqft"]
        difference_pct = (
            valuation["price_per_sqft"] / city_rate - 1
        ) * 100
        st.metric(
            f"{city.strip()} training-set median / sq.ft. ({benchmark['records']} sales)",
            format_indian_rupees(city_rate),
            f"{difference_pct:+.1f}% vs city median",
        )
    st.caption(
        f"{valuation_bundle['model_name']} · "
        f"{valuation_bundle['training_rows']} verified, recent sales · "
        f"holdout MAE {format_indian_rupees(valuation_bundle['mae'])} · "
        f"RMSE {format_indian_rupees(valuation_bundle['rmse'])} · "
        f"R² {valuation_bundle['r2']:.3f}. "
        "This model estimate is not a formal appraisal."
    )
