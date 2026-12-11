"""Structured land-photo observations and conservative visual calibration."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import urllib.error
import urllib.request
from io import BytesIO
from typing import Any, Mapping

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from valuation_engine import estimate_land_value


OBSERVATION_SCHEMA_VERSION = 1
FEATURE_SCHEMA_VERSION = 2
MIN_CALIBRATION_RECORDS = 100
MIN_HOLDOUT_RECORDS = 20
MIN_TRAINING_RECORDS = 60
MIN_IMAGE_QUALITY_FOR_ADJUSTMENT = 35.0
MIN_REQUIRED_MAE_IMPROVEMENT_PCT = 5.0
MAX_ABSOLUTE_TEST_BIAS_PCT = 5.0
VISUAL_FEATURE_CATEGORIES = {
    "road_access": ("direct", "nearby", "not_visible"),
    "development_level": ("undeveloped", "sparse", "moderate", "dense"),
    "building_density": ("none", "low", "medium", "high"),
    "land_condition": ("bare", "vegetated", "paved", "disturbed", "unclear"),
    "terrain_slope": ("flat", "gentle", "steep", "uneven"),
    "drainage_waterlogging": ("visible_water", "no_visible_water"),
    "access_obstructions": ("visible", "none_visible"),
}
OBSERVATION_CATEGORIES = {
    "road_access": ("direct", "nearby", "not_visible", "unknown"),
    "development_level": ("undeveloped", "sparse", "moderate", "dense", "unknown"),
    "building_density": ("none", "low", "medium", "high", "unknown"),
    "land_condition": ("bare", "vegetated", "paved", "disturbed", "unclear", "unknown"),
    "terrain_slope": ("flat", "gentle", "steep", "uneven", "unknown"),
    "drainage_waterlogging": (
        "visible_water",
        "no_visible_water",
        "unclear",
        "unknown",
    ),
    "plot_boundaries": (
        "clearly_visible",
        "partially_visible",
        "not_visible",
        "unknown",
    ),
    "access_obstructions": ("visible", "none_visible", "unclear", "unknown"),
}
INFRASTRUCTURE_CATEGORIES = (
    "paved_road",
    "unpaved_road",
    "sidewalk",
    "street_lighting",
    "power_lines",
    "drainage_channel",
    "nearby_buildings",
    "none_visible",
    "unknown",
)


class LandVisionAPIError(RuntimeError):
    """Raised when an opted-in structured photo-analysis request fails."""


def _unknown_observations(reason: str) -> dict[str, dict[str, Any]]:
    return {
        field: {
            "value": None,
            "evidence": reason,
            "confidence": 0.0,
            "observable": False,
        }
        for field in (
            *OBSERVATION_CATEGORIES,
            "visible_infrastructure",
        )
    }


def _open_image(source: Any) -> Image.Image:
    if isinstance(source, (str, os.PathLike)):
        image = Image.open(source)
    else:
        image = Image.open(BytesIO(source))
    return ImageOps.exif_transpose(image).convert("RGB")


def _local_photo_analysis(images: list[Any]) -> dict[str, Any]:
    qualities: list[float] = []
    vegetation: list[float] = []
    earth_tones: list[float] = []
    edges: list[float] = []
    for source in images:
        image = _open_image(source)
        pixels = np.asarray(image.resize((256, 256)), dtype=np.float32) / 255.0
        gray = pixels.mean(axis=2)
        brightness = float(gray.mean())
        sharpness = float(
            (np.abs(np.diff(gray, axis=0)).mean()
             + np.abs(np.diff(gray, axis=1)).mean())
            / 2
        )
        quality = 100.0 * (
            0.45 * max(0.0, 1.0 - abs(brightness - 0.55) / 0.55)
            + 0.55 * min(1.0, sharpness / 0.12)
        )
        red, green, blue = (pixels[:, :, channel] for channel in range(3))
        vegetation.append(
            float(
                (
                    (green > red * 1.12)
                    & (green > blue * 1.05)
                    & (green > 0.18)
                ).mean()
            )
        )
        earth_tones.append(
            float(
                (
                    (red > green * 1.04)
                    & (green > blue * 1.08)
                    & (red > 0.16)
                ).mean()
            )
        )
        gradient = np.hypot(
            np.gradient(gray, axis=0),
            np.gradient(gray, axis=1),
        )
        edges.append(float((gradient > 0.12).mean()))
        qualities.append(quality)

    return {
        "quality_score": float(np.mean(qualities)),
        "land_visual_cues": {
            "vegetation_area_pct": 100.0 * float(np.mean(vegetation)),
            "earth_tone_area_pct": 100.0 * float(np.mean(earth_tones)),
            "edge_density_pct": 100.0 * float(np.mean(edges)),
            "recognized_tags": [],
        },
        "photos": [{"quality_score": score} for score in qualities],
    }


def _image_data_url(source: Any) -> str:
    image = _open_image(source)
    image.thumbnail((1536, 1536))
    output = BytesIO()
    image.save(output, format="JPEG", quality=85, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def _request_vision_api(
    images: list[Any],
    *,
    api_key: str,
    model: str,
) -> dict[str, Any]:
    instruction = (
        "Inspect these ordinary ground-level land photos. Return one JSON object "
        "with an 'observations' object containing every requested field. Each field "
        "must have 'value', 'evidence', 'confidence' (0 to 1, your self-assessment), "
        "and 'observable'. Use only the allowed category values given below. Set "
        "value to 'unknown' or null and observable=false when not supported by visible "
        "evidence. Evidence must describe visible pixels, not inferred facts. Never "
        "infer exact area, legal boundaries, ownership, exact location, sale price, "
        "soil quality, or underground utilities. The schema fields and allowed "
        "categories are: "
        + json.dumps(OBSERVATION_CATEGORIES, sort_keys=True)
        + "; visible_infrastructure is an array using "
        + json.dumps(INFRASTRUCTURE_CATEGORIES)
        + ". For visible_infrastructure use the same object format."
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
    content.extend(
        {
            "type": "image_url",
            "image_url": {"url": _image_data_url(image), "detail": "low"},
        }
        for image in images
    )
    body = json.dumps(
        {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": content,
                }
            ],
            "temperature": 0,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            response_body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise LandVisionAPIError(
            f"Vision service returned HTTP {error.code}."
        ) from error
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as error:
        raise LandVisionAPIError(
            f"Vision service request failed ({type(error).__name__})."
        ) from error

    try:
        response_text = response_body["choices"][0]["message"]["content"]
        parsed = json.loads(response_text)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise LandVisionAPIError(
            "Vision service did not return valid structured JSON."
        ) from error
    if not isinstance(parsed, dict):
        raise LandVisionAPIError("Vision service response must be a JSON object.")
    return parsed


def validate_land_visual_observations(value: Any) -> dict[str, Any]:
    """Validate and normalize model observations before display or calibration."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("Land visual observations are not valid JSON.") from error
    if not isinstance(value, Mapping):
        raise ValueError("Land visual observations must be a JSON object.")
    raw_observations = value.get("observations")
    if not isinstance(raw_observations, Mapping):
        raise ValueError("Land visual observations need an observations object.")

    observations: dict[str, dict[str, Any]] = {}
    unknown_fields: list[str] = []
    all_fields = (*OBSERVATION_CATEGORIES, "visible_infrastructure")
    for field in all_fields:
        raw = raw_observations.get(field)
        if not isinstance(raw, Mapping):
            observations[field] = {
                "value": None,
                "evidence": "No structured observation was returned.",
                "confidence": 0.0,
                "observable": False,
            }
            unknown_fields.append(field)
            continue
        raw_value = raw.get("value")
        allowed = (
            INFRASTRUCTURE_CATEGORIES
            if field == "visible_infrastructure"
            else OBSERVATION_CATEGORIES[field]
        )
        if field == "visible_infrastructure" and isinstance(raw_value, list):
            normalized_values = [
                str(item).strip().casefold()
                for item in raw_value
                if str(item).strip().casefold() in allowed
            ]
            normalized_value: Any = normalized_values
            valid_value = bool(normalized_values)
        else:
            normalized_value = (
                str(raw_value).strip().casefold()
                if raw_value is not None
                else None
            )
            valid_value = normalized_value in allowed
        confidence = raw.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            confidence = 0.0
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            confidence = 0.0
        observable = bool(raw.get("observable")) and valid_value
        evidence = str(raw.get("evidence") or "").strip()[:500]
        if not observable:
            normalized_value = None
            confidence = 0.0
            unknown_fields.append(field)
        observations[field] = {
            "value": normalized_value,
            "evidence": evidence or "No visible evidence supplied.",
            "confidence": confidence,
            "observable": observable,
        }

    source = str(value.get("source") or "")
    model_id = str(value.get("model_id") or "")
    return {
        "schema_version": OBSERVATION_SCHEMA_VERSION,
        "source": source,
        "model_id": model_id,
        "confidence_basis": "model_self_assessed_not_statistically_calibrated",
        "observations": observations,
        "unknown_fields": sorted(set(unknown_fields)),
    }


def analyze_land_photos(
    images: list[Any],
    *,
    allow_external_analysis: bool = False,
) -> dict[str, Any]:
    """Analyze photos locally; call the configured vision API only with consent."""
    if not images:
        raise ValueError("Upload at least one land inspection photo.")

    local_error = None
    try:
        import vision_module

        local_analysis = vision_module.analyze_land_images(images)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            f"Photo analysis is unavailable ({type(error).__name__}); "
            "continuing with entered plot details."
        ) from error

    output = {
        **local_analysis,
        "schema_version": OBSERVATION_SCHEMA_VERSION,
        "source": "local_pixel_heuristics",
        "model_id": "",
        "confidence_basis": "no_semantic_confidence_available",
        "observations": _unknown_observations(
            "Not identified by local color/edge heuristics."
        ),
        "unknown_fields": list((*OBSERVATION_CATEGORIES, "visible_infrastructure")),
        "analysis_error": local_error,
    }
    if not allow_external_analysis:
        return output

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        output["analysis_error"] = (
            "External vision analysis was requested, but OPENAI_API_KEY is not configured."
        )
        return output
    model = os.environ.get("OPENAI_VISION_MODEL", "gpt-4o-mini").strip()
    if not model:
        output["analysis_error"] = "OPENAI_VISION_MODEL must not be empty."
        return output
    try:
        response = _request_vision_api(images, api_key=api_key, model=model)
        normalized = validate_land_visual_observations(
            {
                **response,
                "source": "openai_vision",
                "model_id": model,
            }
        )
    except (LandVisionAPIError, ValueError) as error:
        output["analysis_error"] = str(error)
        return output
    output.update(normalized)
    output["source"] = "openai_vision"
    output["model_id"] = model
    output["analysis_error"] = None
    return output


def _land_features(observations: Mapping[str, Any]) -> dict[str, float]:
    values = observations.get("observations")
    if not isinstance(values, Mapping):
        return {}
    features: dict[str, float] = {}
    for field, categories in VISUAL_FEATURE_CATEGORIES.items():
        observation = values.get(field)
        if not isinstance(observation, Mapping) or not observation.get("observable"):
            continue
        value = observation.get("value")
        if value not in categories:
            continue
        features[f"{field}={value}"] = 1.0
    infrastructure = values.get("visible_infrastructure")
    if isinstance(infrastructure, Mapping) and infrastructure.get("observable"):
        infra_values = infrastructure.get("value")
        if isinstance(infra_values, list):
            for value in infra_values:
                if value in INFRASTRUCTURE_CATEGORIES and value not in {
                    "unknown",
                    "none_visible",
                }:
                    features[f"visible_infrastructure={value}"] = 1.0
    return features


def _as_bool(value: Any) -> bool:
    return str(value).strip().casefold() in {"true", "1", "yes", "y"}


def _number(value: Any, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _is_land_sale(row: Mapping[str, Any]) -> bool:
    property_type = str(row.get("property_type") or "").strip().casefold()
    return any(
        term in property_type
        for term in ("plot", "land", "farm")
    )


def _record_features(row: Mapping[str, Any]) -> dict[str, float]:
    raw = row.get("land_visual_observations")
    try:
        observations = validate_land_visual_observations(raw)
    except (ValueError, TypeError):
        return {}
    return _land_features(observations)


def _verified_comps(
    records: pd.DataFrame,
    *,
    city: str,
    locality: str,
    sale_date: pd.Timestamp,
    property_type: str,
    area_sqft: float,
) -> list[dict[str, float]]:
    comps: list[dict[str, float]] = []
    target_type = property_type.casefold()

    def type_family(value: str) -> str:
        if "agricultural" in value or "farm" in value:
            return "agricultural"
        if "commercial" in value:
            return "commercial"
        if "industrial" in value:
            return "industrial"
        return "residential"

    for _, comparable in records.iterrows():
        comparable_row = comparable.to_dict()
        comparable_type = str(comparable_row.get("property_type") or "").casefold()
        if not _is_land_sale(comparable_row):
            continue
        if type_family(comparable_type) != type_family(target_type):
            continue
        if str(comparable.get("city") or "").strip().casefold() != city.casefold():
            continue
        if str(comparable.get("locality") or "").strip().casefold() != locality.casefold():
            continue
        comparable_date = pd.to_datetime(comparable.get("sale_date"), errors="coerce")
        if pd.isna(comparable_date) or comparable_date >= sale_date:
            continue
        price = _number(comparable.get("price_inr"), 0.0)
        area = _number(
            comparable_row.get(
                "land_area_sqft",
                comparable_row.get("plot_area_sqft"),
            ),
            0.0,
        )
        if (
            price > 0
            and area > 0
            and (not area_sqft or area_sqft * 0.5 <= area <= area_sqft * 2.0)
        ):
            comps.append({"price": price, "area_sqft": area})
    return comps


def _base_prediction(
    row: Mapping[str, Any],
    records: pd.DataFrame,
    sale_date: pd.Timestamp,
) -> dict[str, Any] | None:
    city = str(row.get("city") or "").strip()
    locality = str(row.get("locality") or "").strip()
    area = _number(
        row.get("land_area_sqft", row.get("plot_area_sqft")),
        0.0,
    )
    if not city or not area:
        return None
    comps = _verified_comps(
        records,
        city=city,
        locality=locality,
        sale_date=sale_date,
        property_type=str(row.get("property_type") or ""),
        area_sqft=area,
    )
    try:
        return estimate_land_value(
            city=city,
            locality=locality,
            plot_area_sqft=area,
            zoning=str(row.get("zoning_category", row.get("zoning", "Residential"))),
            corner_plot=_as_bool(row.get("corner_plot_flag", row.get("corner_plot", False))),
            road_width_ft=_number(row.get("road_width_ft"), 20.0),
            access_road_type=str(row.get("access_road_type") or "Tar Road"),
            utilities=_as_bool(row.get("utilities_available", True)),
            topography=str(row.get("topography_type") or "Flat"),
            distance_to_main_road_m=_number(row.get("distance_to_main_road_m"), 0.0),
            fsi_far_ratio=_number(row.get("fsi_far_ratio"), 1.5),
            location_score=(
                _number(row.get("micro_location_score"), 5.0)
                if row.get("micro_location_score") is not None
                else None
            ),
            comps=comps,
        )
    except ValueError:
        return None


def _legacy_calibrate_visual_adjustment_model(
    approved_sales: pd.DataFrame,
) -> dict[str, Any]:
    """Fit only reviewed, verified land-photo records and require a time holdout win."""
    unavailable = {
        "model": None,
        "status": "not_calibrated",
        "reason": "",
    }
    if approved_sales.empty:
        unavailable["reason"] = "No administrator-approved land sale records are available."
        return unavailable
    records = approved_sales.copy()
    required = {
        "city",
        "locality",
        "sale_date",
        "price_inr",
        "land_area_sqft",
        "property_type",
        "land_visual_observations",
        "land_visual_reviewed_by_admin",
        "verified_sale",
        "verification_status",
    }
    missing = sorted(required.difference(records.columns))
    if missing:
        unavailable["reason"] = (
            "Approved transaction data is missing calibration fields: "
            + ", ".join(missing)
            + "."
        )
        return unavailable

    candidates: list[dict[str, Any]] = []
    for _, series in records.iterrows():
        row = series.to_dict()
        if (
            not _as_bool(row.get("verified_sale"))
            or str(row.get("verification_status") or "").casefold() != "verified"
            or not _as_bool(row.get("land_visual_reviewed_by_admin"))
            or not _is_land_sale(row)
        ):
            continue
        try:
            observation = validate_land_visual_observations(
                row.get("land_visual_observations")
            )
        except (ValueError, TypeError):
            continue
        if observation.get("source") != "openai_vision" or not observation.get("model_id"):
            continue
        features = _land_features(observation)
        sale_date = pd.to_datetime(row.get("sale_date"), errors="coerce")
        price = _number(row.get("price_inr"), 0.0)
        area = _number(row.get("land_area_sqft"), 0.0)
        if not features or pd.isna(sale_date) or price <= 0 or area <= 0:
            continue
        base = _base_prediction(row, records, sale_date)
        if not base or base["predicted_value"] <= 0:
            continue
        row["visual_features"] = features
        row["sale_date_parsed"] = sale_date
        row["target_adjustment"] = price / base["predicted_value"] - 1.0
        candidates.append(row)

    if len(candidates) < MIN_CALIBRATION_RECORDS:
        unavailable["status"] = "insufficient_reviewed_data"
        unavailable["reason"] = (
            f"Need at least {MIN_CALIBRATION_RECORDS} administrator-reviewed, "
            f"photo-linked verified land sales with usable observations; "
            f"found {len(candidates)}."
        )
        return unavailable

    model_ids = pd.Series(
        [str(row["land_visual_observations"].get("model_id"))
         if isinstance(row["land_visual_observations"], Mapping)
         else str(validate_land_visual_observations(
             row["land_visual_observations"]
         ).get("model_id"))
         for row in candidates]
    )
    model_id = str(model_ids.value_counts().index[0])
    candidates = [
        row
        for row in candidates
        if validate_land_visual_observations(
            row["land_visual_observations"]
        ).get("model_id") == model_id
    ]
    if len(candidates) < MIN_CALIBRATION_RECORDS:
        unavailable["status"] = "insufficient_reviewed_data"
        unavailable["reason"] = (
            f"Need {MIN_CALIBRATION_RECORDS} reviewed sales analyzed by the same "
            "vision model version."
        )
        return unavailable

    candidates.sort(key=lambda row: row["sale_date_parsed"])
    holdout_count = max(MIN_HOLDOUT_RECORDS, int(math.ceil(len(candidates) * 0.2)))
    train_rows = candidates[:-holdout_count]
    holdout_rows = candidates[-holdout_count:]
    if len(train_rows) < MIN_TRAINING_RECORDS:
        unavailable["status"] = "insufficient_reviewed_data"
        unavailable["reason"] = (
            f"At least {MIN_TRAINING_RECORDS} earlier records are required before "
            "reserving a chronological holdout."
        )
        return unavailable

    feature_names = tuple(
        f"{field}={category}"
        for field, categories in VISUAL_FEATURE_CATEGORIES.items()
        for category in categories
    )

    def matrix(rows: list[dict[str, Any]]) -> np.ndarray:
        return np.asarray(
            [
                [float(row["visual_features"].get(name, 0.0)) for name in feature_names]
                for row in rows
            ],
            dtype=float,
        )

    train_x = matrix(train_rows)
    train_y = np.asarray(
        [row["target_adjustment"] for row in train_rows],
        dtype=float,
    )
    holdout_x = matrix(holdout_rows)
    holdout_y = np.asarray(
        [row["target_adjustment"] for row in holdout_rows],
        dtype=float,
    )
    design = np.column_stack((np.ones(len(train_x)), train_x))
    coefficients, _, _, _ = np.linalg.lstsq(design, train_y, rcond=None)
    holdout_predictions = (
        np.column_stack((np.ones(len(holdout_x)), holdout_x)) @ coefficients
    )
    baseline_mae = float(np.mean(np.abs(holdout_y)))
    model_mae = float(np.mean(np.abs(holdout_y - holdout_predictions)))
    if not model_mae < baseline_mae:
        unavailable["status"] = "holdout_not_improved"
        unavailable["reason"] = (
            "The visual model did not beat the details-only baseline on the "
            "chronological holdout; no image adjustment was activated."
        )
        return unavailable

    holdout_errors = holdout_y - holdout_predictions
    target_bounds = np.quantile(train_y, [0.02, 0.98])
    model = {
        "validated": True,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "model_id": model_id,
        "feature_names": list(feature_names),
        "intercept": float(coefficients[0]),
        "coefficients": {
            name: float(value)
            for name, value in zip(feature_names, coefficients[1:])
        },
        "target_adjustment_bounds": [
            float(target_bounds[0]),
            float(target_bounds[1]),
        ],
        "validation": {
            "training_records": len(train_rows),
            "holdout_records": len(holdout_rows),
            "baseline_holdout_mae": baseline_mae,
            "visual_model_holdout_mae": model_mae,
            "holdout_improvement_pct": (
                100.0 * (baseline_mae - model_mae) / baseline_mae
                if baseline_mae > 0
                else 0.0
            ),
            "holdout_error_p05": float(np.quantile(holdout_errors, 0.05)),
            "holdout_error_p95": float(np.quantile(holdout_errors, 0.95)),
        },
    }
    return {
        "model": model,
        "status": "validated",
        "reason": "The visual model beat the details-only baseline on a chronological holdout.",
    }


def calibrate_visual_adjustment_model(
    approved_sales: pd.DataFrame,
) -> dict[str, Any]:
    """Train and evaluate an image model on transaction-isolated chronological splits."""
    result: dict[str, Any] = {
        "model": None,
        "status": "insufficient_reviewed_data",
        "reason": "",
        "dataset_records": 0,
        "validation": {},
    }
    if approved_sales.empty:
        result["reason"] = "No administrator-approved land sale records are available."
        return result
    required = {
        "city", "locality", "sale_date", "price_inr", "land_area_sqft",
        "property_type", "land_visual_observations",
        "land_visual_reviewed_by_admin", "land_photo_ids",
        "land_photo_sha256s", "land_photo_association_status",
        "verified_sale", "verification_status",
    }
    missing = sorted(required.difference(approved_sales.columns))
    if missing:
        result["reason"] = (
            f"Need at least {MIN_CALIBRATION_RECORDS} administrator-reviewed "
            "photo-linked verified land sales; image-link metadata is missing: "
            + ", ".join(missing)
        )
        return result

    records = approved_sales.copy()
    candidates: list[dict[str, Any]] = []
    seen_transactions: set[str] = set()
    seen_photo_hashes: set[str] = set()
    for _, series in records.iterrows():
        row = series.to_dict()
        transaction_id = str(
            row.get("transaction_id") or row.get("listing_id") or ""
        ).strip().casefold()
        photo_ids, photo_hashes = row.get("land_photo_ids"), row.get("land_photo_sha256s")
        for field, value in (("ids", photo_ids), ("hashes", photo_hashes)):
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    parsed = []
                if field == "ids":
                    photo_ids = parsed
                else:
                    photo_hashes = parsed
        if (
            not transaction_id
            or transaction_id in seen_transactions
            or not isinstance(photo_ids, list)
            or not photo_ids
            or not isinstance(photo_hashes, list)
            or not photo_hashes
            or len(photo_ids) != len(photo_hashes)
            or len({str(item).casefold() for item in photo_hashes}) != len(photo_hashes)
            or any(not str(item).strip() for item in photo_ids + photo_hashes)
            or any(str(item).casefold() in seen_photo_hashes for item in photo_hashes)
            or not _as_bool(row.get("verified_sale"))
            or str(row.get("verification_status") or "").casefold() != "verified"
            or not _as_bool(row.get("land_visual_reviewed_by_admin"))
            or str(row.get("land_photo_association_status") or "").casefold() != "approved"
            or not _is_land_sale(row)
        ):
            continue
        try:
            observation = validate_land_visual_observations(
                row.get("land_visual_observations")
            )
        except (ValueError, TypeError):
            continue
        if observation.get("source") != "openai_vision" or not observation.get("model_id"):
            continue
        features = _land_features(observation)
        sale_date = pd.to_datetime(row.get("sale_date"), errors="coerce")
        price = _number(row.get("price_inr"), 0.0)
        area = _number(row.get("land_area_sqft"), 0.0)
        if not features or pd.isna(sale_date) or price <= 0 or area <= 0:
            continue
        base = _base_prediction(row, records, sale_date)
        if not base or base["predicted_value"] <= 0:
            continue
        row.update(
            visual_features=features,
            sale_date_parsed=sale_date,
            transaction_key=transaction_id,
            price_actual=price,
            base_predicted_value=float(base["predicted_value"]),
            target_adjustment=price / base["predicted_value"] - 1.0,
        )
        candidates.append(row)
        seen_transactions.add(transaction_id)
        seen_photo_hashes.update(str(item).casefold() for item in photo_hashes)

    result["dataset_records"] = len(candidates)
    if len(candidates) < MIN_CALIBRATION_RECORDS:
        result["reason"] = (
            f"Need at least {MIN_CALIBRATION_RECORDS} administrator-reviewed, "
            f"photo-linked verified land sales with usable observations; found {len(candidates)}."
        )
        return result

    model_ids = [
        validate_land_visual_observations(row["land_visual_observations"])["model_id"]
        for row in candidates
    ]
    common_model_id = pd.Series(model_ids).value_counts().index[0]
    candidates = [
        row for row in candidates
        if validate_land_visual_observations(
            row["land_visual_observations"]
        )["model_id"] == common_model_id
    ]
    result["dataset_records"] = len(candidates)
    if len(candidates) < MIN_CALIBRATION_RECORDS:
        result["reason"] = (
            f"Need at least {MIN_CALIBRATION_RECORDS} usable photos analyzed by the "
            "same vision-model version."
        )
        return result

    candidates.sort(key=lambda row: (row["sale_date_parsed"], row["transaction_key"]))
    date_groups = sorted({row["sale_date_parsed"] for row in candidates})
    train_end = max(1, int(math.floor(len(date_groups) * 0.6)))
    validation_end = max(train_end + 1, int(math.floor(len(date_groups) * 0.8)))
    train_dates = set(date_groups[:train_end])
    validation_dates = set(date_groups[train_end:validation_end])
    test_dates = set(date_groups[validation_end:])
    train = [row for row in candidates if row["sale_date_parsed"] in train_dates]
    validation = [row for row in candidates if row["sale_date_parsed"] in validation_dates]
    test = [row for row in candidates if row["sale_date_parsed"] in test_dates]
    if (
        len(train) < MIN_TRAINING_RECORDS
        or len(validation) < MIN_HOLDOUT_RECORDS
        or len(test) < MIN_HOLDOUT_RECORDS
    ):
        result["reason"] = (
            "Chronological validation requires at least "
            f"{MIN_TRAINING_RECORDS} training, {MIN_HOLDOUT_RECORDS} validation, "
            f"and {MIN_HOLDOUT_RECORDS} test transactions; found "
            f"{len(train)}/{len(validation)}/{len(test)}."
        )
        return result

    all_names = tuple(
        f"{field}={category}"
        for field, categories in VISUAL_FEATURE_CATEGORIES.items()
        for category in categories
    ) + tuple(
        f"visible_infrastructure={category}"
        for category in INFRASTRUCTURE_CATEGORIES
        if category not in {"unknown", "none_visible"}
    )

    def feature_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
        return np.asarray(
            [
                [row["visual_features"].get(name, 0.0) for name in all_names]
                for row in rows
            ],
            dtype=float,
        )

    train_all = feature_matrix(train)
    active_columns = np.flatnonzero(np.ptp(train_all, axis=0) > 0)
    if not len(active_columns):
        result["reason"] = "Training photos contain no variable visual characteristics."
        return result
    feature_names = tuple(all_names[index] for index in active_columns)
    train_x = train_all[:, active_columns]
    train_y = np.asarray([row["target_adjustment"] for row in train])
    design = np.column_stack((np.ones(len(train_x)), train_x))
    coefficients, _, _, _ = np.linalg.lstsq(design, train_y, rcond=None)
    adjustment_bounds = np.quantile(train_y, [0.02, 0.98])

    def predict_adjustments(rows: list[dict[str, Any]]) -> np.ndarray:
        values = feature_matrix(rows)[:, active_columns]
        predicted = np.column_stack((np.ones(len(values)), values)) @ coefficients
        return np.clip(predicted, adjustment_bounds[0], adjustment_bounds[1])

    def evaluate(rows: list[dict[str, Any]], adjustments: np.ndarray) -> dict[str, Any]:
        actual = np.asarray([row["price_actual"] for row in rows], dtype=float)
        base = np.asarray([row["base_predicted_value"] for row in rows], dtype=float)
        image = base * (1.0 + adjustments)
        base_error, image_error = base - actual, image - actual

        def summarize(errors: np.ndarray, actual_values: np.ndarray) -> dict[str, float]:
            return {
                "mae_inr": float(np.mean(np.abs(errors))),
                "rmse_inr": float(np.sqrt(np.mean(np.square(errors)))),
                "mape_pct": float(
                    np.mean(np.abs(errors) / np.maximum(np.abs(actual_values), 1.0)) * 100
                ),
                "bias_inr": float(np.mean(errors)),
                "bias_pct": float(
                    np.mean(errors / np.maximum(np.abs(actual_values), 1.0)) * 100
                ),
            }

        baseline_metrics = summarize(base_error, actual)
        image_metrics = summarize(image_error, actual)
        paired_improvements = np.abs(base_error) - np.abs(image_error)
        random = np.random.default_rng(20261211)
        bootstrap_indexes = random.integers(
            0,
            len(paired_improvements),
            size=(2000, len(paired_improvements)),
        )
        bootstrap_means = paired_improvements[bootstrap_indexes].mean(axis=1)
        mae_ci = (
            100 * np.quantile(bootstrap_means, [0.025, 0.975])
            / baseline_metrics["mae_inr"]
            if baseline_metrics["mae_inr"] > 0
            else np.asarray([0.0, 0.0])
        )
        groups: dict[str, Any] = {}
        for group_field in ("locality", "property_type"):
            group_result = {}
            labels = sorted({str(row.get(group_field) or "Unknown") for row in rows})
            for label in labels:
                indices = [
                    index for index, row in enumerate(rows)
                    if str(row.get(group_field) or "Unknown") == label
                ]
                if len(indices) < 2:
                    continue
                group_actual = actual[indices]
                group_base = base_error[indices]
                group_image = image_error[indices]
                group_result[label] = {
                    "records": len(indices),
                    "baseline_mae_inr": float(np.mean(np.abs(group_base))),
                    "image_model_mae_inr": float(np.mean(np.abs(group_image))),
                    "baseline_rmse_inr": float(np.sqrt(np.mean(np.square(group_base)))),
                    "image_model_rmse_inr": float(np.sqrt(np.mean(np.square(group_image)))),
                    "baseline_mape_pct": float(
                        np.mean(np.abs(group_base) / np.maximum(np.abs(group_actual), 1.0)) * 100
                    ),
                    "image_model_mape_pct": float(
                        np.mean(np.abs(group_image) / np.maximum(np.abs(group_actual), 1.0)) * 100
                    ),
                    "baseline_bias_inr": float(np.mean(group_base)),
                    "image_model_bias_inr": float(np.mean(group_image)),
                }
            groups[group_field] = group_result
        return {
            "records": len(rows),
            "baseline": baseline_metrics,
            "image_model": image_metrics,
            "mae_improvement_pct": (
                100 * (baseline_metrics["mae_inr"] - image_metrics["mae_inr"])
                / baseline_metrics["mae_inr"]
                if baseline_metrics["mae_inr"] > 0 else 0.0
            ),
            "mae_improvement_ci_95_pct": [
                float(mae_ci[0]),
                float(mae_ci[1]),
            ],
            "groups": groups,
        }

    validation_metrics = evaluate(validation, predict_adjustments(validation))
    test_adjustments = predict_adjustments(test)
    test_metrics = evaluate(test, test_adjustments)
    split_metrics = {
        "training_records": len(train),
        "validation": validation_metrics,
        "test": test_metrics,
        "train_start": str(min(row["sale_date_parsed"] for row in train).date()),
        "train_end": str(max(row["sale_date_parsed"] for row in train).date()),
        "validation_start": str(min(row["sale_date_parsed"] for row in validation).date()),
        "validation_end": str(max(row["sale_date_parsed"] for row in validation).date()),
        "test_start": str(min(row["sale_date_parsed"] for row in test).date()),
        "test_end": str(max(row["sale_date_parsed"] for row in test).date()),
        "split_method": "chronological by sale date; transactions kept intact",
        "minimum_mae_improvement_pct": MIN_REQUIRED_MAE_IMPROVEMENT_PCT,
        "maximum_absolute_test_bias_pct": MAX_ABSOLUTE_TEST_BIAS_PCT,
    }
    result["validation"] = split_metrics

    def passes(metrics: Mapping[str, Any]) -> bool:
        baseline_metrics = metrics["baseline"]
        image_metrics = metrics["image_model"]
        return (
            metrics["mae_improvement_pct"] >= MIN_REQUIRED_MAE_IMPROVEMENT_PCT
            and metrics["mae_improvement_ci_95_pct"][0] > 0
            and image_metrics["rmse_inr"] < baseline_metrics["rmse_inr"]
            and abs(image_metrics["bias_pct"]) <= MAX_ABSOLUTE_TEST_BIAS_PCT
        )

    validation_passed = passes(validation_metrics)
    test_passed = passes(test_metrics)
    if not validation_passed or not test_passed:
        result["status"] = "holdout_not_improved"
        result["reason"] = (
            "The image model failed the predefined MAE improvement, paired 95% "
            "bootstrap confidence interval, RMSE, or bias criteria on chronological "
            "validation and/or unseen test data; no adjustment was activated."
        )
        return result

    adjustment_errors = (
        np.asarray([row["target_adjustment"] for row in test], dtype=float)
        - test_adjustments
    )
    training_data_fingerprint = hashlib.sha256(
        json.dumps(
            sorted(
                (
                    row["transaction_key"],
                    sorted(str(value) for value in row["land_photo_sha256s"]),
                )
                for row in candidates
            ),
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    model = {
        "validated": True,
        "approval_eligible": True,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "model_id": str(common_model_id),
        "training_data_fingerprint": training_data_fingerprint,
        "feature_names": list(feature_names),
        "intercept": float(coefficients[0]),
        "coefficients": {
            name: float(value) for name, value in zip(feature_names, coefficients[1:])
        },
        "target_adjustment_bounds": [
            float(adjustment_bounds[0]),
            float(adjustment_bounds[1]),
        ],
        "validation": {
            **split_metrics,
            "dataset_records": len(candidates),
            "holdout_records": len(test),
            "validation_passed": validation_passed,
            "test_passed": test_passed,
            "holdout_error_p05": float(np.quantile(adjustment_errors, 0.05)),
            "holdout_error_p95": float(np.quantile(adjustment_errors, 0.95)),
            "fit_records_exclude_validation_and_test": True,
        },
    }
    result.update(
        model=model,
        status="validated",
        reason=(
            "The image model passed both chronological validation and unseen-test "
            "criteria. Administrator approval is still required before production use."
        ),
    )
    return result


def predict_visual_adjustment(
    model: Mapping[str, Any] | None,
    analysis: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return a learned adjustment only for compatible, usable observations."""
    result = {
        "applied": False,
        "adjustment_pct": 0.0,
        "lower_adjustment_pct": 0.0,
        "upper_adjustment_pct": 0.0,
        "features": {},
        "contributions": [],
        "reason": "No validated image-derived adjustment model is available.",
    }
    if not model or not model.get("validated"):
        return result
    if model.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        result["reason"] = "The visual calibration feature schema is incompatible."
        return result
    if not analysis or analysis.get("source") != "openai_vision":
        result["reason"] = "No semantic photo observations are available for this estimate."
        return result
    if str(analysis.get("model_id") or "") != str(model.get("model_id") or ""):
        result["reason"] = "The photo-analysis model differs from the calibrated model."
        return result
    quality = _number(analysis.get("quality_score"), 0.0)
    if quality < MIN_IMAGE_QUALITY_FOR_ADJUSTMENT:
        result["reason"] = (
            "Photo quality is too low for the calibrated visual adjustment; "
            "the details-only estimate is retained."
        )
        return result
    features = _land_features(analysis)
    coefficients = model.get("coefficients")
    validation = model.get("validation")
    bounds = model.get("target_adjustment_bounds")
    if not features:
        result["reason"] = "No calibrated visual features were observable in the photo."
        return result
    if (
        not isinstance(coefficients, Mapping)
        or not isinstance(validation, Mapping)
        or not isinstance(bounds, (list, tuple))
        or len(bounds) != 2
    ):
        result["reason"] = "The visual calibration artifact is incomplete."
        return result

    intercept = _number(model.get("intercept"), 0.0)
    contributions = []
    prediction = intercept
    for feature, value in features.items():
        contribution = _number(coefficients.get(feature), 0.0) * value
        prediction += contribution
        contributions.append(
            {"feature": feature, "adjustment_pct": contribution * 100.0}
        )
    target_low, target_high = _number(bounds[0], -1.0), _number(bounds[1], 1.0)
    prediction = min(target_high, max(target_low, prediction))
    error_low = _number(validation.get("holdout_error_p05"), 0.0)
    error_high = _number(validation.get("holdout_error_p95"), 0.0)
    lower = min(target_high, max(target_low, prediction + error_low))
    upper = min(target_high, max(target_low, prediction + error_high))
    lower, upper = min(lower, prediction), max(upper, prediction)
    result.update(
        {
            "applied": True,
            "adjustment_pct": prediction,
            "lower_adjustment_pct": lower,
            "upper_adjustment_pct": upper,
            "features": features,
            "contributions": sorted(
                contributions,
                key=lambda item: abs(item["adjustment_pct"]),
                reverse=True,
            ),
            "reason": "Applied a visual adjustment learned from admin-reviewed verified land sales.",
        }
    )
    return result
