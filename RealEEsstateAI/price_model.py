"""Train and serve a property-value model from verified INR sale records."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(BASE_DIR / "property_valuation_model.joblib")
DATA_PATH = BASE_DIR / "verified_property_sales.csv"
MODEL_FEATURE_SCHEMA_VERSION = 5
MIN_TRAINING_RECORDS = 50
MIN_TYPE_DISTRICT_SUPPORT = 5
MAX_HOLDOUT_MAPE_PERCENT = 60.0
MAX_HOLDOUT_NORMALIZED_MAE_PERCENT = 40.0
MIN_HOLDOUT_R2 = -0.25
MIN_PREDICTION_SPREAD_RATIO = 0.05

NUMERIC_FEATURES = [
    "built_up_area_sqft",
    "carpet_area_sqft",
    "land_area_sqft",
    "valuation_area_sqft",
    "bedrooms",
    "bathrooms",
    "property_age_years",
    "floor_number",
    "total_floors",
    "parking_spaces",
    "sale_year",
    "latitude",
    "longitude",
]
CATEGORICAL_FEATURES = [
    "property_type",
    "state",
    "district",
    "taluk",
    "city",
    "locality",
    "pincode",
    "construction_quality",
    "condition",
    "furnishing",
    "area_basis",
]
AMENITY_FEATURES = [
    "amenity_parking",
    "amenity_lift",
    "amenity_security",
    "amenity_gym",
    "amenity_pool",
    "amenity_garden",
    "amenity_clubhouse",
    "amenity_power_backup",
    "amenity_water_supply",
    "amenity_balcony",
    "amenity_air_conditioning",
    "amenity_furnished",
]
VISUAL_COLUMNS = ["visual_quality"]
BASE_FEATURE_COLUMNS = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES + AMENITY_FEATURES
)

ALIASES = {
    "built_up_area_sqft": ("built_up_area_sqft", "built_up_sqft", "sqft_living"),
    "carpet_area_sqft": ("carpet_area_sqft", "carpet_area", "sqft_carpet"),
    "land_area_sqft": ("land_area_sqft", "plot_area_sqft", "land_area", "site_area_sqft"),
    "property_age_years": ("property_age_years", "house_age", "age_years"),
    "floor_number": ("floor_number", "floor"),
    "total_floors": ("total_floors", "building_floors"),
    "parking_spaces": ("parking_spaces", "car_parking", "parking_count"),
    "sale_year": ("sale_year",),
    "property_type": ("property_type", "asset_type"),
    "state": ("state", "state_name"),
    "district": ("district", "district_name"),
    "taluk": ("taluk", "taluka", "subdistrict", "sub_district"),
    "city": ("city",),
    "locality": ("locality", "area_name", "neighborhood", "neighbourhood"),
    "pincode": ("pincode", "pin_code", "postal_code", "zip_code"),
    "construction_quality": ("construction_quality", "construction_grade", "build_quality"),
    "condition": ("condition", "property_condition", "condition_rating"),
    "furnishing": ("furnishing", "furnishing_status"),
    "area_basis": ("area_basis",),
    "address": ("address", "property_address", "property_location"),
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "long", "lon", "lng"),
    "visual_quality": ("visual_quality", "image_quality"),
}
AMENITY_TERMS = {
    "amenity_parking": ("parking",),
    "amenity_lift": ("lift", "elevator"),
    "amenity_security": ("security", "guard", "cctv"),
    "amenity_gym": ("gym", "fitness"),
    "amenity_pool": ("pool", "swimming"),
    "amenity_garden": ("garden", "landscaped"),
    "amenity_clubhouse": ("clubhouse", "community hall"),
    "amenity_power_backup": ("power backup", "generator"),
    "amenity_water_supply": ("water supply", "borewell"),
    "amenity_balcony": ("balcony", "terrace"),
    "amenity_air_conditioning": ("air conditioning", "air-conditioned", "a/c"),
    "amenity_furnished": ("furnished",),
}


class TrainingDataError(ValueError):
    """Raised when a valuation dataset cannot support a real model."""


def is_verified_recent_inr_sale(
    record: Mapping[str, Any],
    *,
    now: pd.Timestamp | None = None,
) -> bool:
    """Check that a record has recent, verified, sourced INR sale provenance."""
    verified = str(record.get("verified_sale", record.get("verified", "")))
    if verified.strip().lower() not in {"true", "1", "yes", "verified"}:
        return False
    source = record.get("source")
    if source is None or pd.isna(source) or not str(source).strip():
        return False
    verification_reference = record.get("verification_reference")
    if (
        verification_reference is None
        or pd.isna(verification_reference)
        or not str(verification_reference).strip()
    ):
        return False
    sale_date = pd.to_datetime(record.get("sale_date"), errors="coerce", utc=True)
    current_time = now or pd.Timestamp.now(tz="UTC")
    if (
        pd.isna(sale_date)
        or sale_date < current_time - pd.DateOffset(years=5)
        or sale_date > current_time
    ):
        return False
    currency = record.get("currency")
    if currency is None or pd.isna(currency) or str(currency).strip().upper() != "INR":
        return False
    status = record.get("verification_status")
    if status is not None and pd.notna(status):
        if str(status).strip().casefold() not in {"verified", "approved"}:
            return False
    recorded_price = record.get("price_inr")
    if (
        recorded_price is None
        or pd.isna(recorded_price)
        or not str(recorded_price).strip()
    ):
        recorded_price = record.get("price")
    if (
        recorded_price is None
        or pd.isna(recorded_price)
        or not str(recorded_price).strip()
    ):
        return False
    return True


def _deduplicate_transaction_records(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Keep exact repeats once and discard conflicting reuse of a transaction ID."""
    exact_deduplicated = data.drop_duplicates().copy()
    exact_duplicates_removed = len(data) - len(exact_deduplicated)
    if "listing_id" not in exact_deduplicated.columns:
        raise TrainingDataError(
            "Training data must include listing_id as a unique, non-personal "
            "transaction reference."
        )

    transaction_ids = (
        exact_deduplicated["listing_id"]
        .astype("string")
        .str.strip()
        .str.casefold()
    )
    has_transaction_id = transaction_ids.notna() & transaction_ids.ne("")
    conflicting_ids = transaction_ids[
        has_transaction_id & transaction_ids.duplicated(keep=False)
    ].unique()
    keep = has_transaction_id & ~transaction_ids.isin(conflicting_ids)
    return (
        exact_deduplicated.loc[keep].copy(),
        exact_duplicates_removed + int((has_transaction_id & transaction_ids.isin(conflicting_ids)).sum())
        + int((~has_transaction_id).sum()),
    )


def prepare_verified_comparable_records(data: pd.DataFrame) -> pd.DataFrame:
    """Return only usable, recent, verified INR sales in the comparables schema."""
    columns = [
        "id",
        "price",
        "property_type",
        "sqft_living",
        "bedrooms",
        "bathrooms",
        "house_age",
        "lat",
        "long",
        "area_name",
        "year",
        "sale_date",
        "source",
    ]
    if data.empty or "listing_id" not in data.columns:
        return pd.DataFrame(columns=columns)
    if "price_inr" in data.columns:
        price_column = "price_inr"
    elif {"price", "currency"}.issubset(data.columns):
        price_column = "price"
    else:
        return pd.DataFrame(columns=columns)

    provenance_valid = data.apply(
        lambda row: is_verified_recent_inr_sale(row.to_dict()),
        axis=1,
    )
    verified = data.loc[provenance_valid].copy()
    if verified.empty:
        return pd.DataFrame(columns=columns)
    verified, _ = _deduplicate_transaction_records(verified)
    if verified.empty:
        return pd.DataFrame(columns=columns)

    records = pd.DataFrame(
        {
            "id": verified["listing_id"].astype(str).str.strip(),
            "price": _numeric_series(verified[price_column]),
            "property_type": _column(
                verified,
                ALIASES["property_type"],
            ).fillna("").astype(str).str.strip(),
            "sqft_living": _numeric_series(
                _column(verified, ALIASES["built_up_area_sqft"])
            ),
            "bedrooms": _numeric_series(_column(verified, ("bedrooms",))),
            "bathrooms": _numeric_series(_column(verified, ("bathrooms",))),
            "house_age": _numeric_series(
                _column(verified, ALIASES["property_age_years"])
            ),
            "lat": _numeric_series(_column(verified, ALIASES["latitude"])),
            "long": _numeric_series(_column(verified, ALIASES["longitude"])),
            "area_name": _column(verified, ALIASES["locality"]).fillna(""),
            "sale_date": pd.to_datetime(
                verified["sale_date"],
                errors="coerce",
                utc=True,
            ),
            "source": verified["source"].astype(str).str.strip(),
        },
        index=verified.index,
    )
    records["year"] = records["sale_date"].dt.year
    numeric_columns = [
        "price",
        "sqft_living",
        "bedrooms",
        "bathrooms",
        "house_age",
        "lat",
        "long",
    ]
    valid = pd.Series(
        np.isfinite(records[numeric_columns].to_numpy(dtype=float)).all(axis=1),
        index=records.index,
    )
    valid &= (
        records["price"].gt(0)
        & records["property_type"].str.strip().str.casefold().ne("unknown")
        & records["property_type"].str.strip().ne("")
        & records["sqft_living"].gt(0)
        & records["bedrooms"].ge(0)
        & records["bathrooms"].gt(0)
        & records["house_age"].ge(0)
        & records["lat"].between(-90, 90)
        & records["long"].between(-180, 180)
    )
    return records.loc[valid, columns].reset_index(drop=True)


def _valid_optional_numeric(
    series: pd.Series,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> pd.Series:
    present = series.notna() & series.astype(str).str.strip().ne("")
    numeric = _numeric_series(series)
    valid = numeric.notna() & np.isfinite(numeric)
    if minimum is not None:
        valid &= numeric.ge(minimum)
    if maximum is not None:
        valid &= numeric.le(maximum)
    return ~present | valid


def _column(data: pd.DataFrame, aliases: tuple[str, ...]) -> pd.Series:
    for name in aliases:
        if name in data.columns:
            return data[name]
    return pd.Series(np.nan, index=data.index)


def _standardize_text(value: Any) -> str:
    if not _present(value):
        return ""
    return " ".join(str(value).split())


def _standardize_property_type(value: Any) -> str:
    text = _standardize_text(value)
    aliases = {
        "apartment": "Apartment",
        "flat": "Apartment",
        "apartment / flat": "Apartment",
        "independent house": "Independent House",
        "independent house / villa": "Independent House",
        "villa": "Villa",
        "residential plot": "Residential Plot",
        "plot": "Residential Plot",
        "plot / land": "Residential Plot",
        "residential land": "Residential Plot",
        "vacant land": "Residential Plot",
        "vacant plot": "Residential Plot",
        "open land": "Residential Plot",
        "open plot": "Residential Plot",
        "empty plot": "Residential Plot",
        "undeveloped land": "Residential Plot",
        "undeveloped plot": "Residential Plot",
        "commercial plot": "Commercial Plot",
        "commercial land": "Commercial Plot",
        "industrial land": "Industrial Land",
        "agricultural land": "Agricultural Land",
        "agricultural plot": "Agricultural Land",
        "farm land": "Agricultural Land",
        "farmland": "Agricultural Land",
        "commercial": "Commercial Space",
        "commercial space": "Commercial Space",
    }
    return aliases.get(text.casefold(), text)


def _standardize_city(value: Any) -> str:
    text = _standardize_text(value)
    aliases = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "madras": "Chennai",
        "chennai": "Chennai",
        "calcutta": "Kolkata",
        "kolkata": "Kolkata",
        "new delhi": "Delhi",
        "delhi": "Delhi",
    }
    return aliases.get(text.casefold(), text)


_KARNATAKA_DISTRICTS = {
    "bagalkot": "Bagalkot",
    "ballari": "Ballari",
    "bellary": "Ballari",
    "belagavi": "Belagavi",
    "belgaum": "Belagavi",
    "bengaluru rural": "Bengaluru Rural",
    "bangalore rural": "Bengaluru Rural",
    "bengaluru urban": "Bengaluru Urban",
    "bangalore urban": "Bengaluru Urban",
    "bidar": "Bidar",
    "chamarajanagar": "Chamarajanagar",
    "chikkaballapur": "Chikkaballapur",
    "chikballapur": "Chikkaballapur",
    "chikkamagaluru": "Chikkamagaluru",
    "chikmagalur": "Chikkamagaluru",
    "chitradurga": "Chitradurga",
    "dakshina kannada": "Dakshina Kannada",
    "davanagere": "Davanagere",
    "dharwad": "Dharwad",
    "gadag": "Gadag",
    "hassan": "Hassan",
    "haveri": "Haveri",
    "kalaburagi": "Kalaburagi",
    "gulbarga": "Kalaburagi",
    "kodagu": "Kodagu",
    "coorg": "Kodagu",
    "kolar": "Kolar",
    "koppal": "Koppal",
    "mandya": "Mandya",
    "mysuru": "Mysuru",
    "mysore": "Mysuru",
    "raichur": "Raichur",
    "ramanagara": "Ramanagara",
    "shimoga": "Shivamogga",
    "shivamogga": "Shivamogga",
    "tumakuru": "Tumakuru",
    "tumkur": "Tumakuru",
    "udupi": "Udupi",
    "uttara kannada": "Uttara Kannada",
    "north kanara": "Uttara Kannada",
    "vijayapura": "Vijayapura",
    "bijapur": "Vijayapura",
    "vijayanagara": "Vijayanagara",
    "yadgir": "Yadgir",
}
KARNATAKA_DISTRICT_NAMES = tuple(
    sorted(set(_KARNATAKA_DISTRICTS.values()))
)


def _standardize_district(value: Any) -> str:
    text = _standardize_text(value)
    return _KARNATAKA_DISTRICTS.get(text.casefold(), text)


LAND_PROPERTY_TYPES = {
    "residential plot",
    "commercial plot",
    "industrial land",
    "agricultural land",
    "plot / land",
}


def is_land_property_type(value: Any) -> bool:
    """Return whether the selected property type is vacant/agricultural land."""
    return _standardize_property_type(value).casefold() in LAND_PROPERTY_TYPES


def _is_land_property_type(value: Any) -> bool:
    return is_land_property_type(value)


def normalize_sale_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize documented transaction-header aliases without filling missing facts."""
    normalized = data.copy()
    normalized.columns = [
        re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")
        for column in normalized.columns
    ]
    aliases = {
        "transaction_id": "listing_id",
        "transaction_date": "sale_date",
        "property_location": "address",
        "property_address": "address",
        "sale_price_inr": "price_inr",
        "sale_price_in_inr": "price_inr",
        "price_in_inr": "price_inr",
        "sale_amount_inr": "price_inr",
        "bhk": "bhk_configuration",
        "bhk_config": "bhk_configuration",
        "pin_code": "pincode",
        "zip_code": "pincode",
        "postal_code": "pincode",
        "state_name": "state",
        "district_name": "district",
        "taluka": "taluk",
        "subdistrict": "taluk",
        "sub_district": "taluk",
        "asset_type": "property_type",
        "plot_area_sqft": "land_area_sqft",
        "land_area": "land_area_sqft",
        "site_area_sqft": "land_area_sqft",
        "car_parking": "parking_spaces",
        "parking_count": "parking_spaces",
        "construction_grade": "construction_quality",
        "build_quality": "construction_quality",
        "property_condition": "condition",
        "condition_rating": "condition",
        "furnishing_status": "furnishing",
        "lat": "latitude",
        "long": "longitude",
        "lon": "longitude",
        "lng": "longitude",
    }
    rename = {
        source: target
        for source, target in aliases.items()
        if source in normalized.columns and target not in normalized.columns
    }
    normalized = normalized.rename(columns=rename)
    for column in ("address", "locality", "city", "state", "district", "taluk"):
        if column in normalized.columns:
            normalized[column] = normalized[column].map(_standardize_text)
    if "city" in normalized.columns:
        normalized["city"] = normalized["city"].map(_standardize_city)
    if "property_type" in normalized.columns:
        normalized["property_type"] = normalized["property_type"].map(
            _standardize_property_type
        )
    if "district" in normalized.columns:
        normalized["district"] = normalized["district"].map(_standardize_district)
    if "area_unit" in normalized.columns:
        area_units = normalized["area_unit"].map(
            lambda value: _standardize_text(value).casefold()
        )
        square_meter_units = {
            "sqm",
            "sq m",
            "square meter",
            "square meters",
            "square metre",
            "square metres",
            "m2",
            "m²",
        }
        square_foot_units = {
            "",
            "sqft",
            "sq ft",
            "square foot",
            "square feet",
            "ft2",
            "ft²",
        }
        recognized = square_meter_units | square_foot_units
        conversion = area_units.map(
            lambda unit: 10.7639104167 if unit in square_meter_units else 1.0
        )
        for destination, aliases in (
            ("built_up_area_sqft", ALIASES["built_up_area_sqft"]),
            ("carpet_area_sqft", ALIASES["carpet_area_sqft"]),
            ("land_area_sqft", ALIASES["land_area_sqft"]),
        ):
            source = next(
                (name for name in aliases if name in normalized.columns),
                None,
            )
            if source is not None:
                normalized[destination] = (
                    normalized[source].map(_numeric_value) * conversion
                )
        normalized["area_unit"] = area_units.map(
            lambda unit: "sqft" if unit in recognized else unit
        )
    if "bedrooms" not in normalized.columns and "bhk_configuration" in normalized.columns:
        normalized["bedrooms"] = normalized["bhk_configuration"].map(
            lambda value: (
                float(re.match(r"\s*(\d+(?:\.\d+)?)", str(value)).group(1))
                if re.match(r"\s*(\d+(?:\.\d+)?)", str(value))
                else np.nan
            )
        )
    numeric_columns = [
        ("built_up_area_sqft", ALIASES["built_up_area_sqft"]),
        ("carpet_area_sqft", ALIASES["carpet_area_sqft"]),
        ("land_area_sqft", ALIASES["land_area_sqft"]),
        ("price_per_sqft", ("price_per_sqft",)),
        ("bathrooms", ("bathrooms",)),
        ("property_age_years", ALIASES["property_age_years"]),
        ("floor_number", ALIASES["floor_number"]),
        ("total_floors", ALIASES["total_floors"]),
        ("parking_spaces", ALIASES["parking_spaces"]),
        ("latitude", ALIASES["latitude"]),
        ("longitude", ALIASES["longitude"]),
    ]
    price_aliases = ("price_inr", "sale_price_inr")
    if "currency" in normalized.columns:
        price_aliases += ("price",)
    numeric_columns.append(("price_inr", price_aliases))
    for column, candidates in numeric_columns:
        values = _column(normalized, candidates)
        if any(name in normalized.columns for name in candidates):
            normalized[column] = _numeric_series(values)
    return normalized


def _numeric_value(value: Any) -> float:
    if value is None or pd.isna(value):
        return np.nan
    text = str(value).strip().replace("₹", "").replace(",", "")
    return pd.to_numeric(text, errors="coerce")


def _numeric_series(series: pd.Series) -> pd.Series:
    return series.map(_numeric_value)


def _present(value: Any) -> bool:
    if value is None:
        return False
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return False
    except (TypeError, ValueError):
        pass
    return bool(str(value).strip())


def _verification_claim(value: Any) -> bool:
    return str(value).strip().casefold() in {"true", "1", "yes", "verified"}


def validate_sale_records(
    data: pd.DataFrame,
    *,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Return each imported record with a readiness state and precise rejection reason."""
    records = normalize_sale_columns(data)
    result = records.copy()
    if result.empty:
        result["_validation_status"] = pd.Series(dtype=str)
        result["_rejection_reason"] = pd.Series(dtype=str)
        result["_review_flags"] = pd.Series(dtype=str)
        return result

    current_time = now or pd.Timestamp.now(tz="UTC")
    statuses: list[str] = []
    reasons_by_row: list[str] = []
    review_flags_by_row: list[str] = []
    transaction_ids: list[str] = []
    canonical_rows: list[str] = []
    built_up_values = _column(records, ALIASES["built_up_area_sqft"])
    carpet_values = _column(records, ALIASES["carpet_area_sqft"])
    land_values = _column(records, ALIASES["land_area_sqft"])

    for row_position, (_, row) in enumerate(records.iterrows()):
        reasons: list[str] = []
        review_flags: list[str] = []
        transaction_id = row.get("listing_id")
        transaction_ids.append(
            str(transaction_id).strip().casefold()
            if _present(transaction_id)
            else ""
        )
        canonical_rows.append(
            json.dumps(
                {
                    str(column): (
                        None if not _present(value) else str(value).strip()
                    )
                    for column, value in row.items()
                },
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
        )

        if not _present(transaction_id):
            reasons.append("Missing unique transaction ID (listing_id).")

        property_type = row.get("property_type", row.get("asset_type"))
        area_unit = _standardize_text(row.get("area_unit")).casefold()
        if area_unit and area_unit not in {"sqft", "sq ft", "square foot", "square feet"}:
            reasons.append(
                "Unsupported area unit; provide square feet or an explicit convertible unit."
            )
        if not _present(property_type):
            reasons.append("Missing property type.")

        for column, label in (
            ("address", "property location/address"),
            ("locality", "locality"),
            ("city", "city"),
            ("state", "state"),
        ):
            aliases = ALIASES.get(column, (column,))
            value = next(
                (row.get(alias) for alias in aliases if _present(row.get(alias))),
                None,
            )
            if not _present(value):
                reasons.append(f"Missing {label}.")
        if not _present(row.get("district")):
            review_flags.append(
                "District is missing; add the official district for geographic model coverage."
            )

        pincode = row.get("pincode")
        if not _present(pincode):
            reasons.append("Missing PIN code.")
        else:
            pincode_text = str(pincode).strip()
            if re.fullmatch(r"\d+\.0", pincode_text):
                pincode_text = pincode_text[:-2]
            if not re.fullmatch(r"\d{6}", pincode_text):
                reasons.append("PIN code must contain exactly six digits.")

        raw_price = row.get("price_inr")
        if not _present(raw_price):
            raw_price = row.get("price")
        price = _numeric_value(raw_price)
        if not np.isfinite(price) or price <= 0:
            reasons.append("Sale price must be a positive numeric INR amount.")

        currency = row.get("currency")
        if not _present(currency) or str(currency).strip().upper() != "INR":
            reasons.append("Currency must be explicitly INR.")

        built_up_area = _numeric_value(built_up_values.iloc[row_position])
        carpet_area = _numeric_value(carpet_values.iloc[row_position])
        land_area = _numeric_value(land_values.iloc[row_position])
        land_property = _is_land_property_type(property_type)
        if land_property:
            if not np.isfinite(land_area) or land_area <= 0:
                reasons.append(
                    "Land area must be a positive numeric value for plot or agricultural-land sales."
                )
        elif not np.isfinite(built_up_area) or built_up_area <= 0:
            reasons.append("Built-up area must be a positive numeric value.")
        if np.isfinite(carpet_area) and carpet_area < 0:
            reasons.append("Carpet area cannot be negative.")
        if (
            np.isfinite(carpet_area)
            and np.isfinite(built_up_area)
            and built_up_area > 0
            and carpet_area > built_up_area
        ):
            reasons.append("Carpet area cannot exceed built-up area.")
        if np.isfinite(land_area) and land_area < 0:
            reasons.append("Land area cannot be negative.")
        price_per_sqft = _numeric_value(row.get("price_per_sqft"))
        rate_area = land_area if land_property else built_up_area
        if _present(row.get("price_per_sqft")) and (
            not np.isfinite(price_per_sqft) or price_per_sqft <= 0
        ):
            reasons.append("Price per square foot must be positive when supplied.")
        elif (
            _present(row.get("price_per_sqft"))
            and np.isfinite(price)
            and price > 0
            and np.isfinite(rate_area)
            and rate_area > 0
            and abs(price_per_sqft - price / rate_area)
            / (price / rate_area)
            > 0.1
        ):
            review_flags.append(
                "Supplied price per square foot differs from sale price divided "
                "by built-up area by more than 10%; confirm the area basis and amount."
            )

        property_type_text = (
            str(property_type).casefold() if _present(property_type) else ""
        )
        if not _present(row.get("bhk_configuration")) and not _present(
            row.get("bedrooms")
        ):
            if not any(term in property_type_text for term in ("plot", "land", "commercial")):
                reasons.append("Missing BHK configuration or bedroom count.")
        for column, minimum, maximum in (
            ("bedrooms", 0, None),
            ("bathrooms", 0, None),
            ("property_age_years", 0, None),
            ("floor_number", 0, None),
            ("total_floors", 0, None),
            ("parking_spaces", 0, None),
            ("land_area_sqft", 0, None),
            ("latitude", -90, 90),
            ("longitude", -180, 180),
        ):
            if _present(row.get(column)):
                number = _numeric_value(row.get(column))
                if (
                    not np.isfinite(number)
                    or (minimum is not None and number < minimum)
                    or (maximum is not None and number > maximum)
                ):
                    reasons.append(f"{column} has an invalid numeric value.")

        if _present(row.get("latitude")) != _present(row.get("longitude")):
            reasons.append("Latitude and longitude must be supplied together.")

        sale_date = pd.to_datetime(row.get("sale_date"), errors="coerce", utc=True)
        is_outdated = (
            pd.isna(sale_date)
            or sale_date < current_time - pd.DateOffset(years=5)
            or sale_date > current_time
        )
        if pd.isna(sale_date):
            reasons.append("Transaction date is missing or invalid.")
        elif sale_date < current_time - pd.DateOffset(years=5):
            reasons.append("Transaction date is more than five years old.")
        elif sale_date > current_time:
            reasons.append("Transaction date cannot be in the future.")

        if not _present(row.get("source")):
            reasons.append("Missing data source.")
        if not _present(row.get("verification_reference")):
            reasons.append("Missing verification evidence/reference.")

        verification_status = row.get("verification_status")
        has_verified_claim = _verification_claim(
            row.get("verified_sale", row.get("verified", ""))
        )
        if (
            _present(verification_status)
            and str(verification_status).strip().casefold()
            not in {"verified", "approved"}
        ):
            has_verified_claim = False

        reasons_by_row.append("; ".join(reasons))
        review_flags_by_row.append("; ".join(review_flags))
        if reasons:
            statuses.append("outdated" if is_outdated else "invalid")
        elif not has_verified_claim:
            statuses.append("pending_verification")
        else:
            statuses.append("valid")

    duplicate_ids: dict[str, list[int]] = {}
    for index, transaction_id in enumerate(transaction_ids):
        if transaction_id:
            duplicate_ids.setdefault(transaction_id, []).append(index)
    exact_seen: set[str] = set()
    for transaction_id, row_indexes in duplicate_ids.items():
        if len(row_indexes) < 2:
            continue
        unique_rows = {canonical_rows[index] for index in row_indexes}
        if len(unique_rows) == 1:
            for index in row_indexes[1:]:
                statuses[index] = "duplicate"
                detail = reasons_by_row[index]
                reasons_by_row[index] = "; ".join(
                    part
                    for part in ("Exact duplicate transaction row.", detail)
                    if part
                )
        else:
            for index in row_indexes:
                statuses[index] = "conflicting_transaction_id"
                detail = reasons_by_row[index]
                reasons_by_row[index] = "; ".join(
                    part
                    for part in (
                        "Transaction ID is reused with conflicting transaction details.",
                        detail,
                    )
                    if part
                )
    for index, canonical_row in enumerate(canonical_rows):
        if canonical_row in exact_seen and statuses[index] not in {
            "duplicate",
            "conflicting_transaction_id",
        }:
            statuses[index] = "duplicate"
            detail = reasons_by_row[index]
            reasons_by_row[index] = "; ".join(
                part
                for part in ("Exact duplicate transaction row.", detail)
                if part
            )
        exact_seen.add(canonical_row)

    result["_validation_status"] = statuses
    result["_rejection_reason"] = reasons_by_row
    result["_review_flags"] = review_flags_by_row
    return result


def _amenity_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, Mapping):
        value = [name for name, enabled in value.items() if enabled]
    if isinstance(value, (list, tuple, set)):
        value = " ".join(str(item) for item in value)
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower().replace("_", " ")


def _amenity_features(value: Any) -> dict[str, float]:
    text = _amenity_text(value)
    return {
        feature: float(any(term in text for term in terms))
        for feature, terms in AMENITY_TERMS.items()
    }


def _feature_row(
    values: Mapping[str, Any],
    *,
    amenity_value: Any = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for feature in NUMERIC_FEATURES:
        aliases = ALIASES.get(feature, (feature,))
        value = next((values[name] for name in aliases if name in values), np.nan)
        if feature == "sale_year" and pd.isna(value):
            sale_date = values.get("sale_date")
            if sale_date is not None and pd.notna(sale_date):
                parsed_date = pd.to_datetime(sale_date, errors="coerce")
                value = parsed_date.year if pd.notna(parsed_date) else np.nan
        row[feature] = _numeric_value(value)
    for feature in CATEGORICAL_FEATURES:
        aliases = ALIASES.get(feature, (feature,))
        value = next((values[name] for name in aliases if name in values), None)
        if feature == "property_type":
            row[feature] = _standardize_property_type(value) or "Unknown"
        elif feature == "city":
            row[feature] = _standardize_city(value) or "Unknown"
        elif feature == "district":
            row[feature] = _standardize_district(value) or "Unknown"
        elif feature == "pincode":
            text = _standardize_text(value)
            row[feature] = re.sub(r"\.0$", "", text) if text else "Unknown"
        else:
            row[feature] = _standardize_text(value) or "Unknown"
    is_land = _is_land_property_type(row["property_type"])
    built_up_area = row["built_up_area_sqft"]
    land_area = row["land_area_sqft"]
    row["valuation_area_sqft"] = land_area if is_land else built_up_area
    row["area_basis"] = "land" if is_land else "built_up"
    row.update(_amenity_features(amenity_value))
    for feature in VISUAL_COLUMNS:
        aliases = ALIASES[feature]
        value = next((values[name] for name in aliases if name in values), np.nan)
        row[feature] = _numeric_value(value)
    return row


def build_property_features(
    property_details: Mapping[str, Any],
    *,
    visual_analysis: Mapping[str, Any] | None = None,
    require_complete_location: bool = False,
) -> pd.DataFrame:
    """Build the exact model input row without altering supplied property facts."""
    details = dict(property_details)
    details.setdefault("sale_year", datetime.now(timezone.utc).year)
    row = _feature_row(details, amenity_value=details.get("amenities"))
    if visual_analysis:
        visual_signals = visual_analysis.get("features", visual_analysis)
        visual_values = {
            "visual_quality": visual_analysis.get(
                "visual_quality",
                visual_analysis.get("quality_score", visual_signals.get("image_quality")),
            ),
        }
        for name, value in visual_values.items():
            row[name] = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]

    if row["property_type"].strip().casefold() in {"", "unknown"}:
        raise ValueError("Select a property type before requesting an estimate.")

    area = row["valuation_area_sqft"]
    if pd.isna(area) or not np.isfinite(area) or area <= 0:
        expected_area = (
            "Land area"
            if _is_land_property_type(row["property_type"])
            else "Built-up area"
        )
        raise ValueError(f"{expected_area} must be a positive number of square feet.")

    numeric_limits = {
        "built_up_area_sqft": (0, None, "Built-up area"),
        "carpet_area_sqft": (0, None, "Carpet area"),
        "land_area_sqft": (0, None, "Land area"),
        "bedrooms": (0, None, "Bedrooms"),
        "bathrooms": (0, None, "Bathrooms"),
        "parking_spaces": (0, None, "Parking spaces"),
        "property_age_years": (0, None, "Property age"),
        "floor_number": (0, None, "Floor number"),
        "total_floors": (0, None, "Total floors"),
        "latitude": (-90, 90, "Latitude"),
        "longitude": (-180, 180, "Longitude"),
        "visual_quality": (0, 100, "Visual quality"),
    }
    for field, (minimum, maximum, label) in numeric_limits.items():
        raw_value = details.get(field)
        if field == "visual_quality" and visual_analysis:
            raw_value = row[field]
        if not _present(raw_value):
            continue
        value = row[field]
        if pd.isna(value) or not np.isfinite(value):
            raise ValueError(f"{label} must be a finite number.")
        if value < minimum or (maximum is not None and value > maximum):
            raise ValueError(f"{label} is outside the valid range.")

    built_up_area = row["built_up_area_sqft"]
    carpet_area = row["carpet_area_sqft"]
    if pd.notna(carpet_area) and pd.notna(built_up_area) and carpet_area > built_up_area:
        raise ValueError("Carpet area cannot exceed built-up area.")
    total_floors = row["total_floors"]
    floor_number = row["floor_number"]
    if (
        pd.notna(total_floors)
        and total_floors > 0
        and pd.notna(floor_number)
        and floor_number > total_floors
    ):
        raise ValueError("Floor number cannot exceed total floors.")
    latitude = row["latitude"]
    longitude = row["longitude"]
    if pd.isna(latitude) != pd.isna(longitude):
        raise ValueError("Latitude and longitude must be provided together.")
    has_location = (
        row["city"] != "Unknown"
        or row["locality"] != "Unknown"
        or (
            pd.notna(row["latitude"])
            and pd.notna(row["longitude"])
        )
    )
    if not has_location:
        raise ValueError("Enter a city, locality, or valid property coordinates.")
    if require_complete_location:
        _validate_prediction_location(details)
    return pd.DataFrame([row])


def _validate_prediction_location(property_details: Mapping[str, Any]) -> None:
    if _is_land_property_type(property_details.get("property_type")):
        raise ValueError(
            "Residential and agricultural land must use the dedicated land "
            "valuation workflow, not the home-sale model."
        )

    required_location = ("state", "district", "city", "locality")
    missing_location = [
        field
        for field in required_location
        if not _present(property_details.get(field))
    ]
    if missing_location:
        raise ValueError(
            "Provide the property's " + ", ".join(missing_location)
            + " explicitly; valuation will not substitute location defaults."
        )
    required_facts = (
        "built_up_area_sqft",
        "bedrooms",
        "bathrooms",
        "property_age_years",
    )
    missing_facts = [
        field
        for field in required_facts
        if not _present(property_details.get(field))
    ]
    if missing_facts:
        raise ValueError(
            "Provide " + ", ".join(missing_facts)
            + " explicitly; valuation will not substitute default property facts."
        )
    bathrooms = _numeric_value(property_details.get("bathrooms"))
    if not np.isfinite(bathrooms) or bathrooms <= 0:
        raise ValueError("Bathrooms must be a positive number.")


def _prediction_support(
    bundle: Mapping[str, Any],
    details: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    property_type = _standardize_property_type(details.get("property_type"))
    district = _standardize_district(details.get("district"))
    support = bundle.get("training_support", {})
    type_district_key = f"{property_type.casefold()}|{district.casefold()}"
    type_district_count = int(
        support.get("type_district_counts", {}).get(type_district_key, 0)
    )
    type_count = int(
        support.get("property_type_counts", {}).get(property_type, 0)
    )
    district_count = int(
        support.get("district_counts", {}).get(district, 0)
    )
    locality_key = "|".join(
        (
            _standardize_text(details.get("state")).casefold(),
            district.casefold(),
            _standardize_city(details.get("city")).casefold(),
            _standardize_text(details.get("locality")).casefold(),
        )
    )
    locality_count = int(
        support.get("locality_counts", {}).get(locality_key, 0)
    )
    result = {
        "property_type": property_type,
        "district": district,
        "district_records": district_count,
        "property_type_records": type_count,
        "property_type_district_records": type_district_count,
        "locality_records": locality_count,
        "minimum_required_type_district_records": MIN_TYPE_DISTRICT_SUPPORT,
    }
    warnings = []
    if type_district_count < MIN_TYPE_DISTRICT_SUPPORT:
        raise ValueError(
            f"Insufficient approved support for {property_type} in {district}: "
            f"{type_district_count}/{MIN_TYPE_DISTRICT_SUPPORT} matching sales. "
            "Valuation is withheld to avoid unsupported category/district extrapolation."
        )
    if locality_count == 0:
        warnings.append(
            "No approved transaction exists in this exact locality; the estimate "
            "is supported only by same-district, same-property-type sales."
        )
    elif locality_count < MIN_TYPE_DISTRICT_SUPPORT:
        warnings.append(
            f"Limited exact-locality evidence: {locality_count} approved sales; "
            f"{MIN_TYPE_DISTRICT_SUPPORT} are needed for a locality-level comparison."
        )

    categorical_support = support.get("categorical_values", {})
    raw_features = _feature_row(details, amenity_value=details.get("amenities"))
    for feature in CATEGORICAL_FEATURES:
        value = str(raw_features.get(feature, "Unknown"))
        known_values = categorical_support.get(feature, [])
        if value not in known_values and value != "Unknown":
            warnings.append(
                f"{feature.replace('_', ' ').title()} '{value}' was not observed "
                "in training; its one-hot features are all zero."
            )
    numeric_ranges = support.get("numeric_ranges", {})
    area = float(raw_features["valuation_area_sqft"])
    area_range = numeric_ranges.get(property_type, {})
    if area_range:
        lower = float(area_range.get("p01", float("-inf")))
        upper = float(area_range.get("p99", float("inf")))
        if area < lower or area > upper:
            warnings.append(
                f"Area {area:,.0f} sq.ft. is outside the training 1st–99th "
                f"percentile range ({lower:,.0f}–{upper:,.0f}) for {property_type}."
            )
    return result, warnings


def inspect_prediction_inputs(
    bundle: Mapping[str, Any],
    property_details: Mapping[str, Any],
) -> dict[str, Any]:
    """Expose the exact model inputs and transformed vector for diagnosis."""
    incompatibility = _model_bundle_incompatibility(bundle)
    if incompatibility:
        raise ValueError(incompatibility)
    _validate_prediction_location(property_details)
    raw_features = build_property_features(property_details)
    feature_columns = bundle["feature_columns"]
    missing_features = sorted(set(feature_columns).difference(raw_features.columns))
    if missing_features:
        raise ValueError(
            "The prediction builder is missing trained model features: "
            + ", ".join(missing_features)
        )
    model_input = raw_features.loc[:, feature_columns]
    preprocessor = bundle["model"].named_steps["preprocessor"]
    transformed = preprocessor.transform(model_input)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)
    if transformed.ndim != 2 or transformed.shape[0] != 1:
        raise ValueError("The transformed model input has an unexpected shape.")
    if not np.isfinite(transformed).all():
        raise ValueError("The transformed model input contains non-finite values.")
    transformed_names = preprocessor.get_feature_names_out().astype(str)
    if transformed.shape[1] != len(transformed_names):
        raise ValueError(
            "The transformed input width does not match the saved feature names."
        )
    support, support_warnings = _prediction_support(bundle, property_details)
    return {
        "raw_features": raw_features.copy(),
        "model_input": model_input.copy(),
        "transformed_feature_names": transformed_names.tolist(),
        "transformed_values": transformed[0].copy(),
        "support": support,
        "warnings": support_warnings,
    }


def _prepare_training_data(
    data: pd.DataFrame,
    *,
    enforce_minimum: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    if data.empty:
        raise TrainingDataError(
            "No verified property sale records are available. Add at least "
            f"{MIN_TRAINING_RECORDS} labeled INR records to {DATA_PATH.name}."
        )
    data = normalize_sale_columns(data)
    validation = validate_sale_records(data)
    valid_records = validation["_validation_status"].eq("valid")
    invalid_count = int((~valid_records).sum())
    required_provenance = {"sale_date", "source", "verification_reference"}
    missing_provenance = sorted(required_provenance.difference(data.columns))
    if "verified_sale" not in data.columns and "verified" not in data.columns:
        missing_provenance.append("verified_sale")
    if missing_provenance:
        raise TrainingDataError(
            "Training records need sale_date, source, and verified_sale provenance "
            "fields; missing: " + ", ".join(missing_provenance) + "."
        )

    if "price_inr" in data.columns:
        raw_price = data["price_inr"]
    elif "price" in data.columns and "currency" in data.columns:
        raw_price = data["price"]
    else:
        raise TrainingDataError(
            "Training data must include 'price_inr', or 'price' plus an explicit "
            "'currency' column containing INR. Currency is never inferred."
        )

    price = pd.to_numeric(
        raw_price.astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="coerce",
    )
    verified_recent_source = data.apply(
        lambda row: is_verified_recent_inr_sale(row.to_dict()),
        axis=1,
    )
    deduplicated_data, _ = _deduplicate_transaction_records(data)
    retained_ids = set(deduplicated_data.index)
    verified_recent_source &= data.index.isin(retained_ids)
    features = pd.DataFrame(
        [
            _feature_row(
                row.to_dict(),
                amenity_value=row.get("amenities"),
            )
            for _, row in data.iterrows()
        ],
        index=data.index,
    )
    valid_area = pd.to_numeric(
        features["valuation_area_sqft"], errors="coerce"
    ).gt(0)
    valid_area &= _valid_optional_numeric(
        _column(data, ALIASES["built_up_area_sqft"]),
        minimum=0,
    )
    valid_area &= _valid_optional_numeric(
        _column(data, ALIASES["land_area_sqft"]),
        minimum=0,
    )
    valid_property_type = features["property_type"].ne("Unknown")
    has_location = (
        features["city"].ne("Unknown")
        | features["locality"].ne("Unknown")
        | (
            pd.to_numeric(features["latitude"], errors="coerce").between(-90, 90)
            & pd.to_numeric(features["longitude"], errors="coerce").between(-180, 180)
        )
    )
    valid_price = price.notna() & np.isfinite(price) & price.gt(0)
    valid_optional_fields = pd.Series(True, index=data.index)
    optional_numeric_limits = {
        "carpet_area_sqft": (0, None),
        "bedrooms": (0, None),
        "bathrooms": (0, None),
        "property_age_years": (0, None),
        "floor_number": (0, None),
        "total_floors": (0, None),
        "parking_spaces": (0, None),
        "land_area_sqft": (0, None),
        "latitude": (-90, 90),
        "longitude": (-180, 180),
    }
    for column, (minimum, maximum) in optional_numeric_limits.items():
        raw_column = _column(data, ALIASES.get(column, (column,)))
        valid_optional_fields &= _valid_optional_numeric(
            raw_column,
            minimum=minimum,
            maximum=maximum,
        )
    latitude_values = _column(data, ALIASES["latitude"])
    longitude_values = _column(data, ALIASES["longitude"])
    has_latitude = latitude_values.notna() & latitude_values.astype(str).str.strip().ne("")
    has_longitude = longitude_values.notna() & longitude_values.astype(str).str.strip().ne("")
    valid_optional_fields &= has_latitude.eq(has_longitude)

    valid_rows = (
        valid_area
        & valid_property_type
        & has_location
        & valid_price
        & verified_recent_source
        & valid_optional_fields
        & valid_records
    )
    features = features.loc[valid_rows].reset_index(drop=True)
    target = price.loc[valid_rows].reset_index(drop=True)
    clean_source = data.loc[valid_rows].reset_index(drop=True)

    visual_features = [
        name
        for name in VISUAL_COLUMNS
        if pd.to_numeric(features[name], errors="coerce").notna().any()
    ]
    feature_columns = [
        name
        for name in BASE_FEATURE_COLUMNS
        if (
            name in CATEGORICAL_FEATURES
            or name in AMENITY_FEATURES
            or pd.to_numeric(features[name], errors="coerce").notna().any()
        )
    ] + visual_features
    features = features[feature_columns].replace([np.inf, -np.inf], np.nan)

    if enforce_minimum and len(features) < MIN_TRAINING_RECORDS:
        raise TrainingDataError(
            f"Only {len(features)} valid INR property records remain after "
            f"validation; at least {MIN_TRAINING_RECORDS} are required. "
            f"{invalid_count} unverified, invalid, outdated, or duplicate rows "
            "were excluded."
        )
    return features, target, clean_source


def summarize_sale_dataset(data: pd.DataFrame) -> dict[str, Any]:
    """Report unique valid sales and excluded rows without training a model."""
    total_records = int(len(data))
    validated = validate_sale_records(data)
    statuses = validated.get(
        "_validation_status",
        pd.Series(dtype=str),
    )
    valid_records = int(statuses.eq("valid").sum())
    duplicate_records = int(
        statuses.isin({"duplicate", "conflicting_transaction_id"}).sum()
    )
    outdated_records = int(statuses.eq("outdated").sum())
    unverified_records = int(statuses.eq("pending_verification").sum())
    invalid_records = int(statuses.eq("invalid").sum())
    normalized = normalize_sale_columns(data)
    currency = normalized.get("currency", pd.Series(index=normalized.index, dtype=str))
    summary: dict[str, Any] = {
        "total_records": total_records,
        "valid_records": valid_records,
        "invalid_records": invalid_records,
        "duplicate_records": duplicate_records,
        "outdated_records": outdated_records,
        "unverified_records": unverified_records,
        "inr_records": int(
            currency.astype(str).str.strip().str.upper().eq("INR").sum()
        ),
        "required_records": MIN_TRAINING_RECORDS,
        "ready": valid_records >= MIN_TRAINING_RECORDS,
        "status": (
            "Ready for model training"
            if valid_records >= MIN_TRAINING_RECORDS
            else "No verified sale records available"
            if total_records == 0
            else "Insufficient verified records"
        ),
        "reason": (
            ""
            if valid_records >= MIN_TRAINING_RECORDS
            else (
                f"Upload at least {MIN_TRAINING_RECORDS - valid_records} more "
                "recent, verified INR sale records. "
                f"{unverified_records} pending verification, "
                f"{outdated_records} outdated, {duplicate_records} duplicate, "
                f"and {invalid_records} invalid record(s) are excluded."
            )
        ),
    }
    return summary


def _preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    numeric = [
        name
        for name in feature_columns
        if name in NUMERIC_FEATURES + AMENITY_FEATURES + VISUAL_COLUMNS
    ]
    categorical = [name for name in CATEGORICAL_FEATURES if name in feature_columns]
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                SimpleImputer(strategy="median", keep_empty_features=True),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def _candidate_models() -> dict[str, Any]:
    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.04,
            max_depth=3,
            loss="huber",
            random_state=42,
        ),
        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            n_jobs=2,
            random_state=42,
        ),
    }


def _dataset_fingerprint(features: pd.DataFrame, target: pd.Series) -> str:
    frame = features.copy()
    frame["price_inr"] = target
    payload = frame.to_json(orient="split", date_format="iso", default_handler=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _model_bundle_incompatibility(
    bundle: Any,
    *,
    features: pd.DataFrame | None = None,
    target: pd.Series | None = None,
) -> str | None:
    """Return why a saved artifact cannot serve the verified INR estimator."""
    if not isinstance(bundle, Mapping):
        return "A compatible verified INR valuation model is required."
    if bundle.get("currency") != "INR":
        return "The saved model is not tagged as an INR sale-price model."
    if bundle.get("dataset_kind") == "synthetic_demonstration_only":
        return "Synthetic demonstration models cannot serve verified valuations."
    if bundle.get("feature_schema_version") != MODEL_FEATURE_SCHEMA_VERSION:
        return "The saved model uses an incompatible property-feature schema."
    feature_columns = bundle.get("feature_columns")
    allowed_order = list(BASE_FEATURE_COLUMNS + VISUAL_COLUMNS)
    if (
        not isinstance(feature_columns, list)
        or feature_columns != [name for name in allowed_order if name in feature_columns]
        or not {"valuation_area_sqft", "property_type", "city", "locality"}.issubset(
            feature_columns
        )
    ):
        return "The saved model has an incompatible feature order or feature set."
    if not isinstance(bundle.get("model"), Pipeline):
        return "The saved model is missing its preprocessing and regression pipeline."
    if not {"preprocessor", "regressor"}.issubset(
        bundle["model"].named_steps
    ):
        return "The saved model pipeline is missing required prediction steps."
    if not isinstance(bundle.get("training_support"), Mapping):
        return "The saved model is missing required category/location support metadata."
    if not isinstance(bundle.get("quality_checks"), Mapping) or (
        bundle["quality_checks"].get("status") != "passed"
    ):
        return "The saved model has not passed the production quality requirements."
    try:
        training_rows = int(bundle.get("training_rows", 0))
    except (TypeError, ValueError, OverflowError):
        training_rows = 0
    if training_rows < MIN_TRAINING_RECORDS:
        return (
            "The saved model was trained on fewer than "
            f"{MIN_TRAINING_RECORDS} verified sale records."
        )
    fingerprint = bundle.get("dataset_fingerprint")
    if not isinstance(fingerprint, str) or not re.fullmatch(
        r"[0-9a-f]{64}", fingerprint
    ):
        return "The saved model is missing a valid verified-dataset fingerprint."

    if features is not None and target is not None:
        expected_fingerprint = _dataset_fingerprint(features, target)
        if (
            feature_columns != list(features.columns)
            or training_rows != len(features)
            or fingerprint != expected_fingerprint
        ):
            return (
                "The saved model does not match the currently approved "
                "verified-sale dataset."
            )
    return None


def assess_valuation_readiness(
    data: pd.DataFrame,
    model_bundle: Mapping[str, Any] | None = None,
    *,
    model_error: str | None = None,
    pending_records: int = 0,
) -> dict[str, Any]:
    """Apply the same verified-data and model checks to UI and prediction paths."""
    dataset = summarize_sale_dataset(data)
    dataset_ready = bool(dataset["ready"])
    model_ready = False
    compatibility_error = ""

    if dataset_ready and model_bundle is not None:
        try:
            features, target, _ = _prepare_training_data(data)
        except TrainingDataError as error:
            compatibility_error = str(error)
        else:
            compatibility_error = (
                _model_bundle_incompatibility(
                    model_bundle,
                    features=features,
                    target=target,
                )
                or ""
            )
            model_ready = not compatibility_error

    if not dataset_ready:
        remaining = max(0, MIN_TRAINING_RECORDS - dataset["valid_records"])
        reason = (
            f"{dataset['valid_records']} approved, valid recent INR sale records "
            f"are available; {remaining} more are required."
        )
        if pending_records:
            reason += (
                f" {pending_records} transaction(s) await administrator review "
                "and do not count toward readiness."
            )
        if dataset["invalid_records"] or dataset["duplicate_records"] or dataset["outdated_records"]:
            reason += (
                f" Excluded: {dataset['invalid_records']} invalid, "
                f"{dataset['duplicate_records']} duplicate, and "
                f"{dataset['outdated_records']} outdated record(s)."
            )
    elif model_bundle is None:
        reason = model_error or "No compatible verified INR valuation model is available."
    elif not model_ready:
        reason = compatibility_error or model_error or (
            "The saved model is not compatible with the approved INR sale dataset."
        )
    else:
        reason = ""

    return {
        **dataset,
        "dataset_ready": dataset_ready,
        "model_ready": model_ready,
        "available": dataset_ready and model_ready,
        "pending_records": max(0, int(pending_records)),
        "reason": reason,
    }


def _location_benchmarks(features: pd.DataFrame, target: pd.Series) -> dict[str, dict[str, float]]:
    rows = features[
        ["state", "district", "taluk", "city", "locality", "valuation_area_sqft"]
    ].copy()
    rows["price_per_sqft"] = target.to_numpy() / rows["valuation_area_sqft"]
    benchmarks: dict[str, dict[str, float]] = {}
    for level in ("locality", "taluk", "district", "city"):
        if level == "locality":
            group_fields = ["state", "district", "city", "locality"]
            key_fields = ("state", "district", "city", "locality")
        elif level == "taluk":
            group_fields = ["state", "district", "taluk"]
            key_fields = ("state", "district", "taluk")
        else:
            group_fields = ["state", level]
            key_fields = ("state", level)
        filtered = rows.loc[rows[level].ne("Unknown")]
        for values, group in filtered.groupby(group_fields, dropna=False):
            values = values if isinstance(values, tuple) else (values,)
            key = "|".join(f"{field}={str(value).casefold()}" for field, value in zip(key_fields, values))
            benchmarks[key] = {
                "median_price_per_sqft": float(group["price_per_sqft"].median()),
                "records": int(len(group)),
            }
    for city, group in rows.loc[rows["city"].ne("Unknown")].groupby("city"):
        benchmarks[str(city)] = {
            "median_price_per_sqft": float(group["price_per_sqft"].median()),
            "records": int(len(group)),
        }
    return benchmarks


def _regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float | None]:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    metrics: dict[str, float | None] = {
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "rmse": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "mape": float(mean_absolute_percentage_error(actual_values, predicted_values) * 100),
        "r2": (
            float(r2_score(actual_values, predicted_values))
            if len(actual_values) >= 2
            else None
        ),
    }
    return metrics


def _segment_metrics(
    actual: pd.Series,
    predicted: np.ndarray,
    segments: pd.Series,
) -> dict[str, dict[str, float | int | None]]:
    frame = pd.DataFrame(
        {
            "actual": np.asarray(actual, dtype=float),
            "predicted": np.asarray(predicted, dtype=float),
            "segment": segments.astype(str).to_numpy(),
        }
    )
    result: dict[str, dict[str, float | int | None]] = {}
    for segment, group in frame.groupby("segment", dropna=False):
        metrics = _regression_metrics(group["actual"], group["predicted"])
        result[str(segment)] = {
            "records": int(len(group)),
            **metrics,
        }
    return result


def _training_support(
    features: pd.DataFrame,
    source: pd.DataFrame,
    target: pd.Series,
) -> dict[str, Any]:
    typed = features[["property_type", "district", "state", "city", "locality"]].copy()
    typed["price_inr"] = target.to_numpy(dtype=float)
    typed["valuation_area_sqft"] = features["valuation_area_sqft"].to_numpy(dtype=float)
    typed["price_per_sqft"] = typed["price_inr"] / typed["valuation_area_sqft"]
    typed["property_type"] = typed["property_type"].map(_standardize_property_type)
    typed["district"] = typed["district"].map(_standardize_district)
    typed["state"] = typed["state"].map(_standardize_text)
    typed["city"] = typed["city"].map(_standardize_city)
    typed["locality"] = typed["locality"].map(_standardize_text)

    type_district_counts = {}
    grouped = typed.groupby(["property_type", "district"], dropna=False).size()
    for (property_type, district), count in grouped.items():
        type_district_counts[
            f"{str(property_type).casefold()}|{str(district).casefold()}"
        ] = int(count)
    locality_counts = {}
    grouped = typed.groupby(["state", "district", "city", "locality"], dropna=False).size()
    for (state, district, city, locality), count in grouped.items():
        key = "|".join(
            str(value).casefold()
            for value in (state, district, city, locality)
        )
        locality_counts[key] = int(count)
    numeric_ranges = {}
    for property_type, group in typed.groupby("property_type"):
        numeric_ranges[str(property_type)] = {
            "p01": float(group["valuation_area_sqft"].quantile(0.01)),
            "p99": float(group["valuation_area_sqft"].quantile(0.99)),
            "sale_price_p01": float(group["price_inr"].quantile(0.01)),
            "sale_price_p99": float(group["price_inr"].quantile(0.99)),
            "price_per_sqft_p01": float(group["price_per_sqft"].quantile(0.01)),
            "price_per_sqft_p99": float(group["price_per_sqft"].quantile(0.99)),
        }
    categorical_values = {}
    for feature in CATEGORICAL_FEATURES:
        categorical_values[feature] = sorted(
            set(features[feature].dropna().astype(str).tolist())
        )
    return {
        "property_type_counts": {
            str(key): int(value)
            for key, value in typed["property_type"].value_counts().items()
        },
        "district_counts": {
            str(key): int(value)
            for key, value in typed["district"].value_counts().items()
        },
        "type_district_counts": type_district_counts,
        "locality_counts": locality_counts,
        "numeric_ranges": numeric_ranges,
        "categorical_values": categorical_values,
        "source_rows": int(len(source)),
    }


def _model_quality_failures(
    actual: pd.Series,
    predicted: np.ndarray,
    baseline_mae: float,
    metrics: Mapping[str, float | None],
) -> list[str]:
    failures = []
    mae = float(metrics["mae"])
    mape = float(metrics["mape"])
    r2 = metrics["r2"]
    actual_values = np.asarray(actual, dtype=float)
    prediction_spread_ratio = (
        float(np.std(predicted) / np.std(actual_values))
        if np.std(actual_values) > 0
        else 1.0
    )
    normalized_mae_pct = (
        mae / float(np.median(np.abs(actual_values))) * 100
        if np.median(np.abs(actual_values)) > 0
        else float("inf")
    )
    if mape > MAX_HOLDOUT_MAPE_PERCENT:
        failures.append(
            f"holdout MAPE {mape:.1f}% exceeds the {MAX_HOLDOUT_MAPE_PERCENT:.0f}% limit"
        )
    if normalized_mae_pct > MAX_HOLDOUT_NORMALIZED_MAE_PERCENT:
        failures.append(
            f"normalized holdout MAE {normalized_mae_pct:.1f}% exceeds the "
            f"{MAX_HOLDOUT_NORMALIZED_MAE_PERCENT:.0f}% limit"
        )
    if r2 is not None and float(r2) < MIN_HOLDOUT_R2:
        failures.append(
            f"holdout R² {float(r2):.3f} is below the {MIN_HOLDOUT_R2:.2f} limit"
        )
    if mae >= baseline_mae:
        failures.append(
            "the model does not outperform a median-price baseline on the time holdout"
        )
    if (
        np.std(actual_values) > 0
        and prediction_spread_ratio < MIN_PREDICTION_SPREAD_RATIO
    ):
        failures.append(
            "holdout predictions have near-zero spread relative to observed sale prices"
        )
    return failures


def _feature_importance(pipeline: Pipeline) -> list[dict[str, float | str]]:
    estimator = pipeline.named_steps["regressor"]
    if not hasattr(estimator, "feature_importances_"):
        return []
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = np.asarray(estimator.feature_importances_, dtype=float)
    ranked = sorted(
        zip(names.astype(str), importances),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {"feature": name, "importance": float(value)}
        for name, value in ranked[:15]
    ]


def train_model(
    data: pd.DataFrame,
    model_path: str | os.PathLike[str] = MODEL_PATH,
) -> dict[str, Any]:
    """Compare regressors with district-grouped CV and a chronological holdout."""
    features, target, source = _prepare_training_data(data)
    feature_columns = list(features.columns)
    transaction_dates = pd.to_datetime(
        source["sale_date"], errors="coerce", utc=True
    )
    if transaction_dates.isna().any() or transaction_dates.nunique() < 2:
        raise TrainingDataError(
            "At least two distinct valid transaction dates are required for an "
            "honest time-based model evaluation."
        )
    ordered_positions = transaction_dates.sort_values(kind="stable").index
    split_position = max(1, min(len(features) - 1, int(len(features) * 0.8)))
    cutoff_date = transaction_dates.loc[ordered_positions[split_position]]
    train_mask = transaction_dates < cutoff_date
    test_mask = ~train_mask
    if train_mask.sum() < 2 or test_mask.sum() < 2:
        ordered_dates = transaction_dates.loc[ordered_positions]
        cutoff_date = ordered_dates.iloc[split_position]
        train_mask = transaction_dates < cutoff_date
        test_mask = ~train_mask
    if train_mask.sum() < 2 or test_mask.sum() < 2:
        raise TrainingDataError(
            "The transaction dates cannot form a useful chronological holdout; "
            "provide enough records across multiple dates."
        )

    x_train = features.loc[train_mask].reset_index(drop=True)
    x_test = features.loc[test_mask].reset_index(drop=True)
    y_train = target.loc[train_mask].reset_index(drop=True)
    y_test = target.loc[test_mask].reset_index(drop=True)
    train_source = source.loc[train_mask].reset_index(drop=True)
    test_source = source.loc[test_mask].reset_index(drop=True)

    district_groups = train_source.get(
        "district", pd.Series("Unknown", index=train_source.index)
    ).fillna("Unknown").astype(str)
    unique_districts = int(district_groups.nunique())
    group_splits = min(5, unique_districts, len(x_train) // 2)
    if group_splits >= 2:
        validation_method = "district_grouped"
        folds: Any = GroupKFold(n_splits=group_splits)
        fit_groups: pd.Series | None = district_groups
    else:
        validation_method = "time_ordered"
        validation_splits = min(5, len(x_train) // 5)
        if validation_splits < 2:
            raise TrainingDataError(
                "Not enough pre-holdout records to perform geographic/time validation."
            )
        train_order = pd.to_datetime(
            train_source["sale_date"], errors="coerce", utc=True
        ).sort_values(kind="stable").index
        x_train = x_train.loc[train_order].reset_index(drop=True)
        y_train = y_train.loc[train_order].reset_index(drop=True)
        train_source = train_source.loc[train_order].reset_index(drop=True)
        folds = TimeSeriesSplit(n_splits=validation_splits)
        fit_groups = None

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "mape": "neg_mean_absolute_percentage_error",
        "r2": "r2",
    }
    comparisons: dict[str, dict[str, float]] = {}
    best_name = ""
    best_mae = float("inf")
    best_pipeline: Pipeline | None = None

    for name, estimator in _candidate_models().items():
        pipeline = Pipeline(
            [
                ("preprocessor", _preprocessor(feature_columns)),
                ("regressor", estimator),
            ]
        )
        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=folds,
            scoring=scoring,
            groups=fit_groups,
            n_jobs=1,
            error_score="raise",
        )
        cv_mae = float(-scores["test_mae"].mean())
        comparisons[name] = {
            "cv_mae": cv_mae,
            "cv_rmse": float(-scores["test_rmse"].mean()),
            "cv_mape_pct": float(-scores["test_mape"].mean() * 100),
            "cv_r2": float(scores["test_r2"].mean()),
        }
        if not np.isfinite(list(comparisons[name].values())).all():
            raise RuntimeError(
                f"{name} produced non-finite cross-validation metrics; "
                "the dataset is not suitable for validated training."
            )
        if cv_mae < best_mae:
            best_name = name
            best_mae = cv_mae
            best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError("No valuation model completed cross-validation.")

    evaluation_pipeline = Pipeline(
        [
            ("preprocessor", _preprocessor(feature_columns)),
            ("regressor", _candidate_models()[best_name]),
        ]
    )
    evaluation_pipeline.fit(x_train, y_train)
    predictions = np.asarray(evaluation_pipeline.predict(x_test), dtype=float)
    if not np.isfinite(predictions).all():
        raise RuntimeError("The selected model produced non-finite holdout predictions.")
    holdout_metrics = _regression_metrics(y_test, predictions)
    if not np.isfinite(
        [
            holdout_metrics["mae"],
            holdout_metrics["rmse"],
            holdout_metrics["mape"],
        ]
    ).all():
        raise RuntimeError(
            "The selected model produced non-finite holdout metrics; "
            "no model was saved."
        )
    median_baseline = float(y_train.median())
    baseline_mae = float(
        mean_absolute_error(
            y_test,
            np.full(len(y_test), median_baseline, dtype=float),
        )
    )
    quality_failures = _model_quality_failures(
        y_test,
        predictions,
        baseline_mae,
        holdout_metrics,
    )
    if quality_failures:
        raise TrainingDataError(
            "The selected model failed production quality requirements: "
            + "; ".join(quality_failures)
            + ". No model artifact was saved."
        )
    best_pipeline.fit(features, target)
    absolute_errors = np.abs(y_test.to_numpy(dtype=float) - predictions)
    district_metrics = _segment_metrics(
        y_test,
        predictions,
        test_source.get("district", pd.Series("Unknown", index=test_source.index)),
    )
    category_metrics = _segment_metrics(
        y_test,
        predictions,
        test_source["property_type"],
    )
    geographic_validation = {
        "method": validation_method,
        "folds": int(group_splits if validation_method == "district_grouped" else validation_splits),
        "district_groups": unique_districts,
        **comparisons[best_name],
    }
    time_validation = {
        "method": "latest_transaction_dates_holdout",
        "cutoff_date": cutoff_date.date().isoformat(),
        "training_records": int(train_mask.sum()),
        "holdout_records": int(test_mask.sum()),
        **holdout_metrics,
    }
    holdout_prediction_spread_ratio = (
        float(np.std(predictions) / np.std(y_test.to_numpy(dtype=float)))
        if np.std(y_test.to_numpy(dtype=float)) > 0
        else 1.0
    )
    normalized_holdout_mae_pct = (
        float(holdout_metrics["mae"])
        / float(np.median(np.abs(y_test.to_numpy(dtype=float))))
        * 100
    )
    bundle = {
        "model": best_pipeline,
        "feature_columns": feature_columns,
        "feature_schema_version": MODEL_FEATURE_SCHEMA_VERSION,
        "model_version": f"production-v{MODEL_FEATURE_SCHEMA_VERSION}",
        "scikit_learn_version": sklearn.__version__,
        "currency": "INR",
        "model_name": best_name,
        "training_rows": int(len(features)),
        "dataset_fingerprint": _dataset_fingerprint(features, target),
        "comparisons": comparisons,
        "mae": float(holdout_metrics["mae"]),
        "rmse": float(holdout_metrics["rmse"]),
        "mape_pct": float(holdout_metrics["mape"]),
        "r2": holdout_metrics["r2"],
        "geographic_validation": geographic_validation,
        "time_validation": time_validation,
        "quality_checks": {
            "status": "passed",
            "median_baseline_mae": baseline_mae,
            "normalized_holdout_mae_pct": normalized_holdout_mae_pct,
            "prediction_spread_ratio": holdout_prediction_spread_ratio,
            "requirements": {
                "maximum_holdout_mape_pct": MAX_HOLDOUT_MAPE_PERCENT,
                "maximum_normalized_holdout_mae_pct": MAX_HOLDOUT_NORMALIZED_MAE_PERCENT,
                "minimum_holdout_r2": MIN_HOLDOUT_R2,
                "must_beat_median_baseline": True,
                "minimum_prediction_spread_ratio": MIN_PREDICTION_SPREAD_RATIO,
            },
        },
        "district_metrics": district_metrics,
        "property_type_metrics": category_metrics,
        "training_support": _training_support(features, source, target),
        "interval_error": float(np.quantile(absolute_errors, 0.9, method="higher")),
        "location_benchmarks": _location_benchmarks(features, target),
        "feature_importance": _feature_importance(best_pipeline),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_rows": int(len(source)),
    }
    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(bundle, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return bundle


def load_or_train_model(
    data: pd.DataFrame,
    model_path: str | os.PathLike[str] = MODEL_PATH,
    *,
    force_retrain: bool = False,
    allow_training: bool = True,
) -> dict[str, Any]:
    """Load a compatible model, optionally training when no valid artifact exists."""
    features, target, _ = _prepare_training_data(data)
    fingerprint = _dataset_fingerprint(features, target)
    path = Path(model_path)
    if path.is_file() and not force_retrain:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                bundle = joblib.load(path)
        except InconsistentVersionWarning:
            bundle = None
        if (
            isinstance(bundle, Mapping)
            and bundle.get("scikit_learn_version") is not None
            and bundle.get("scikit_learn_version") != sklearn.__version__
        ):
            bundle = None
        if isinstance(bundle, Mapping) and not _model_bundle_incompatibility(
            bundle,
            features=features,
            target=target,
        ):
            return bundle
    if not allow_training:
        raise TrainingDataError(
            "No compatible trained model is available. Train a model explicitly "
            "from the administrator dashboard."
        )
    return train_model(data, model_path=path)


def predict_property_value(
    bundle: Mapping[str, Any],
    property_details: Mapping[str, Any],
    *,
    visual_analysis: Mapping[str, Any] | None = None,
    verified_sales: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Return a supported INR estimate and expose evidence/extrapolation warnings."""
    if not isinstance(bundle, Mapping):
        raise ValueError("A compatible verified INR valuation model is required.")
    if verified_sales is not None:
        readiness = assess_valuation_readiness(verified_sales, bundle)
        if not readiness["available"]:
            raise ValueError(readiness["reason"])
    diagnosis = inspect_prediction_inputs(bundle, property_details)
    if visual_analysis:
        features = build_property_features(
            property_details,
            visual_analysis=visual_analysis,
        )
        model_input = features.loc[:, bundle["feature_columns"]]
        transformed = bundle["model"].named_steps["preprocessor"].transform(
            model_input
        )
        transformed = (
            transformed.toarray()
            if hasattr(transformed, "toarray")
            else np.asarray(transformed)
        )
        if not np.isfinite(np.asarray(transformed, dtype=float)).all():
            raise ValueError("The transformed model input contains non-finite values.")
        transformed_feature_count = transformed.shape[1]
    else:
        features = diagnosis["raw_features"]
        model_input = diagnosis["model_input"]
        transformed_feature_count = len(diagnosis["transformed_feature_names"])
    predicted = float(bundle["model"].predict(model_input)[0])
    if not np.isfinite(predicted) or predicted <= 0:
        raise ValueError("The model returned an invalid INR estimate.")
    area = float(features.iloc[0]["valuation_area_sqft"])
    interval = float(bundle["interval_error"])
    support = diagnosis["support"]
    warnings = list(diagnosis["warnings"])
    price_range = (
        bundle.get("training_support", {})
        .get("numeric_ranges", {})
        .get(support["property_type"], {})
    )
    predicted_rate = predicted / area
    rate_lower = price_range.get("price_per_sqft_p01")
    rate_upper = price_range.get("price_per_sqft_p99")
    if rate_lower is not None and rate_upper is not None and not (
        float(rate_lower) <= predicted_rate <= float(rate_upper)
    ):
        warnings.append(
            "The estimate's price per square foot is outside the 1st–99th "
            "percentile observed for this property category; review it against "
            "verified local comparable sales."
        )
    return {
        "predicted_value": predicted,
        "lower_bound": max(0.0, predicted - interval),
        "upper_bound": predicted + interval,
        "interval_error": interval,
        "price_per_sqft": predicted_rate,
        "uncertainty_pct": 100.0 * interval / predicted,
        "warnings": warnings,
        "support": support,
        "model_version": bundle.get("model_version", "unknown"),
        "training_rows": int(bundle.get("training_rows", 0)),
        "transformed_feature_count": transformed_feature_count,
    }


def location_comparison(
    bundle: Mapping[str, Any],
    city: str,
    price_per_sqft: float,
    *,
    state: str = "",
    district: str = "",
    taluk: str = "",
    locality: str = "",
) -> dict[str, float] | None:
    """Use the narrowest location benchmark backed by five approved records."""
    location_parts = {
        "state": _standardize_text(state).casefold(),
        "district": _standardize_district(district).casefold(),
        "taluk": _standardize_text(taluk).casefold(),
        "city": _standardize_city(city).casefold(),
        "locality": _standardize_text(locality).casefold(),
    }
    keys = []
    if all(location_parts[field] for field in ("state", "district", "city", "locality")):
        keys.append(
            "|".join(
                f"{field}={location_parts[field]}"
                for field in ("state", "district", "city", "locality")
            )
        )
    if all(location_parts[field] for field in ("state", "district", "taluk")):
        keys.append(
            "|".join(
                f"{field}={location_parts[field]}"
                for field in ("state", "district", "taluk")
            )
        )
    if all(location_parts[field] for field in ("state", "district")):
        keys.append(f"state={location_parts['state']}|district={location_parts['district']}")
    if all(location_parts[field] for field in ("state", "city")):
        keys.append(f"state={location_parts['state']}|city={location_parts['city']}")
    keys.append(str(city).strip())
    benchmarks = bundle.get("location_benchmarks", {})
    for key in keys:
        benchmark = benchmarks.get(key)
        if not benchmark or benchmark["records"] < 5:
            continue
        median = float(benchmark["median_price_per_sqft"])
        return {
            "median_price_per_sqft": median,
            "records": int(benchmark["records"]),
            "difference_pct": (float(price_per_sqft) / median - 1) * 100,
            "level": key,
        }
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()
    data = pd.read_csv(args.data)
    bundle = (
        train_model(data, args.output)
        if args.force_retrain
        else load_or_train_model(data, args.output)
    )
    print(f"Model: {bundle['model_name']}")
    print(f"Saved model: {args.output}")
    print(f"Validated records: {bundle['training_rows']}")
    print(
        f"Holdout MAE: ₹{bundle['mae']:,.0f} · "
        f"RMSE: ₹{bundle['rmse']:,.0f} · R²: {bundle['r2']:.3f}"
    )
    print("Cross-validation (MAE, RMSE, R²):")
    for name, metrics in bundle["comparisons"].items():
        print(
            f"  {name}: ₹{metrics['cv_mae']:,.0f}, "
            f"₹{metrics['cv_rmse']:,.0f}, {metrics['cv_r2']:.3f}"
        )


if __name__ == "__main__":
    main()
