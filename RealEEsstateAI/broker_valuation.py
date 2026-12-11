"""Locality-gated broker batch valuations from approved production transactions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from price_model import (
    MIN_TRAINING_RECORDS,
    _is_land_property_type,
    assess_valuation_readiness,
    predict_property_value,
)
from valuation_engine import estimate_land_value

REQUIRED_BATCH_COLUMNS = {
    "state",
    "district",
    "city",
    "locality",
    "property_type",
}


def validate_batch_csv(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        raise ValueError("The uploaded CSV contains no property rows.")
    normalized = data.copy()
    normalized.columns = [
        "_".join(str(column).strip().lower().replace("-", " ").split())
        for column in normalized.columns
    ]
    aliases = {
        "built_up_area": "built_up_area_sqft",
        "area_sqft": "built_up_area_sqft",
        "plot_area": "land_area_sqft",
        "plot_area_sqft": "land_area_sqft",
        "land_area": "land_area_sqft",
        "carpet_area": "carpet_area_sqft",
        "bedrooms_bhk": "bedrooms",
        "age_years": "property_age_years",
        "floor": "floor_number",
        "state_name": "state",
        "district_name": "district",
        "taluka": "taluk",
        "pin_code": "pincode",
    }
    normalized = normalized.rename(columns=aliases)
    if normalized.columns.duplicated().any():
        raise ValueError("CSV contains duplicate columns after standardization.")
    missing = sorted(REQUIRED_BATCH_COLUMNS.difference(normalized.columns))
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    if len(normalized) > 500:
        raise ValueError("Batch upload is limited to 500 rows.")
    return normalized


def _approved_locality_count(sales: pd.DataFrame, city: str, locality: str) -> int:
    if sales.empty or not {"city", "locality"}.issubset(sales.columns):
        return 0
    city_key = " ".join(str(city).strip().casefold().split())
    locality_key = " ".join(str(locality).strip().casefold().split())
    return int(
        (
            sales["city"].astype(str).str.strip().str.casefold().str.replace(r"\s+", " ", regex=True).eq(city_key)
            & sales["locality"].astype(str).str.strip().str.casefold().str.replace(r"\s+", " ", regex=True).eq(locality_key)
        ).sum()
    )


def _validate_property_row(row: pd.Series) -> str | None:
    for column in ("state", "district", "city", "locality", "property_type"):
        value = row.get(column)
        if value is None or pd.isna(value) or not str(value).strip():
            return f"{column} is required."
    land_property = _is_land_property_type(row.get("property_type"))
    area_column = "land_area_sqft" if land_property else "built_up_area_sqft"
    area_label = "land_area_sqft" if land_property else "built_up_area_sqft"
    area = pd.to_numeric(pd.Series([row.get(area_column)]), errors="coerce").iloc[0]
    if pd.isna(area) or not np.isfinite(area) or area <= 0:
        return f"{area_label} must be a positive finite number."
    if not land_property:
        for column in ("bedrooms", "bathrooms", "property_age_years"):
            value = row.get(column)
            if value is None or pd.isna(value) or not str(value).strip():
                return f"{column} is required."
    optional_numeric = (
        "built_up_area_sqft",
        "land_area_sqft",
        "carpet_area_sqft",
        "bedrooms",
        "bathrooms",
        "property_age_years",
        "floor_number",
        "total_floors",
        "latitude",
        "longitude",
    )
    parsed = {}
    for column in optional_numeric:
        value = row.get(column)
        if value is None or pd.isna(value) or not str(value).strip():
            parsed[column] = np.nan
            continue
        number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.isna(number) or not np.isfinite(number):
            return f"{column} must be a finite number."
        parsed[column] = float(number)
    if pd.notna(parsed["carpet_area_sqft"]) and not (
        0 <= parsed["carpet_area_sqft"]
        and (
            land_property
            or parsed["carpet_area_sqft"] <= area
        )
    ):
        return "carpet_area_sqft cannot be negative or exceed built-up area."
    for column in optional_numeric:
        if pd.notna(parsed[column]) and parsed[column] < 0:
            return f"{column} cannot be negative."
    if (
        pd.notna(parsed["floor_number"])
        and pd.notna(parsed["total_floors"])
        and parsed["total_floors"] > 0
        and parsed["floor_number"] > parsed["total_floors"]
    ):
        return "floor_number cannot exceed total_floors."
    if pd.notna(parsed["latitude"]) != pd.notna(parsed["longitude"]):
        return "latitude and longitude must be provided together."
    if pd.notna(parsed["latitude"]) and not -90 <= parsed["latitude"] <= 90:
        return "latitude must be between -90 and 90."
    if pd.notna(parsed["longitude"]) and not -180 <= parsed["longitude"] <= 180:
        return "longitude must be between -180 and 180."
    return None


def _land_comparables(
    sales: pd.DataFrame,
    *,
    city: str,
    locality: str,
    property_type: str,
) -> list[dict[str, float]]:
    if sales.empty or not {"city", "locality", "property_type"}.issubset(sales.columns):
        return []
    city_key = " ".join(city.strip().casefold().split())
    locality_key = " ".join(locality.strip().casefold().split())
    same_location = (
        sales["city"].astype(str).str.strip().str.casefold()
        .str.replace(r"\s+", " ", regex=True).eq(city_key)
        & sales["locality"].astype(str).str.strip().str.casefold()
        .str.replace(r"\s+", " ", regex=True).eq(locality_key)
    )
    same_type = sales["property_type"].map(
        lambda value: _is_land_property_type(value)
        and str(value).strip().casefold() == property_type.strip().casefold()
    )
    area_column = "land_area_sqft" if "land_area_sqft" in sales else "plot_area_sqft"
    price_column = "price_inr" if "price_inr" in sales else "price"
    if area_column not in sales or price_column not in sales:
        return []
    comparables = []
    for _, sale in sales.loc[same_location & same_type].iterrows():
        area = pd.to_numeric(pd.Series([sale.get(area_column)]), errors="coerce").iloc[0]
        price = pd.to_numeric(pd.Series([sale.get(price_column)]), errors="coerce").iloc[0]
        if (
            pd.notna(area)
            and np.isfinite(area)
            and area > 0
            and pd.notna(price)
            and np.isfinite(price)
            and price > 0
        ):
            comparables.append({"area_sqft": float(area), "price": float(price)})
    return comparables


def value_batch(
    uploaded: pd.DataFrame,
    approved_sales: pd.DataFrame,
    model_bundle: dict[str, Any] | None,
) -> pd.DataFrame:
    """Validate and value rows; locality count < 50 never produces an estimate."""
    data = validate_batch_csv(uploaded)
    readiness = assess_valuation_readiness(approved_sales, model_bundle)
    results = []
    for _, row in data.iterrows():
        result = row.to_dict()
        city = str(row.get("city") or "").strip()
        locality = str(row.get("locality") or "").strip()
        count = _approved_locality_count(approved_sales, city, locality)
        result["approved_locality_records"] = count
        result["valuation_status"] = ""
        result["predicted_value_inr"] = np.nan
        result["lower_bound_inr"] = np.nan
        result["upper_bound_inr"] = np.nan
        invalid_reason = _validate_property_row(row)
        if invalid_reason:
            result["valuation_status"] = f"Invalid property input: {invalid_reason}"
            results.append(result)
            continue
        if count < MIN_TRAINING_RECORDS:
            result["valuation_status"] = (
                f"Insufficient approved locality records: {count}/{MIN_TRAINING_RECORDS}; "
                "valuation withheld."
            )
            results.append(result)
            continue
        if not readiness["available"]:
            result["valuation_status"] = readiness["reason"]
            results.append(result)
            continue
        if _is_land_property_type(row.get("property_type")):
            land_valuation = estimate_land_value(
                city=city,
                locality=locality,
                plot_area_sqft=float(row["land_area_sqft"]),
                zoning=str(row.get("zoning_category") or "Residential"),
                comps=_land_comparables(
                    approved_sales,
                    city=city,
                    locality=locality,
                    property_type=str(row["property_type"]),
                ),
            )
            result.update(
                {
                    "valuation_status": "Valuation ready (indicative land rate)",
                    "predicted_value_inr": land_valuation["predicted_value"],
                    "lower_bound_inr": land_valuation["lower_bound"],
                    "upper_bound_inr": land_valuation["upper_bound"],
                }
            )
            results.append(result)
            continue
        property_details = {
            "state": str(row["state"]).strip(),
            "district": str(row["district"]).strip(),
            "taluk": row.get("taluk"),
            "pincode": row.get("pincode"),
            "city": city,
            "locality": locality,
            "property_type": str(row["property_type"]).strip(),
            "built_up_area_sqft": row["built_up_area_sqft"],
            "carpet_area_sqft": row.get("carpet_area_sqft"),
            "bedrooms": row.get("bedrooms"),
            "bathrooms": row.get("bathrooms"),
            "property_age_years": row.get("property_age_years"),
            "floor_number": row.get("floor_number"),
            "total_floors": row.get("total_floors"),
            "amenities": row.get("amenities", ""),
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
        }
        try:
            valuation = predict_property_value(
                model_bundle,
                property_details,
                verified_sales=approved_sales,
            )
        except (TypeError, ValueError, RuntimeError) as error:
            result["valuation_status"] = f"Invalid property input: {error}"
        else:
            result.update(
                {
                    "valuation_status": "Valuation ready",
                    "predicted_value_inr": valuation["predicted_value"],
                    "lower_bound_inr": valuation["lower_bound"],
                    "upper_bound_inr": valuation["upper_bound"],
                }
            )
        results.append(result)
    return pd.DataFrame(results)
