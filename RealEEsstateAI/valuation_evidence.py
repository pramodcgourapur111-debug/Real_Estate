"""Comparable-sale evidence derived only from administrator-approved records."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
import streamlit as st

from price_model import MIN_TRAINING_RECORDS


def _text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().casefold().split())


@st.cache_data(ttl=60, show_spinner=False)
def comparable_sales(
    approved_sales: pd.DataFrame,
    property_details: Mapping[str, Any],
    *,
    limit: int = 5,
) -> pd.DataFrame:
    """Return closest recent approved transactions, preferring same locality."""
    columns = [
        "Locality",
        "BHK",
        "Carpet Area (sq.ft.)",
        "Area Basis",
        "Sale Date",
        "Verified Price (INR)",
        "Rate (₹/sq.ft.)",
        "City",
        "District",
        "Taluk",
        "Property Type",
        "Age (years)",
        "Latitude",
        "Longitude",
        "Locality Match",
    ]
    if approved_sales.empty:
        return pd.DataFrame(columns=columns)
    rows = approved_sales.copy()
    city_col = "city" if "city" in rows else "property_city"
    locality_col = "locality" if "locality" in rows else "area_name"
    area_col = next(
        (
            name
            for name in (
                "carpet_area_sqft",
                "built_up_area_sqft",
                "land_area_sqft",
                "sqft_living",
            )
            if name in rows
        ),
        None,
    )
    price_col = next(
        (name for name in ("price_inr", "sale_price_inr", "price") if name in rows),
        None,
    )
    if city_col not in rows or locality_col not in rows or not area_col or not price_col:
        return pd.DataFrame(columns=columns)
    rows["_city"] = rows[city_col].map(_text)
    rows["_locality"] = rows[locality_col].map(_text)
    rows["_area"] = pd.to_numeric(rows[area_col], errors="coerce")
    if "carpet_area_sqft" in rows and "built_up_area_sqft" in rows:
        carpet = pd.to_numeric(rows["carpet_area_sqft"], errors="coerce")
        built_up = pd.to_numeric(rows["built_up_area_sqft"], errors="coerce")
        rows["_area"] = carpet.where(carpet.gt(0), built_up)
        rows["_area_basis"] = np.where(carpet.gt(0), "Carpet", "Built-up fallback")
    else:
        rows["_area_basis"] = (
            "Carpet"
            if area_col == "carpet_area_sqft"
            else "Land"
            if area_col == "land_area_sqft"
            else "Built-up"
        )
        rows["_area"] = pd.to_numeric(rows[area_col], errors="coerce")
    if "land_area_sqft" in rows:
        land = pd.to_numeric(rows["land_area_sqft"], errors="coerce")
        is_land = rows.get(
            "property_type", pd.Series(index=rows.index, dtype=object)
        ).map(_text).isin({"residential plot", "agricultural land", "plot / land"})
        rows["_area"] = rows["_area"].where(~is_land, land)
        rows["_area_basis"] = np.where(is_land, "Land", rows["_area_basis"])
    rows["_price"] = pd.to_numeric(rows[price_col], errors="coerce")
    bedroom_values = rows.get(
        "bedrooms",
        rows.get("bhk_configuration", pd.Series(index=rows.index, dtype=object)),
    )
    rows["_bedrooms"] = pd.to_numeric(
        bedroom_values.astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    )
    target_city = _text(property_details.get("city"))
    target_locality = _text(property_details.get("locality"))
    target_district = _text(property_details.get("district"))
    target_taluk = _text(property_details.get("taluk"))
    if target_city:
        rows = rows.loc[rows["_city"].eq(target_city)].copy()
    if target_district and "district" in rows:
        rows = rows.loc[rows["district"].map(_text).eq(target_district)].copy()
    if rows.empty:
        return pd.DataFrame(columns=columns)
    rows["_locality_match"] = rows["_locality"].eq(target_locality)
    rows["_district_match"] = (
        rows["district"].map(_text).eq(target_district)
        if target_district and "district" in rows
        else False
    )
    rows["_taluk_match"] = (
        rows["taluk"].map(_text).eq(target_taluk)
        if target_taluk and "taluk" in rows
        else False
    )
    type_col = "property_type" if "property_type" in rows else None
    target_type = _text(property_details.get("property_type"))
    rows["_type_match"] = (
        rows[type_col].map(_text).eq(target_type)
        if type_col and target_type
        else True
    )
    target_area = float(
        property_details.get("carpet_area_sqft")
        or property_details.get("built_up_area_sqft")
        or property_details.get("land_area_sqft")
        or 0
    )
    target_bedrooms = pd.to_numeric(
        pd.Series([property_details.get("bedrooms")]), errors="coerce"
    ).iloc[0]
    rows = rows.loc[
        rows["_area"].gt(0)
        & rows["_price"].gt(0)
        & np.isfinite(rows["_area"])
        & np.isfinite(rows["_price"])
    ].copy()
    if rows.empty:
        return pd.DataFrame(columns=columns)
    rows["_area_distance"] = (
        (rows["_area"] - target_area).abs() / max(target_area, 1)
        if target_area > 0
        else 1.0
    )
    rows["_bedroom_distance"] = (
        (rows["_bedrooms"] - target_bedrooms).abs().fillna(5)
        if pd.notna(target_bedrooms)
        else 0
    )
    rows["_rank"] = (
        rows["_locality_match"].map({True: 0.0, False: 2.0})
        + rows["_district_match"].map({True: 0.0, False: 1.0})
        + rows["_taluk_match"].map({True: 0.0, False: 0.5})
        + rows["_type_match"].map({True: 0.0, False: 3.0})
        + rows["_area_distance"].clip(upper=2)
        + rows["_bedroom_distance"].clip(upper=5) * 0.2
    )
    date_col = "sale_date" if "sale_date" in rows else "transaction_date"
    date_values = (
        rows[date_col]
        if date_col in rows
        else pd.Series(index=rows.index, dtype=object)
    )
    rows["_date"] = pd.to_datetime(date_values, errors="coerce", utc=True)
    rows = rows.sort_values(
        ["_rank", "_locality_match", "_district_match", "_area_distance", "_date"],
        ascending=[True, False, False, True, False],
        kind="stable",
    ).head(max(1, min(int(limit), 5)))
    type_col = "property_type" if "property_type" in rows else None
    age_col = "property_age_years" if "property_age_years" in rows else "house_age"
    age_values = rows[age_col] if age_col in rows else pd.Series(index=rows.index, dtype=float)
    latitude_values = rows["latitude"] if "latitude" in rows else pd.Series(index=rows.index, dtype=float)
    longitude_values = rows["longitude"] if "longitude" in rows else pd.Series(index=rows.index, dtype=float)
    result = pd.DataFrame(
        {
            "Locality": rows[locality_col].astype(str),
            "BHK": rows["_bedrooms"],
            "Carpet Area (sq.ft.)": rows["_area"],
            "Area Basis": rows["_area_basis"],
            "Sale Date": rows["_date"].dt.strftime("%Y-%m-%d").fillna("Unavailable"),
            "Verified Price (INR)": rows["_price"],
            "Rate (₹/sq.ft.)": rows["_price"] / rows["_area"],
            "City": rows[city_col].astype(str),
            "District": rows["district"].astype(str) if "district" in rows else "",
            "Taluk": rows["taluk"].astype(str) if "taluk" in rows else "",
            "Property Type": rows[type_col].astype(str) if type_col else "",
            "Age (years)": pd.to_numeric(age_values, errors="coerce"),
            "Latitude": pd.to_numeric(latitude_values, errors="coerce"),
            "Longitude": pd.to_numeric(longitude_values, errors="coerce"),
            "Locality Match": rows["_locality_match"].to_numpy(),
        }
    )
    return result[columns].reset_index(drop=True)


def confidence_from_comps(
    comps: pd.DataFrame,
    *,
    locality: str,
    approved_sales: pd.DataFrame | None = None,
    city: str = "",
) -> dict[str, float | int | str]:
    """Combine exact-locality sample density and price-rate dispersion."""
    local_records = pd.DataFrame()
    if approved_sales is not None and not approved_sales.empty:
        city_col = "city" if "city" in approved_sales else "property_city"
        locality_col = "locality" if "locality" in approved_sales else "area_name"
        area_col = next(
            (name for name in ("carpet_area_sqft", "built_up_area_sqft", "sqft_living") if name in approved_sales),
            None,
        )
        price_col = next(
            (name for name in ("price_inr", "sale_price_inr", "price") if name in approved_sales),
            None,
        )
        if city_col in approved_sales and locality_col in approved_sales and area_col and price_col:
            local_records = approved_sales.loc[
                approved_sales[city_col].map(_text).eq(_text(city))
                & approved_sales[locality_col].map(_text).eq(_text(locality))
            ].copy()
            local_records["_area"] = pd.to_numeric(local_records[area_col], errors="coerce")
            if "carpet_area_sqft" in local_records and "built_up_area_sqft" in local_records:
                carpet = pd.to_numeric(local_records["carpet_area_sqft"], errors="coerce")
                built_up = pd.to_numeric(local_records["built_up_area_sqft"], errors="coerce")
                local_records["_area"] = carpet.where(carpet.gt(0), built_up)
            local_records["_price"] = pd.to_numeric(local_records[price_col], errors="coerce")
            rates = (local_records["_price"] / local_records["_area"]).replace(
                [np.inf, -np.inf], np.nan
            ).dropna()
        else:
            rates = pd.Series(dtype=float)
    elif not comps.empty and "Locality Match" in comps:
        local = comps.loc[comps["Locality Match"]]
        rates = pd.to_numeric(local["Rate (₹/sq.ft.)"], errors="coerce").dropna()
    else:
        rates = pd.Series(dtype=float)
    count = int(len(rates))
    if count == 0:
        score = 0.0
        cv = float("nan")
        median_rate = float("nan")
    else:
        mean = float(rates.mean())
        cv = float(rates.std(ddof=0) / mean) if mean > 0 else float("inf")
        median_rate = float(rates.median())
        density = 1.0 - np.exp(-count / 5.0)
        dispersion = 1.0 / (1.0 + max(cv, 0.0))
        score = float(100.0 * density * dispersion)
    label = (
        "Strong local evidence"
        if count >= MIN_TRAINING_RECORDS and score >= 70
        else "Moderate local evidence"
        if count >= 5 and score >= 40
        else "Limited local evidence"
        if count
        else f"No approved comps for {locality or 'this locality'}"
    )
    return {
        "score": round(max(0.0, min(100.0, score)), 1),
        "local_records": count,
        "rate_cv": cv,
        "median_rate_inr_sqft": median_rate,
        "label": label,
    }


def nearby_verified_sales(
    approved_sales: pd.DataFrame,
    *,
    latitude: Any,
    longitude: Any,
    property_type: str,
    area_sqft: Any,
    radius_m: float = 2000,
    limit: int = 3,
) -> pd.DataFrame:
    """Find only approved, georeferenced transactions of matching type and scale."""
    columns = [
        "Property Type",
        "Locality",
        "Sale Date",
        "Area (sq.ft.)",
        "Verified Price (INR)",
        "Distance (m)",
    ]
    try:
        lat, lon, area = float(latitude), float(longitude), float(area_sqft)
    except (TypeError, ValueError, OverflowError):
        return pd.DataFrame(columns=columns)
    if (
        not np.isfinite([lat, lon, area]).all()
        or not -90 <= lat <= 90
        or not -180 <= lon <= 180
        or area <= 0
        or radius_m <= 0
    ):
        return pd.DataFrame(columns=columns)
    if approved_sales.empty:
        return pd.DataFrame(columns=columns)

    land = any(term in property_type.casefold() for term in ("plot", "land", "farm"))
    area_column = "land_area_sqft" if land else "built_up_area_sqft"
    required = {
        "property_type",
        "locality",
        "sale_date",
        "price_inr",
        "latitude",
        "longitude",
        area_column,
    }
    if not required.issubset(approved_sales.columns):
        return pd.DataFrame(columns=columns)

    records = approved_sales.copy()
    type_values = records["property_type"].map(_text)
    target_type = _text(property_type)
    if "agricultural" in target_type or "farm" in target_type:
        type_mask = type_values.str.contains("agricultural|farm", regex=True)
    elif "commercial" in target_type:
        type_mask = type_values.str.contains("commercial", regex=False)
    elif "industrial" in target_type:
        type_mask = type_values.str.contains("industrial", regex=False)
    elif land:
        type_mask = type_values.str.contains("plot|land", regex=True) & ~type_values.str.contains(
            "agricultural|farm|commercial|industrial",
            regex=True,
        )
    elif target_type in {"home", "residential property"}:
        type_mask = type_values.str.contains(
            "apartment|flat|house|villa|residential",
            regex=True,
        ) & ~type_values.str.contains("plot|land", regex=True)
    else:
        normalized_target = target_type.replace("apartment / flat", "apartment")
        type_mask = type_values.eq(normalized_target)

    for column in (area_column, "price_inr", "latitude", "longitude"):
        records[column] = pd.to_numeric(records[column], errors="coerce")
    records = records.loc[
        type_mask
        & records[area_column].between(area * 0.5, area * 2.0)
        & records["price_inr"].gt(0)
        & records["latitude"].between(-90, 90)
        & records["longitude"].between(-180, 180)
    ].copy()
    if records.empty:
        return pd.DataFrame(columns=columns)

    lat1, lon1 = np.radians(lat), np.radians(lon)
    lat2 = np.radians(records["latitude"].to_numpy(dtype=float))
    lon2 = np.radians(records["longitude"].to_numpy(dtype=float))
    lat_delta, lon_delta = lat2 - lat1, lon2 - lon1
    haversine = (
        np.sin(lat_delta / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(lon_delta / 2) ** 2
    )
    records["Distance (m)"] = (
        6_371_000 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    )
    records = records.loc[records["Distance (m)"].between(1, radius_m)]
    if records.empty:
        return pd.DataFrame(columns=columns)
    return (
        records.assign(
            **{
                "Property Type": records["property_type"],
                "Locality": records["locality"],
                "Sale Date": records["sale_date"],
                "Area (sq.ft.)": records[area_column],
                "Verified Price (INR)": records["price_inr"],
            }
        )
        .sort_values(["Distance (m)", "Sale Date"], ascending=[True, False])
        .loc[:, columns]
        .head(max(1, min(int(limit), 10)))
        .reset_index(drop=True)
    )


def render_comps_map(
    comps: pd.DataFrame,
    *,
    target_latitude: float | None = None,
    target_longitude: float | None = None,
) -> None:
    """Render verified coordinates or a clearly marked locality-level pin."""
    import folium
    from streamlit_folium import st_folium

    points = []
    for _, row in comps.iterrows():
        lat, lon = row.get("Latitude"), row.get("Longitude")
        exact = pd.notna(lat) and pd.notna(lon)
        if not exact:
            lat, lon = target_latitude, target_longitude
        if pd.isna(lat) or pd.isna(lon):
            continue
        points.append((float(lat), float(lon), row, exact))
    if target_latitude is not None and target_longitude is not None:
        center = (float(target_latitude), float(target_longitude))
    elif points:
        center = (points[0][0], points[0][1])
    else:
        st.info("No approved comparable coordinates or target pin are available.")
        return
    map_view = folium.Map(location=center, zoom_start=13, control_scale=True)
    folium.Marker(
        center,
        tooltip="Target property (user-selected location)",
        icon=folium.Icon(color="green", icon="home"),
    ).add_to(map_view)
    for lat, lon, row, exact in points:
        location_note = "Transaction coordinates" if exact else "Approximate locality-level pin"
        folium.CircleMarker(
            (lat, lon),
            radius=7,
            color="#10B981",
            fill=True,
            fill_opacity=0.8,
            tooltip=(
                f"{location_note} · {row['Locality']} · "
                f"₹{row['Rate (₹/sq.ft.)']:,.0f}/sq.ft. · "
                f"₹{row['Verified Price (INR)']:,.0f} · "
                f"Age: {row['Age (years)'] if pd.notna(row['Age (years)']) else 'n/a'} years"
            ),
        ).add_to(map_view)
    st_folium(map_view, height=380, use_container_width=True, returned_objects=[])
