
import logging
import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# Auto-launch via Streamlit CLI if run directly via `python app.py`
if __name__ == "__main__":
    try:
        from streamlit.runtime import exists as _st_runtime_exists
        if not _st_runtime_exists():
            import sys
            from streamlit.web import cli as _stcli
            sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
            sys.exit(_stcli.main())
    except (ImportError, ModuleNotFoundError):
        pass

import streamlit as st
import pandas as pd
import base64
import math
import numpy as np
from datetime import datetime, timezone
from io import BytesIO
from html import escape
from pathlib import Path
import folium
from folium.plugins import HeatMap
import plotly.express as px
import plotly.graph_objects as go
from sklearn.neighbors import NearestNeighbors
from streamlit_folium import st_folium
import streamlit.components.v1 as components
from streamlit_image_coordinates import streamlit_image_coordinates
from PIL import Image, ImageOps
from geopy.distance import geodesic
MODEL_PATH = ""
VISUAL_COLUMNS = []
from valuation_engine import estimate_home_value, estimate_land_value
from valuation_evidence import nearby_verified_sales
import property_dataset
from land_visual_valuation import (
    analyze_land_photos,
)
from train_land_model import (
    LAND_FEATURES,
    LAND_MODEL_PATH,
    explain_land_prediction,
    load_land_model,
    make_synthetic_land_data,
    prepare_land_data,
    train_land_model,
)
from ai_features import generate_property_listing, renovation_cost_range

# GPS and location search
from geopy.geocoders import Nominatim
from proptech_features import (
    calculate_investment_metrics,
    calculate_micro_location_score,
    explain_xgboost_prediction,
    fetch_nearby_amenities,
    geocode_property_address,
    fetch_usd_inr_rate,
    format_indian_rupees,
    generate_valuation_pdf,
    generate_valuation_summary_pdf,
    project_investment_cash_flows,
)
from external_property_service import (
    PropertyListingServiceError,
    fetch_live_property_listings,
    is_configured as live_property_api_is_configured,
)

logger = logging.getLogger(__name__)


def _friendly_valuation_error(error: Exception, *, is_land: bool) -> str:
    message = str(error).casefold()
    if "positive" in message and ("area" in message or "square feet" in message):
        area_label = "plot area" if is_land else "living area"
        return f"Enter a positive {area_label} in square feet and try again."
    if any(term in message for term in ("rate", "locality", "city", "location")):
        return (
            "No supported local rate was found. Check the property city or locality "
            "and try again."
        )
    if "india" in message or "country" in message:
        return "Valuation is currently available for supported locations in India."
    return (
        "We couldn't complete this estimate. Check the property details and try "
        "again."
    )


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Estate | Property Valuation",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown(
    """
    <style>
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"] {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
browser_geolocation = components.declare_component(
    "ai_estate_browser_geolocation",
    path=os.path.join(BASE_DIR, "components", "geolocation"),
)

csv_path = os.path.join(BASE_DIR, "properties.csv")
land_csv_path = os.path.join(BASE_DIR, "sample_land_schema.csv")
model_path = MODEL_PATH
images_folder = os.path.join(BASE_DIR, "images")
background_path = os.path.join(images_folder, "background.jpg")


# ============================================================
# LOAD BACKGROUND IMAGE
# ============================================================

def get_background_image(path):

    if not os.path.isfile(path):
        return None

    with open(path, "rb") as image_file:
        encoded_image = base64.b64encode(
            image_file.read()
        ).decode()

    return f"data:image/jpeg;base64,{encoded_image}"


background_image = get_background_image(background_path)


# ============================================================
# AUTHENTICATION PROTECTION GATEWAY
# ============================================================
from auth_manager import require_authentication, render_user_navbar, render_auth_ui

if not require_authentication(background_image):
    st.stop()

if st.session_state.get("view_home_page", False):
    c_dash, _ = st.columns([1, 4])
    with c_dash:
        if st.button("⬅️ Return to My Dashboard", key="btn_return_from_home", type="primary"):
            st.session_state["view_home_page"] = False
            st.rerun()
    render_auth_ui(background_image, force_render=True)
    st.stop()

if (st.session_state.get("auth_user") or {}).get("role") == "admin":
    from admin_portal_ui import render_admin_portal

    render_admin_portal()
    st.stop()


# ============================================================
# LOAD DATASET
# ============================================================

try:
    source_data = pd.read_csv(csv_path)

except FileNotFoundError:
    st.error(f"Dataset file was not found: {csv_path}")
    st.stop()

except Exception as e:
    st.error(f"Could not load properties.csv: {e}")
    st.stop()


# ============================================================
# LOAD OR TRAIN VALUATION MODEL
# ============================================================

# Valuation now uses valuation_engine.py (INR locality-rate engine); no ML model is required.
model = None
model_bundle = {"interval_error": 0.0}
model_features = ["sqft_living", "bedrooms", "bathrooms", "house_age", "lat", "long"]

data = source_data.copy()
for column in data.columns:
    if column in {"id", "price", "area_name"}:
        continue
    data[column] = pd.to_numeric(data[column], errors="coerce")
if "location_score" not in data:
    if "zip_wealth_rank" in data:
        data["location_score"] = data["zip_wealth_rank"].rank(pct=True) * 10
    else:
        data["location_score"] = 5.0
for column in model_features:
    if column not in data:
        data[column] = 0.0

data[model_features] = data[model_features].replace(
    [float("inf"), -float("inf")],
    pd.NA
)
data = data.dropna(subset=model_features).reset_index(drop=True)
data["_row_key"] = range(len(data))


def load_or_generate_land_dataset(path):
    if os.path.isfile(path):
        land_data = pd.read_csv(path)
        if (
            Path(path).name.casefold() == "sample_land_schema.csv"
            and "coordinate_source" not in land_data.columns
        ):
            land_data["lat"] = np.nan
            land_data["long"] = np.nan
    else:
        land_data = make_synthetic_land_data(rows=80)
        land_data["lat"] = np.nan
        land_data["long"] = np.nan
        land_data.to_csv(path, index=False)

    column_aliases = {
        "topography": "topography_type",
        "far_fsi_ratio": "fsi_far_ratio",
        "corner_plot": "corner_plot_flag",
        "utilities_available": "water_power_utility_access",
        "location_score": "micro_location_score",
        "latitude": "lat",
        "longitude": "long",
    }
    for source, target in column_aliases.items():
        if target not in land_data and source in land_data:
            land_data[target] = land_data[source]

    required_features = set(LAND_FEATURES + ["land_price_per_sqft"])
    missing_columns = sorted(required_features.difference(land_data.columns))
    if missing_columns:
        raise ValueError(
            "Land dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    if "area_name" not in land_data:
        land_data["area_name"] = land_data.get(
            "locality",
            pd.Series("Karnataka", index=land_data.index),
        )
    if "city" not in land_data:
        land_data["city"] = "Karnataka"
    if "land_address" not in land_data:
        land_data["land_address"] = (
            land_data["area_name"].astype(str)
            + ", "
            + land_data["city"].astype(str)
            + ", Karnataka"
        )
    land_data["location_score"] = pd.to_numeric(
        land_data["micro_location_score"],
        errors="coerce",
    ).fillna(5.0)
    for column in (
        "plot_area_sqft",
        "frontage_width_ft",
        "corner_plot_flag",
        "fsi_far_ratio",
        "road_width_ft",
        "distance_to_main_road_m",
        "water_power_utility_access",
        "micro_location_score",
        "land_price_per_sqft",
    ):
        land_data[column] = pd.to_numeric(land_data[column], errors="coerce")
        if land_data[column].isna().any():
            land_data[column] = land_data[column].fillna(
                land_data[column].median()
            )
    land_data["lat"] = pd.to_numeric(land_data["lat"], errors="coerce")
    land_data["long"] = pd.to_numeric(land_data["long"], errors="coerce")
    for column in (
        "topography_type",
        "soil_type",
        "zoning_category",
        "access_road_type",
    ):
        land_data[column] = land_data[column].fillna("Unknown").astype(str)
    land_data = land_data.reset_index(drop=True)
    land_data["_row_key"] = range(len(land_data))
    prepare_land_data(land_data)
    return land_data


if "land_df" not in st.session_state:
    try:
        st.session_state["land_df"] = load_or_generate_land_dataset(land_csv_path)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not load the land dataset: {error}")
        st.stop()

land_df = st.session_state["land_df"]
nearby_listing_request = st.query_params.get("nearby_listing")
if nearby_listing_request:
    try:
        requested_type, requested_row = nearby_listing_request.split("-", maxsplit=1)
        requested_row = int(requested_row)
        if requested_type == "land" and 0 <= requested_row < len(land_df):
            st.session_state["asset_type"] = "Land"
            st.session_state["_requested_nearby_listing"] = (
                "Land",
                requested_row,
            )
        elif requested_type == "home" and 0 <= requested_row < len(data):
            st.session_state["asset_type"] = "Home"
            st.session_state["_requested_nearby_listing"] = (
                "Home",
                requested_row,
            )
        st.query_params.pop("nearby_listing", None)
    except (TypeError, ValueError):
        st.query_params.pop("nearby_listing", None)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_nearby_amenities(latitude, longitude):
    return fetch_nearby_amenities(
        round(float(latitude), 5),
        round(float(longitude), 5),
    )


@st.cache_data(ttl=3600, show_spinner=False)
def cached_live_property_listings(
    latitude,
    longitude,
    city,
    radius_km,
    search_type,
):
    return fetch_live_property_listings(
        latitude=float(latitude),
        longitude=float(longitude),
        city=str(city),
        radius_km=float(radius_km),
        search_type=str(search_type),
    )


@st.cache_data(ttl=3600, show_spinner=False)
def cached_usd_inr_rate():
    return fetch_usd_inr_rate()


@st.cache_data(max_entries=128, show_spinner=False)
def cached_photo_quality(image_content):
    from vision_module import assess_photo_quality

    return assess_photo_quality(image_content)


def render_photo_quality_badge(image_content):
    try:
        rating = cached_photo_quality(image_content)
    except Exception as error:
        st.caption("Visual quality rating unavailable")
        return

    stars = rating["stars"]
    st.caption(
        f"Visual quality: {'★' * stars}{'☆' * (5 - stars)} "
        f"({rating['quality_score']:.0f}/100) · "
        "photo clarity and lighting, not property condition"
    )


def update_micro_location_score(coordinates):
    if not coordinates:
        st.session_state["micro_location_lookup"] = None
        st.session_state["micro_location_status"] = "unavailable"
        st.warning(
            "Nearby amenity information is unavailable because this location "
            "has no valid coordinates. You can still estimate the plot value."
        )
        return False
    try:
        nearby_results = cached_nearby_amenities(*coordinates)
        calculated_score = calculate_micro_location_score(nearby_results)
    except (RuntimeError, ValueError) as error:
        st.session_state["micro_location_lookup"] = None
        st.session_state["micro_location_status"] = "unavailable"
        st.session_state["micro_location_error"] = str(error)
        st.warning(
            "Live nearby amenity information is unavailable; the micro-location "
            "score is not applied. Land valuation can continue using the selected "
            "location and available rate table."
        )
        return False

    st.session_state.micro_location_lookup = {
        "coordinates": coordinates,
        "score": calculated_score,
        "results": nearby_results,
    }
    st.session_state["micro_location_status"] = "available"
    st.session_state.pop("micro_location_error", None)
    st.session_state.location_score_input = int(round(calculated_score))
    st.session_state["_location_score_coordinates"] = coordinates
    return True


def format_home_property_option(row_key):
    row = data.iloc[int(row_key)]
    dataset_id = row.get("id")
    area_name = row.get("area_name")
    label = f"Record {int(row_key) + 1}"
    if pd.notna(dataset_id):
        label = f"{label} • {normalize_property_id(dataset_id)}"
    if pd.notna(area_name) and str(area_name).strip():
        label = f"{label} • {area_name}"
    return label


def select_nearby_listing(asset_type, row_key):
    st.session_state.pop("_selected_live_listing", None)
    if asset_type == "Land":
        land_row = land_df.iloc[int(row_key)]
        st.session_state["asset_type"] = "Land"
        st.session_state["land_property_record"] = (
            f"Record {int(row_key) + 1} • "
            f"{land_row['area_name']}, {land_row['city']}"
        )
    else:
        st.session_state["asset_type"] = "Home"
        if data.empty:
            st.session_state["home_property_record"] = "Manual property entry"
        else:
            st.session_state["home_property_record"] = format_home_property_option(
                int(row_key)
            )


def clear_live_listing_selection():
    st.session_state.pop("_selected_live_listing", None)
    if st.session_state.get("asset_type") == "Home":
        selected_record = st.session_state.get("home_property_record")
        matching_rows = [
            row_key
            for row_key in data["_row_key"]
            if format_home_property_option(row_key) == selected_record
        ]
        if matching_rows:
            selected = data.iloc[int(matching_rows[0])]
            st.session_state["home_area_input"] = float(selected["sqft_living"])
            st.session_state["home_bedrooms_input"] = int(
                round(float(selected["bedrooms"]))
            )
            st.session_state["home_bathrooms_input"] = float(
                selected["bathrooms"]
            )
            st.session_state["home_age_input"] = int(
                round(float(selected["house_age"]))
            )


def select_live_listing(listing):
    st.session_state["_selected_live_listing"] = dict(listing)
    st.session_state["asset_type"] = "Home"
    st.session_state["home_area_input"] = float(listing.get("square_feet") or 0)
    st.session_state["home_bedrooms_input"] = int(
        round(float(listing.get("bedrooms") or 0))
    )
    st.session_state["home_bathrooms_input"] = float(
        listing.get("bathrooms") or 0
    )
    st.session_state["home_age_input"] = 0
    st.session_state.selected_lat = float(listing["latitude"])
    st.session_state.selected_lon = float(listing["longitude"])
    st.session_state.location_query = str(
        listing.get("address") or listing.get("title") or "External listing"
    )
    st.session_state.selected_location_label = st.session_state.location_query
    st.session_state.selected_location_source = (
        f"External listing · {listing.get('source', 'marketplace')}"
    )


def nearby_property_records(
    homes,
    lands,
    latitude,
    longitude,
    exchange_rate,
):
    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("The searched location must have valid coordinates.") from error
    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        raise ValueError("The searched location must have valid coordinates.")

    listings = []
    for row_key, row in homes.iterrows():
        price = pd.to_numeric(row.get("price"), errors="coerce")
        living_area = pd.to_numeric(row.get("sqft_living"), errors="coerce")
        plot_area = pd.to_numeric(row.get("sqft_lot"), errors="coerce")
        row_lat = pd.to_numeric(row.get("lat"), errors="coerce")
        row_lon = pd.to_numeric(row.get("long"), errors="coerce")
        if not all(
            pd.notna(value) and math.isfinite(float(value))
            for value in (price, living_area, plot_area, row_lat, row_lon)
        ):
            continue
        if (
            price <= 0
            or living_area <= 0
            or plot_area <= 0
            or not -90 <= row_lat <= 90
            or not -180 <= row_lon <= 180
        ):
            continue
        listings.append(
            {
                "asset_type": "Home",
                "row_key": int(row_key),
                "record": format_home_property_option(row_key),
                "property_id": normalize_property_id(row.get("id"))
                if pd.notna(row.get("id"))
                else f"Home record {int(row_key) + 1}",
                "area_name": str(row.get("area_name", "Not available")),
                "latitude": float(row_lat),
                "longitude": float(row_lon),
                "plot_area_sqft": float(plot_area),
                "comparison_area_sqft": float(living_area),
                "comparison_area_kind": "Living area",
                "frontage_width_ft": None,
                "price_total_inr": (
                    float(price) * exchange_rate
                    if exchange_rate is not None
                    else None
                ),
                "price_per_sqft_inr": (
                    float(price) * exchange_rate / float(living_area)
                    if exchange_rate is not None and living_area > 0
                    else None
                ),
                "source_currency": "USD",
            }
        )

    for row_key, row in lands.iterrows():
        plot_area = pd.to_numeric(row.get("plot_area_sqft"), errors="coerce")
        price_per_sqft = pd.to_numeric(
            row.get("land_price_per_sqft"),
            errors="coerce",
        )
        row_lat = pd.to_numeric(row.get("lat"), errors="coerce")
        row_lon = pd.to_numeric(row.get("long"), errors="coerce")
        if not all(
            pd.notna(value) and math.isfinite(float(value))
            for value in (plot_area, price_per_sqft, row_lat, row_lon)
        ):
            continue
        if (
            plot_area <= 0
            or price_per_sqft <= 0
            or not -90 <= row_lat <= 90
            or not -180 <= row_lon <= 180
        ):
            continue
        listings.append(
            {
                "asset_type": "Land",
                "row_key": int(row_key),
                "record": (
                    f"Record {int(row_key) + 1} • "
                    f"{row.get('area_name', 'Karnataka')}, "
                    f"{row.get('city', 'Karnataka')}"
                ),
                "property_id": f"Land record {int(row_key) + 1}",
                "area_name": str(row.get("land_address", row.get("area_name", ""))),
                "latitude": float(row_lat),
                "longitude": float(row_lon),
                "plot_area_sqft": float(plot_area),
                "comparison_area_sqft": float(plot_area),
                "comparison_area_kind": "Plot area",
                "frontage_width_ft": float(
                    pd.to_numeric(row.get("frontage_width_ft"), errors="coerce")
                )
                if pd.notna(
                    pd.to_numeric(row.get("frontage_width_ft"), errors="coerce")
                )
                else None,
                "price_total_inr": float(plot_area) * float(price_per_sqft),
                "price_per_sqft_inr": float(price_per_sqft),
                "source_currency": "INR",
            }
        )

    result = pd.DataFrame(listings)
    if result.empty:
        result["distance_km"] = pd.Series(dtype=float)
        return result

    lat1 = np.radians(latitude)
    lon1 = np.radians(longitude)
    lat2 = np.radians(result["latitude"].to_numpy(dtype=float))
    lon2 = np.radians(result["longitude"].to_numpy(dtype=float))
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    haversine = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    )
    central_angle = 2 * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))
    result["distance_km"] = 6371.0088 * central_angle
    return result.sort_values("distance_km").reset_index(drop=True)


def make_nearby_listings_map(
    listings,
    latitude,
    longitude,
    location_name,
):
    nearby_map = folium.Map(
        location=[latitude, longitude],
        zoom_start=12,
        control_scale=True,
    )
    folium.Marker(
        [latitude, longitude],
        tooltip="Searched location",
        popup=escape(location_name),
        icon=folium.Icon(color="blue", icon="map-marker", prefix="fa"),
    ).add_to(nearby_map)

    buffer_layer = folium.FeatureGroup(name="Search radius buffers", show=True)
    for radius_m, color in ((500, "#10b981"), (1000, "#3b82f6"), (1500, "#f59e0b")):
        folium.Circle(
            [latitude, longitude],
            radius=radius_m,
            color=color,
            weight=1.5,
            fill=False,
            tooltip=f"{radius_m / 1000:g} km radius",
        ).add_to(buffer_layer)
    buffer_layer.add_to(nearby_map)

    valid_density = listings[
        listings["price_per_sqft_inr"].notna()
        & listings["price_per_sqft_inr"].gt(0)
    ]
    if not valid_density.empty:
        ppsf_values = valid_density["price_per_sqft_inr"].astype(float)
        normalization_limit = max(float(ppsf_values.quantile(0.95)), 1.0)
        heat_points = [
            [
                float(row["latitude"]),
                float(row["longitude"]),
                min(float(row["price_per_sqft_inr"]) / normalization_limit, 1.0),
            ]
            for row in valid_density.to_dict(orient="records")
        ]
        heat_layer = folium.FeatureGroup(
            name="Price per sq.ft density",
            show=False,
        )
        HeatMap(
            heat_points,
            radius=28,
            blur=22,
            min_opacity=0.25,
            name="Price per sq.ft density",
        ).add_to(heat_layer)
        heat_layer.add_to(nearby_map)

    comparable_layer = folium.FeatureGroup(
        name="Nearby comparables (color by distance)",
        show=True,
    )
    for listing in listings.to_dict(orient="records"):
        radius_link = f"?nearby_listing={listing['asset_type'].lower()}-{listing['row_key']}"
        price_label = (
            format_indian_rupees(listing["price_total_inr"])
            if listing["price_total_inr"] is not None
            else "INR conversion unavailable"
        )
        per_sqft_label = (
            format_indian_rupees(listing["price_per_sqft_inr"])
            if listing["price_per_sqft_inr"] is not None
            else "Not available"
        )
        popup = (
            f"<b>{escape(listing['asset_type'])} · "
            f"{escape(listing['property_id'])}</b>"
            f"<br>{escape(listing['area_name'])}"
            f"<br>Distance: {listing['distance_km']:.2f} km"
            f"<br>Plot area: {listing['plot_area_sqft']:,.0f} sq.ft"
            f"<br>Total price: {escape(price_label)}"
            f"<br>Price per sq.ft: {escape(per_sqft_label)}"
            f'<br><a href="{radius_link}" target="_self">'
            "Load this record for valuation</a>"
        )
        distance_color = (
            "green" if listing["distance_km"] < 0.5
            else "blue" if listing["distance_km"] < 1.0
            else "orange"
        )
        folium.Marker(
            [listing["latitude"], listing["longitude"]],
            tooltip=(
                f"{listing['asset_type']} · {listing['distance_km']:.2f} km · "
                f"{' <0.5 km' if listing['distance_km'] < 0.5 else '<1 km' if listing['distance_km'] < 1.0 else '≥1 km'}"
            ),
            popup=folium.Popup(popup, max_width=320),
            icon=folium.Icon(
                color=distance_color,
                icon="home",
                prefix="fa",
            ),
        ).add_to(comparable_layer)
    comparable_layer.add_to(nearby_map)

    # --------------------------------------------------------
    # Verified Broker Direct Listings Layer (Live GPS Tagged)
    # --------------------------------------------------------
    try:
        import broker_manager
        nearby_broker_props = broker_manager.get_nearby_broker_listings(latitude, longitude, radius_km=15.0)
        if nearby_broker_props:
            broker_layer = folium.FeatureGroup(name="🏢 Verified Broker Direct Listings", show=True)
            for b_prop in nearby_broker_props:
                b_price_str = format_indian_rupees(float(b_prop.get("price_inr", 0)))
                b_popup = (
                    f"<div style='min-width: 220px; font-family: sans-serif;'>"
                    f"<span style='background:#10b981; color:white; padding:3px 8px; border-radius:4px; font-size:11px; font-weight:bold;'>🏢 VERIFIED BROKER</span> "
                    f"<span style='background:#3b82f6; color:white; padding:3px 8px; border-radius:4px; font-size:11px;'>📍 LEAFLET PIN</span>"
                    f"<h4 style='margin:8px 0 4px 0; color:#1e293b;'>{escape(b_prop.get('title', 'Property'))}</h4>"
                    f"<div style='color:#10b981; font-size:16px; font-weight:bold;'>{escape(b_price_str)}</div>"
                    f"<div style='color:#475569; font-size:12px; margin:4px 0;'>"
                    f"<b>Specs:</b> {b_prop.get('bedrooms')} BHK · {b_prop.get('area_sqft', 0):,.0f} sq.ft<br>"
                    f"<b>Agent:</b> {escape(b_prop.get('broker_name', 'Broker'))} ({escape(b_prop.get('broker_agency', ''))})<br>"
                    f"<b>Contact:</b> {escape(b_prop.get('broker_phone', ''))}<br>"
                    f"<b>Distance:</b> {b_prop.get('distance_km', 0):.2f} km"
                    f"</div>"
                    f"</div>"
                )
                folium.Marker(
                    [float(b_prop["latitude"]), float(b_prop["longitude"])],
                    tooltip=f"🏢 {b_prop.get('title')} ({b_price_str})",
                    popup=folium.Popup(b_popup, max_width=320),
                    icon=folium.Icon(color="purple", icon="briefcase", prefix="fa"),
                ).add_to(broker_layer)
            broker_layer.add_to(nearby_map)
    except Exception:
        pass

    folium.LayerControl(collapsed=False).add_to(nearby_map)
    return nearby_map


def nearest_historical_comparables(
    property_data,
    latitude,
    longitude,
    living_area,
    bedrooms,
    bathrooms,
    age,
    excluded_property_id=None,
    limit=3,
    radius_m=2000,
    property_type=None,
):
    feature_columns = ["sqft_living", "bedrooms", "bathrooms", "house_age"]
    required_columns = {
        "id",
        "price",
        "lat",
        "long",
        *feature_columns,
    }
    missing_columns = required_columns.difference(property_data.columns)
    if missing_columns:
        raise ValueError(
            "Historical comparables require dataset fields: "
            + ", ".join(sorted(missing_columns))
        )
    target_features = np.asarray(
        [living_area, bedrooms, bathrooms, age],
        dtype=float,
    )
    if not np.isfinite(target_features).all():
        raise ValueError("The current property's comparable-search features are invalid.")
    if (
        not math.isfinite(float(latitude))
        or not math.isfinite(float(longitude))
        or not -90 <= float(latitude) <= 90
        or not -180 <= float(longitude) <= 180
    ):
        raise ValueError("The searched location must have valid coordinates.")

    comparables = property_data[
        ["id", "price", *feature_columns, "lat", "long"]
        + (["year"] if "year" in property_data.columns else [])
    ].copy()
    for column in ("price", *feature_columns, "lat", "long"):
        comparables[column] = pd.to_numeric(
            comparables[column]
            .astype(str)
            .str.replace("₹", "", regex=False)
            .str.replace(",", "", regex=False),
            errors="coerce",
        )
    comparables = comparables.dropna(
        subset=["price", *feature_columns, "lat", "long"]
    )
    if property_type and "property_type" in property_data.columns:
        target_type = str(property_type).strip().casefold()
        property_type_values = (
            property_data.loc[comparables.index, "property_type"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.casefold()
        )
        if target_type in {"home", "residential property"}:
            type_mask = property_type_values.isin(
                {
                    "home",
                    "residential property",
                    "apartment",
                    "flat",
                    "independent house",
                    "house",
                    "villa",
                }
            )
        else:
            type_mask = property_type_values.eq(target_type)
        comparables = comparables.loc[type_mask]
    target_area = float(living_area)
    if not math.isfinite(target_area) or target_area <= 0:
        raise ValueError("The current property's comparison area must be positive.")
    comparables = comparables[
        comparables["sqft_living"].between(target_area * 0.5, target_area * 2.0)
    ].copy()
    comparables = comparables[
        comparables["lat"].between(-90, 90)
        & comparables["long"].between(-180, 180)
        & (comparables["price"] > 0)
        & (comparables["sqft_living"] > 0)
        & comparables["bedrooms"].ge(0)
        & comparables["bathrooms"].gt(0)
        & comparables["house_age"].ge(0)
    ].copy()
    if excluded_property_id is not None and pd.notna(excluded_property_id):
        excluded_id = normalize_property_id(excluded_property_id)
        comparables = comparables[
            comparables["id"].map(normalize_property_id) != excluded_id
        ]

    feature_scale = comparables[feature_columns].std(ddof=0).to_numpy(
        dtype=float,
        copy=True,
    )
    feature_scale[~np.isfinite(feature_scale) | (feature_scale == 0)] = 1.0
    comparables["distance_m"] = comparables.apply(
        lambda row: geodesic(
            (latitude, longitude),
            (row["lat"], row["long"]),
        ).meters,
        axis=1,
    )
    comparables = comparables[
        comparables["distance_m"].le(radius_m)
        & comparables["distance_m"].gt(1.0)
    ].copy()
    if comparables.empty:
        comparables["similarity_score"] = pd.Series(dtype=float)
        return comparables.reset_index(drop=True)

    feature_deltas = (
        comparables[feature_columns].to_numpy(dtype=float) - target_features
    ) / feature_scale
    north_delta_km = (
        comparables["lat"].to_numpy(dtype=float) - float(latitude)
    ) * 111.195
    east_delta_km = (
        (comparables["long"].to_numpy(dtype=float) - float(longitude))
        * 111.195
        * np.cos(
            np.radians(
                (comparables["lat"].to_numpy(dtype=float) + float(latitude)) / 2
            )
        )
    )
    combined_deltas = np.column_stack(
        [
            feature_deltas,
            north_delta_km / (radius_m / 1000),
            east_delta_km / (radius_m / 1000),
        ]
    )
    neighbors = NearestNeighbors(
        n_neighbors=min(limit, len(comparables)),
        metric="euclidean",
    )
    neighbors.fit(combined_deltas)
    euclidean_distances, nearest_indices = neighbors.kneighbors(
        np.zeros((1, combined_deltas.shape[1]))
    )
    comparables = comparables.iloc[nearest_indices[0]].copy()
    normalized_distances = euclidean_distances[0] / math.sqrt(
        combined_deltas.shape[1]
    )
    comparables["similarity_score"] = np.exp(-normalized_distances) * 100
    return comparables.reset_index(drop=True)


def make_comparables_map(comparables, latitude, longitude, exchange_rate):
    comps_map = folium.Map(
        location=[latitude, longitude],
        zoom_start=13,
        control_scale=True,
    )
    folium.Marker(
        [latitude, longitude],
        tooltip="Selected location",
        icon=folium.Icon(color="blue", icon="home", prefix="fa"),
    ).add_to(comps_map)
    for index, comparable in comparables.iterrows():
        sale_year = (
            f"<br>Sale year: {int(comparable['year'])}"
            if "year" in comparable and pd.notna(comparable["year"])
            else ""
        )
        popup_html = (
            f"<b>Historical comp {index + 1}</b>{sale_year}"
            f"<br>Distance: {comparable['distance_m']:.0f} m"
            f"<br>Feature similarity: {comparable['similarity_score']:.0f}%"
            f"<br>Living area: {comparable['sqft_living']:,.0f} sq.ft"
            f"<br>Recorded price: "
            f"{escape(format_indian_rupees(comparable['price'] * exchange_rate))}"
        )
        folium.Marker(
            [comparable["lat"], comparable["long"]],
            tooltip=f"Comp {index + 1} · {comparable['distance_m']:.0f} m",
            popup=folium.Popup(popup_html, max_width=280),
            icon=folium.Icon(color="green", icon="home", prefix="fa"),
        ).add_to(comps_map)
    folium.LayerControl(collapsed=True).add_to(comps_map)
    comps_map.fit_bounds(
        [[latitude, longitude]]
        + [
            [comparable["lat"], comparable["long"]]
            for _, comparable in comparables.iterrows()
        ],
        max_zoom=13,
    )
    return comps_map


def render_room_measurement(inspection_photos, dataset_identifier):
    with st.expander("Measure a room from a photo", expanded=False):
        st.warning(
            "A photo alone cannot reveal real-world dimensions. Calibrate against a "
            "known measurement in the same floor plane. Perspective can still affect accuracy."
        )
        st.caption(
            "For better estimates, photograph the floor as straight-on as possible, "
            "use a tape-measured reference, and measure rectangular rooms only."
        )

        photo_labels = [
            f"{index + 1}. {photo['filename']} ({photo['category']})"
            for index, photo in enumerate(inspection_photos)
        ]
        if not photo_labels:
            st.info("Add or select a property photo before measuring a room.")
            return

        photo_widget_key = f"measure_photo_{dataset_identifier}"
        selected_photo_label = st.selectbox(
            "Photo to measure",
            options=photo_labels,
            key=photo_widget_key,
        )
        if selected_photo_label is None or selected_photo_label not in photo_labels:
            st.warning("Please upload or select a valid room photo to start measuring.")
            return
        selected_photo_index = photo_labels.index(selected_photo_label)
        selected_photo = inspection_photos[selected_photo_index]
        measure_context = (
            f"{dataset_identifier}_{selected_photo_index}_"
            f"{selected_photo['filename']}"
        )

        try:
            measurement_image = ImageOps.exif_transpose(
                Image.open(BytesIO(selected_photo["content"]))
            ).convert("RGB")
        except Exception as error:
            st.error(f"Could not open the selected photo for measurement: {error}")
            return

        unit = st.selectbox(
            "Reference measurement unit",
            options=["feet", "meters"],
            key=f"measure_unit_{measure_context}",
        )
        reference_length = st.number_input(
            "Known reference length",
            min_value=0.01,
            value=3.0 if unit == "feet" else 1.0,
            step=0.25 if unit == "feet" else 0.1,
            help="For example, measure a floor edge, tile width, or another visible length with a tape.",
            key=f"measure_reference_{measure_context}_{unit}",
        )
        measurement_step = st.radio(
            "Measurement step",
            options=[
                "Calibrate scale",
                "Measure room length",
                "Measure room width",
            ],
            horizontal=True,
            key=f"measure_step_{measure_context}",
        )
        st.caption(
            "Drag across the known reference for calibration. Then select room length "
            "and width in turn and drag along each floor edge."
        )
        measurement_event = streamlit_image_coordinates(
            measurement_image,
            width="stretch",
            click_and_drag=True,
            cursor="crosshair",
            key=f"measure_image_{measure_context}_{measurement_step}",
        )

        measurement_key = f"_room_measure_{measure_context}"
        if measurement_key not in st.session_state:
            st.session_state[measurement_key] = {}
        if (
            isinstance(measurement_event, dict)
            and all(
                key in measurement_event
                for key in ("x1", "y1", "x2", "y2", "unix_time")
            )
        ):
            st.session_state[measurement_key][measurement_step] = measurement_event

        measure_state = st.session_state[measurement_key]

        def measured_pixels(event):
            if not isinstance(event, dict):
                return None
            delta_x = float(event["x2"]) - float(event["x1"])
            delta_y = float(event["y2"]) - float(event["y1"])
            distance = math.hypot(delta_x, delta_y)
            return distance if distance > 0 else None

        calibration_pixels = measured_pixels(
            measure_state.get("Calibrate scale")
        )
        if calibration_pixels:
            reference_feet = (
                reference_length if unit == "feet" else reference_length * 3.28084
            )
            feet_per_pixel = reference_feet / calibration_pixels
            measured_length_pixels = measured_pixels(
                measure_state.get("Measure room length")
            )
            measured_width_pixels = measured_pixels(
                measure_state.get("Measure room width")
            )

            st.caption(
                f"Calibrated scale: {reference_feet:.2f} ft over "
                f"{calibration_pixels:.0f} image pixels."
            )
            if measured_length_pixels and measured_width_pixels:
                room_length_ft = measured_length_pixels * feet_per_pixel
                room_width_ft = measured_width_pixels * feet_per_pixel
                room_area_sqft = room_length_ft * room_width_ft
                st.success(
                    f"Estimated room dimensions: {room_length_ft:.1f} ft × "
                    f"{room_width_ft:.1f} ft"
                )
                st.metric(
                    "Estimated room area",
                    f"{room_area_sqft:,.0f} sq.ft",
                    delta=f"{room_area_sqft * 0.092903:,.1f} sq.m",
                )
                st.caption(
                    "This is a single-photo, single-scale estimate—not a survey. "
                    "Camera perspective, uneven floor edges, and calibration error "
                    "can materially change the result. Room area is not the whole "
                    "property's built-up area and is not automatically used for valuation."
                )
            else:
                st.info(
                    "Scale is calibrated. Measure both the room length and width to "
                    "calculate approximate floor area."
                )
        else:
            st.info(
                "Start by selecting **Calibrate scale** and dragging across a visible "
                "reference whose real length you know."
            )


def render_valuation_gauge(valuation, key):
    """Render an INR valuation gauge with its model residual interval."""
    predicted = float(valuation["predicted_value"])
    lower = float(valuation["lower_bound"])
    upper = float(valuation["upper_bound"])
    axis_max = max(upper * 1.15, predicted * 1.2, 1.0)
    area_value = float(
        str(valuation["attributes"].get("Living area (sq.ft)", "0")).replace(",", "")
    )
    price_per_sqft = predicted / area_value if area_value > 0 else None
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=predicted,
            number={"prefix": "₹", "valueformat": ",.0f", "font": {"size": 36}},
            title={"text": "Estimated property value (INR)"},
            gauge={
                "axis": {"range": [0, axis_max], "tickprefix": "₹", "tickformat": "~s"},
                "bar": {"color": "#2563eb", "thickness": 0.28},
                "bgcolor": "rgba(255,255,255,0.4)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, lower], "color": "rgba(148,163,184,0.18)"},
                    {"range": [lower, upper], "color": "rgba(37,99,235,0.22)"},
                    {"range": [upper, axis_max], "color": "rgba(148,163,184,0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#10b981", "width": 4},
                    "thickness": 0.8,
                    "value": predicted,
                },
            },
        )
    )
    figure.update_layout(
        height=290,
        margin={"l": 35, "r": 35, "t": 55, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#172033"},
    )
    st.plotly_chart(figure, use_container_width=True, key=key)
    lower_col, upper_col, sqft_col = st.columns(3)
    lower_col.metric("90% lower estimate", format_indian_rupees(lower))
    upper_col.metric("90% upper estimate", format_indian_rupees(upper))
    sqft_col.metric(
        "Estimated price / sq.ft",
        format_indian_rupees(price_per_sqft) if price_per_sqft is not None else "N/A",
    )
    st.caption(
        "The range is based on held-out model residuals; it is not a formal "
        "appraisal or a guarantee."
    )


def render_amenity_radar(amenities, key):
    radar_metrics = [
        ("Transit Access", "Public transit"),
        ("Schools & Education", "Schools"),
        ("Dining & Nightlife", "Dining & nightlife"),
        ("Parks & Green Space", "Parks & green space"),
        ("Safety / Walkability", "Safety / walkability"),
    ]
    metric_names = [name for name, _ in radar_metrics]
    scores = [
        float(amenities.get(category, {}).get("score", 0)) / 10
        for _, category in radar_metrics
    ]
    figure = go.Figure(
        go.Scatterpolar(
            r=scores + scores[:1],
            theta=metric_names + metric_names[:1],
            fill="toself",
            line={"color": "#2563eb", "width": 3},
            fillcolor="rgba(37,99,235,0.18)",
            hovertemplate="%{theta}: %{r:.1f}/10<extra></extra>",
        )
    )
    figure.update_layout(
        polar={
            "radialaxis": {"visible": True, "range": [0, 10], "tick0": 0, "dtick": 2},
            "bgcolor": "rgba(255,255,255,0.15)",
        },
        showlegend=False,
        height=390,
        margin={"l": 55, "r": 55, "t": 25, "b": 25},
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(figure, use_container_width=True, key=key)
    st.caption(
        "Scores scale the nearest mapped OSM feature's proximity to 1.5 km; "
        "they are coverage-dependent indicators, not safety ratings or service quality."
    )


def render_image_comparison(image_content, room_type, quality_score, photo_index):
    """Embed a local before/insight-reveal slider without transmitting the photo."""
    comparison_image = ImageOps.exif_transpose(
        Image.open(BytesIO(image_content))
    ).convert("RGB")
    comparison_image.thumbnail((1600, 1200), Image.Resampling.LANCZOS)
    comparison_buffer = BytesIO()
    comparison_image.save(
        comparison_buffer,
        format="JPEG",
        quality=82,
        optimize=True,
    )
    encoded_image = base64.b64encode(comparison_buffer.getvalue()).decode("ascii")
    image_uri = f"data:image/jpeg;base64,{encoded_image}"
    room_label = escape(str(room_type or "Photo analysis unavailable"))
    quality_label = (
        f"{float(quality_score):.0f}/100"
        if quality_score is not None
        else "Unavailable"
    )
    component_html = f"""
    <style>
      * {{ box-sizing: border-box; }}
      body {{ margin: 0; font-family: Arial, sans-serif; color: #172033; }}
      .compare-shell {{ border: 1px solid #dbe5f0; border-radius: 16px; overflow: hidden;
        background: linear-gradient(135deg,#f8fbff,#eef6ff); padding: 14px; }}
      .compare-title {{ display:flex; justify-content:space-between; gap:10px; margin-bottom:10px;
        font-size:12px; font-weight:700; color:#344054; }}
      .frame {{ position:relative; overflow:hidden; border-radius:12px; height:360px;
        background:#e5e7eb; }}
      .frame img {{ width:100%; height:100%; object-fit:contain; display:block; }}
      .reveal {{ position:absolute; inset:0; clip-path:inset(0 50% 0 0); }}
      .reveal::after {{ content:""; position:absolute; inset:0;
        background:linear-gradient(135deg,rgba(16,185,129,.12),transparent 55%); }}
      .tag {{ position:absolute; z-index:2; top:12px; left:12px; max-width:80%;
        padding:8px 10px; border:1px solid rgba(255,255,255,.6); border-radius:10px;
        color:#fff; background:rgba(15,23,42,.78); font-size:12px; line-height:1.45;
        backdrop-filter:blur(8px); }}
      input[type=range] {{ width:100%; margin:14px 0 0; accent-color:#2563eb; }}
      .note {{ color:#667085; font-size:11px; margin-top:8px; }}
      .open-modal {{ margin-top:8px; border:0; border-radius:9px; padding:8px 12px;
        color:#fff; background:#2563eb; cursor:pointer; font-weight:700; }}
      .modal {{ display:none; position:fixed; z-index:10; inset:0; padding:10px;
        background:rgba(15,23,42,.82); align-items:center; justify-content:center; }}
      .modal.open {{ display:flex; }}
      .modal-card {{ width:100%; padding:12px; border-radius:14px; background:#fff; }}
      .modal-head {{ display:flex; justify-content:space-between; align-items:center;
        font-weight:700; font-size:13px; margin-bottom:8px; }}
      .close-modal {{ border:0; border-radius:8px; padding:6px 10px;
        color:#172033; background:#e2e8f0; cursor:pointer; }}
      .modal .frame {{ height:300px; }}
    </style>
    <div class="compare-shell">
      <div class="compare-title"><span>Original</span><span>AI insight overlay · photo {photo_index + 1}</span></div>
      <div class="frame">
        <img src="{image_uri}" alt="Original property photo">
        <div class="reveal" id="reveal">
          <img src="{image_uri}" alt="Photo with AI insight labels">
          <div class="tag">Visual scene: {room_label}<br>Photo clarity: {quality_label}</div>
        </div>
      </div>
      <input id="reveal-control" type="range" min="0" max="100" value="50"
        aria-label="Reveal AI insight overlay">
      <div class="note">Drag to compare the original with photo-analysis labels. Labels summarize image cues; no room segmentation is implied.</div>
      <button class="open-modal" id="open-modal" type="button">Open comparison modal</button>
    </div>
    <div class="modal" id="modal" role="dialog" aria-modal="true" aria-label="Photo comparison">
      <div class="modal-card">
        <div class="modal-head"><span>Photo comparison · {photo_index + 1}</span>
          <button class="close-modal" id="close-modal" type="button">Close</button></div>
        <div class="frame">
          <img src="{image_uri}" alt="Original property photo">
          <div class="reveal" id="modal-reveal">
            <img src="{image_uri}" alt="AI insight overlay">
            <div class="tag">Visual scene: {room_label}<br>Photo clarity: {quality_label}</div>
          </div>
        </div>
        <input id="modal-control" type="range" min="0" max="100" value="50"
          aria-label="Reveal AI insight overlay in modal">
      </div>
    </div>
    <script>
      const pairControls = [
        [document.getElementById("reveal-control"), document.getElementById("reveal")],
        [document.getElementById("modal-control"), document.getElementById("modal-reveal")]
      ];
      pairControls.forEach(([control, reveal]) => control.addEventListener("input", () => {{
        reveal.style.clipPath = `inset(0 ${{100 - control.value}}% 0 0)`;
      }}));
      const modal = document.getElementById("modal");
      document.getElementById("open-modal").addEventListener("click", () => modal.classList.add("open"));
      document.getElementById("close-modal").addEventListener("click", () => modal.classList.remove("open"));
    </script>
    """
    components.html(component_html, height=520, scrolling=False)


def render_land_contributions(contributions, plot_area_sqft, target_currency, exchange_rate):
    if target_currency == "INR":
        currency_rate = 1.0
    elif target_currency == "USD":
        if exchange_rate is None:
            st.error("Land-model USD contributions need the USD-to-INR exchange rate.")
            return
        currency_rate = exchange_rate
    else:
        raise ValueError(f"Unsupported land-model target currency: {target_currency}")

    rows = [
        (
            name.replace("_", " ")
            .replace("numeric__", "")
            .replace("categorical__", "")
            .title(),
            value * plot_area_sqft * currency_rate,
        )
        for name, value in contributions[:12]
    ]
    chart_data = pd.DataFrame(
        rows,
        columns=["Feature", "Estimated value contribution (INR)"],
    )
    display_data = chart_data.copy()
    display_data["Estimated value contribution (INR)"] = (
        display_data["Estimated value contribution (INR)"].map(
            lambda value: (
                f"{'+' if value >= 0 else '-'}"
                f"{format_indian_rupees(abs(value))}"
            )
        )
    )
    st.bar_chart(
        chart_data,
        x="Feature",
        y="Estimated value contribution (INR)",
        horizontal=True,
    )
    st.table(display_data)


try:
    usd_inr_rate, exchange_rate_updated_at = cached_usd_inr_rate()
    exchange_rate_error = None
except RuntimeError as error:
    usd_inr_rate = None
    exchange_rate_updated_at = None
    exchange_rate_error = str(error)

# ------------------------------------------------------------
# Dataset adapter: accept the INR sale-record schema
# (property_id, area_sqft, sale_price_inr, ...) as well as the legacy
# (id, sqft_living, price in USD, lat, long) schema the rest of the app uses.
# Legacy "price" values are USD-equivalents (INR / USD-INR rate) because the
# app multiplies them by the rate for display.
# ------------------------------------------------------------
def adapt_property_dataset(frame, rate):
    """Return a frame carrying the legacy columns, deriving them when missing."""
    out = frame.copy()
    out.columns = [str(c).strip() for c in out.columns]

    def first(*names):
        return next((out[n] for n in names if n in out.columns), None)

    def fill(name, series, default=None):
        if name in out.columns:
            return
        if series is not None:
            out[name] = series
        elif default is not None:
            out[name] = default

    ident = first("property_id", "listing_id", "id")
    fill("id", ident)
    inr_price = first("sale_price_inr", "price_inr")
    if "price" not in out.columns and inr_price is not None:
        inr_values = pd.to_numeric(
            inr_price.astype(str).str.replace("₹", "", regex=False).str.replace(",", "", regex=False),
            errors="coerce",
        )
        out["price"] = inr_values / rate if rate else np.nan
    area = first("area_sqft", "built_up_area_sqft", "sqft_living")
    fill("sqft_living", area)
    fill("sqft_lot", first("land_area_sqft", "plot_area_sqft", "area_sqft"), None)
    fill("bedrooms", first("bedrooms"), 2)
    fill("bathrooms", first("bathrooms"), 1)
    fill("house_age", first("property_age_years", "age_years"), 0)
    fill("area_name", first("locality", "area_name"))
    if "city" not in out.columns:
        out["city"] = ""
    sale_date = first("sale_date")
    if "year" not in out.columns and sale_date is not None:
        out["year"] = pd.to_datetime(sale_date, errors="coerce").dt.year
    if "lat" not in out.columns:
        lat_src = first("latitude")
        out["lat"] = lat_src if lat_src is not None else np.nan
    if "long" not in out.columns:
        lon_src = first("longitude", "lon", "lng")
        out["long"] = lon_src if lon_src is not None else np.nan
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    out["long"] = pd.to_numeric(out["long"], errors="coerce")
    if "location_score" not in out.columns:
        out["location_score"] = 5.0
    return out


def clean_home_dataset(frame):
    cleaned = frame.copy()
    for column in cleaned.columns:
        if column in {"id", "price", "area_name", "city"}:
            continue
        converted = pd.to_numeric(cleaned[column], errors="coerce")
        # keep non-numeric text columns (e.g. furnishing) as text
        cleaned[column] = converted if converted.notna().any() or cleaned[column].isna().all() else cleaned[column]
    required_features = [
        column for column in model_features if column not in {"lat", "long"}
    ]
    for column in model_features:
        if column not in cleaned:
            cleaned[column] = np.nan if column in {"lat", "long"} else 0.0
    cleaned[model_features] = cleaned[model_features].replace([float("inf"), -float("inf")], pd.NA)
    cleaned = cleaned.dropna(subset=required_features).reset_index(drop=True)
    cleaned["_row_key"] = range(len(cleaned))
    return cleaned


source_data = adapt_property_dataset(source_data, usd_inr_rate)
data = clean_home_dataset(source_data)


# ============================================================
# PROPERTY IMAGE FUNCTION
# ============================================================

def normalize_property_id(property_id):
    identifier = str(property_id).strip()
    try:
        numeric_identifier = float(identifier)
    except ValueError:
        return identifier

    if numeric_identifier.is_integer():
        return str(int(numeric_identifier))
    return identifier


def get_location_details(address, fallback_area=None):
    if isinstance(address, dict):
        raw_address = address.get("address", {})
    else:
        raw_address = getattr(address, "raw", {}).get("address", {})
    if not isinstance(raw_address, dict):
        raw_address = {}

    area = next(
        (
            raw_address[key]
            for key in ("neighbourhood", "suburb", "city_district", "quarter", "residential")
            if raw_address.get(key)
        ),
        "",
    )
    city = next(
        (
            raw_address[key]
            for key in ("city", "town", "municipality", "village", "county")
            if raw_address.get(key)
        ),
        "",
    )

    if not area and fallback_area:
        parts = [part.strip() for part in str(fallback_area).split(",", maxsplit=1)]
        area = parts[0]
        if not city and len(parts) > 1:
            city = parts[1]

    return {
        "area": area,
        "city": city,
        "road": next(
            (
                raw_address[key]
                for key in ("road", "pedestrian", "footway", "street")
                if raw_address.get(key)
            ),
            "",
        ),
        "state": raw_address.get("state", ""),
        "postcode": raw_address.get("postcode", ""),
        "country": raw_address.get("country", ""),
    }


def _coordinate_or_none(value, *, longitude=False):
    try:
        coordinate = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return (
        coordinate
        if math.isfinite(coordinate)
        and (-180 <= coordinate <= 180 if longitude else -90 <= coordinate <= 90)
        else None
    )


def get_valid_selected_coordinates():
    latitude = st.session_state.get("selected_lat")
    longitude = st.session_state.get("selected_lon")
    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError, OverflowError):
        return None
    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        return None
    return latitude, longitude


def first_location_text(*values):
    for value in values:
        if value is None or pd.isna(value):
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def ensure_indian_valuation_location(country):
    normalized_country = " ".join(str(country or "").split()).casefold()
    if normalized_country and normalized_country not in {
        "india",
        "bharat",
        "republic of india",
    }:
        raise ValueError(
            "This valuation engine supports Indian property locations only."
        )


# ============================================================
# PROFESSIONAL CSS
# ============================================================

dark_glass_theme = st.toggle(
    "Dark glass theme",
    value=False,
    key="dark_glass_theme",
)

dark_theme_css = ""
if dark_glass_theme:
    dark_theme_css = """
    .stApp {
        background:
            radial-gradient(circle at 8% 8%, rgba(37,99,235,.2), transparent 30%),
            radial-gradient(circle at 95% 35%, rgba(16,185,129,.1), transparent 25%),
            #0b1220 !important;
    }
    [data-testid="stAppViewContainer"] {
        --text-color: #e5edf8;
        --secondary-text-color: #aab8cb;
        color: #e5edf8 !important;
    }
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"],
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
    [data-testid="stAppViewContainer"] [data-testid="stMetricLabel"],
    [data-testid="stAppViewContainer"] [data-testid="stMetricValue"],
    [data-testid="stAppViewContainer"] [data-testid="stMetricDelta"],
    [data-testid="stAppViewContainer"] [data-testid="stTable"],
    [data-testid="stAppViewContainer"] [data-testid="stDataFrame"],
    [data-testid="stAppViewContainer"] [data-testid="stAlert"] {
        color: #e5edf8 !important;
    }
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] *,
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] *,
    [data-testid="stAppViewContainer"] [data-testid="stMetricLabel"] *,
    [data-testid="stAppViewContainer"] [data-testid="stMetricValue"] *,
    [data-testid="stAppViewContainer"] [data-testid="stMetricDelta"] *,
    [data-testid="stAppViewContainer"] [data-testid="stAlert"] p {
        color: #e5edf8 !important;
        -webkit-text-fill-color: #e5edf8 !important;
    }
    [data-testid="stAppViewContainer"] button[data-baseweb="tab"] {
        color: #cbd5e1 !important;
        -webkit-text-fill-color: #cbd5e1 !important;
    }
    [data-testid="stAppViewContainer"] button[data-baseweb="tab"][aria-selected="true"] {
        color: #60a5fa !important;
        -webkit-text-fill-color: #60a5fa !important;
    }
    [data-testid="stAppViewContainer"] input,
    [data-testid="stAppViewContainer"] textarea,
    [data-testid="stAppViewContainer"] [data-baseweb="select"] > div {
        color: #e5edf8 !important;
        background-color: rgba(15,23,42,.82) !important;
        border-color: rgba(148,163,184,.28) !important;
    }
    header[data-testid="stHeader"] {
        background: rgba(11,18,32,.78) !important;
    }
    .topbar {
        background: rgba(15,23,42,.78) !important;
        border-color: rgba(148,163,184,.24) !important;
    }
    .hero-shell {
        background:
            radial-gradient(circle at 8% 2%, rgba(16,185,129,.2), transparent 36%),
            linear-gradient(120deg, #0b172a 0%, #123149 62%, #104b49 100%) !important;
        border-color: rgba(148,163,184,.24) !important;
    }
    .hero-copy, .metric-card {
        background: rgba(255,255,255,.07) !important;
        border-color: rgba(255,255,255,.14) !important;
    }
    .showcase-card {
        background: rgba(255,255,255,.09) !important;
        border-color: rgba(255,255,255,.17) !important;
    }
    .user-nav-box {
        border-color: rgba(148,212,202,.22) !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15,23,42,.68) !important;
        border-color: rgba(148,163,184,.24) !important;
    }
    .main-title {
        background-image: linear-gradient(135deg,#f8fafc 8%,#60a5fa 55%,#6ee7b7 100%) !important;
    }
    .subtitle, .metric-value, .metric-label, .summary-value, .summary-label {
        color: #e5edf8 !important;
    }
    .top-context, .top-context-kicker { color: #cbd5e1 !important; }
    """

background_css = ""

if background_image:

    background_css = f"""
    background-image:
        radial-gradient(circle at top left, rgba(20, 121, 232, 0.14), transparent 28%),
        radial-gradient(circle at right center, rgba(14, 165, 233, 0.12), transparent 30%),
        linear-gradient(
            rgba(245, 248, 252, 0.86),
            rgba(245, 248, 252, 0.96)
        ),
        url("{background_image}");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    background-repeat: no-repeat;
    """

else:

    background_css = """
    background:
        radial-gradient(circle at top left, rgba(20, 121, 232, 0.12), transparent 28%),
        radial-gradient(circle at right center, rgba(14, 165, 233, 0.10), transparent 25%),
        #F7F9FC;
    """


st.markdown(
    f"""
    <style>

    @import url(
        'https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap'
    );

    html, body, [class*="css"] {{
        font-family: 'Manrope', sans-serif;
    }}

    .stApp {{
        {background_css}
    }}

    [data-testid="stAppViewContainer"] {{
        --text-color: #101828;
        --secondary-text-color: #475467;
        color: #101828 !important;
    }}

    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"],
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
    [data-testid="stAppViewContainer"] [data-testid="stMetricLabel"],
    [data-testid="stAppViewContainer"] [data-testid="stMetricValue"],
    [data-testid="stAppViewContainer"] [data-testid="stMetricDelta"],
    [data-testid="stAppViewContainer"] [data-testid="stTable"],
    [data-testid="stAppViewContainer"] [data-testid="stDataFrame"],
    [data-testid="stAppViewContainer"] [data-testid="stRadio"],
    [data-testid="stAppViewContainer"] [data-testid="stSlider"],
    [data-testid="stAppViewContainer"] [data-testid="stAlert"] {{
        color: #101828 !important;
    }}

    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] *,
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] *,
    [data-testid="stAppViewContainer"] [data-testid="stMetricLabel"] *,
    [data-testid="stAppViewContainer"] [data-testid="stMetricValue"] *,
    [data-testid="stAppViewContainer"] [data-testid="stMetricDelta"] *,
    [data-testid="stAppViewContainer"] [data-testid="stTable"] *,
    [data-testid="stAppViewContainer"] [data-testid="stDataFrame"] *,
    [data-testid="stAppViewContainer"] [data-testid="stRadio"] label,
    [data-testid="stAppViewContainer"] [data-testid="stSlider"] label,
    [data-testid="stAppViewContainer"] [data-testid="stAlert"] p {{
        color: #101828 !important;
        -webkit-text-fill-color: #101828 !important;
    }}

    [data-testid="stAppViewContainer"] button[data-baseweb="tab"] {{
        color: #344054 !important;
        -webkit-text-fill-color: #344054 !important;
    }}

    [data-testid="stAppViewContainer"] button[data-baseweb="tab"][aria-selected="true"] {{
        color: #0B5BC2 !important;
        -webkit-text-fill-color: #0B5BC2 !important;
    }}

    [data-testid="stAppViewContainer"] .stButton button,
    [data-testid="stAppViewContainer"] .stButton button *,
    [data-testid="stAppViewContainer"] .stDownloadButton button,
    [data-testid="stAppViewContainer"] .stDownloadButton button * {{
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }}

    * {{
        scrollbar-width: thin;
        scrollbar-color: rgba(148, 163, 184, 0.7) transparent;
    }}

    ::selection {{
        background: rgba(20, 121, 232, 0.18);
    }}

    header[data-testid="stHeader"] {{
        background: rgba(255, 255, 255, 0.45);
        backdrop-filter: blur(12px);
        border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    }}

    #MainMenu {{
        visibility: hidden;
    }}

    footer {{
        visibility: hidden;
    }}

    .block-container {{
        max-width: 1280px;
        padding-top: 32px;
        padding-bottom: 56px;
    }}

    .topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 20px;
        background: rgba(255, 255, 255, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 18px;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.06);
        padding: 14px 18px;
        margin-bottom: 18px;
        backdrop-filter: blur(12px);
    }}

    .brand-mark {{
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 1.6px;
        color: #0F66D0;
        text-transform: uppercase;
    }}

    .brand-badge {{
        width: 30px;
        height: 30px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 10px;
        background: linear-gradient(135deg, #1479E8 0%, #5aa9ff 100%);
        color: #fff;
        box-shadow: 0 8px 18px rgba(20, 121, 232, 0.18);
        font-size: 15px;
    }}

    .top-links {{
        display: flex;
        align-items: center;
        gap: 18px;
        color: #334155;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.2px;
    }}

    .top-links span {{
        opacity: 0.9;
    }}

    .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(34, 197, 94, 0.10);
        color: #15803d;
        border: 1px solid rgba(34, 197, 94, 0.18);
        border-radius: 999px;
        padding: 7px 12px;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.7px;
    }}

    .status-dot {{
        width: 8px;
        height: 8px;
        display: inline-block;
        border-radius: 50%;
        background: #22c55e;
        box-shadow: 0 0 0 4px rgba(34, 197, 94, 0.12);
    }}

    .brand {{
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 2px;
        color: #0F66D0;
        text-transform: uppercase;
        margin-bottom: 10px;
    }}

    .main-title {{
        font-size: clamp(2.5rem, 4vw, 4.2rem);
        font-weight: 800;
        color: #101828;
        letter-spacing: -2.4px;
        line-height: 1.04;
        margin-bottom: 8px;
        text-shadow: 0 1px 0 rgba(255, 255, 255, 0.4);
        background: linear-gradient(135deg, #0f172a 8%, #0f66d0 48%, #60a5fa 100%);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Plus Jakarta Sans', 'Manrope', sans-serif;
    }}

    .subtitle {{
        color: #334155;
        font-size: 16px;
        line-height: 1.7;
        max-width: 760px;
        margin-bottom: 28px;
        font-weight: 600;
    }}

    .badge-container {{
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 22px;
    }}

    .badge {{
        display: inline-flex;
        align-items: center;
        padding: 7px 12px;
        border-radius: 999px;
        background: linear-gradient(135deg, rgba(20, 121, 232, 0.10), rgba(69, 182, 255, 0.12));
        color: #0F66D0;
        font-size: 12px;
        font-weight: 700;
        border: 1px solid rgba(20, 121, 232, 0.12);
    }}

    .hero-shell {{
        display: grid;
        grid-template-columns: minmax(0, 1.5fr) minmax(260px, 0.75fr);
        gap: 22px;
        align-items: stretch;
        margin-bottom: 18px;
    }}

    .hero-copy {{
        background: rgba(255, 255, 255, 0.26);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 26px;
        padding: 24px 22px 20px 22px;
        box-shadow: 0 18px 40px rgba(15, 23, 42, 0.04);
        backdrop-filter: blur(10px);
    }}

    .metric-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 16px;
        margin-top: 10px;
        margin-bottom: 0;
        max-width: 780px;
    }}

    .metric-card {{
        background: rgba(255, 255, 255, 0.74);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 18px;
        box-shadow: 0 10px 22px rgba(15, 23, 42, 0.04);
        padding: 18px 18px 16px 18px;
        backdrop-filter: blur(8px);
        transition: transform 220ms ease, box-shadow 220ms ease, border-color 220ms ease;
        animation: metric-rise 550ms ease both;
    }}

    .metric-card:hover, .showcase-card:hover {{
        transform: translateY(-5px);
        border-color: rgba(37, 99, 235, 0.32);
        box-shadow: 0 18px 36px rgba(15, 23, 42, 0.13);
    }}

    @keyframes metric-rise {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    .metric-label {{
        display: block;
        font-size: 11px;
        color: #667085;
        letter-spacing: 1px;
        text-transform: uppercase;
        font-weight: 800;
        margin-bottom: 12px;
    }}

    .metric-value {{
        display: block;
        font-size: clamp(1.4rem, 2vw, 2rem);
        font-weight: 800;
        color: #101828;
        letter-spacing: -1px;
        line-height: 1.2;
    }}

    .metric-trend {{
        display: inline-block;
        margin-top: 10px;
        font-size: 11px;
        font-weight: 700;
        color: #15803d;
        background: rgba(34, 197, 94, 0.08);
        border: 1px solid rgba(34, 197, 94, 0.12);
        border-radius: 999px;
        padding: 5px 8px;
    }}

    .showcase-card {{
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.94), rgba(14, 116, 144, 0.90));
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 26px;
        padding: 22px 20px;
        box-shadow: 0 22px 43px rgba(15, 23, 42, 0.18);
        color: #F8FAFC;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 220px;
        transition: transform 220ms ease, box-shadow 220ms ease;
        animation: metric-rise 650ms ease both;
    }}

    .showcase-card .mini-label {{
        font-size: 11px;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        color: rgba(191, 219, 254, 0.8);
        font-weight: 700;
    }}

    .showcase-card .mini-title {{
        font-size: 30px;
        font-weight: 800;
        letter-spacing: -1.4px;
        margin-top: 18px;
        color: #FFFFFF;
        font-family: 'Plus Jakarta Sans', 'Manrope', sans-serif;
    }}

    .showcase-card .mini-copy {{
        margin-top: 8px;
        font-size: 14px;
        line-height: 1.6;
        color: rgba(226, 232, 240, 0.82);
    }}

    .mini-stats {{
        display: flex;
        justify-content: space-between;
        gap: 12px;
        margin-top: 18px;
        padding-top: 16px;
        border-top: 1px solid rgba(148, 163, 184, 0.22);
    }}

    .mini-box {{
        flex: 1;
    }}

    .mini-box span {{
        display: block;
    }}

    .mini-box .mini-number {{
        font-size: 20px;
        font-weight: 800;
        color: #fff;
    }}

    .mini-box .mini-text {{
        font-size: 11px;
        letter-spacing: 0.7px;
        text-transform: uppercase;
        color: rgba(191, 219, 254, 0.75);
        margin-top: 4px;
    }}

    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: rgba(255, 255, 255, 0.92) !important;
        border: 1px solid rgba(15, 23, 42, 0.06) !important;
        border-radius: 18px !important;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.08) !important;
        padding: 18px !important;
        backdrop-filter: blur(8px);
    }}

    h1, h2, h3 {{
        color: #101828 !important;
        font-weight: 700 !important;
    }}

    h2 {{
        font-size: 20px !important;
    }}

    h3 {{
        font-size: 17px !important;
    }}

    .broker-listing-card h3 {{
        color: #f8fafc !important;
        font-size: 1.35rem !important;
    }}

    .section-title {{
        font-size: 18px;
        font-weight: 700;
        color: #101828;
        margin-bottom: 6px;
    }}

    .section-description {{
        font-size: 13px;
        color: #475467;
        margin-bottom: 14px;
        font-weight: 600;
    }}

    label {{
        color: #344054 !important;
        font-size: 13px !important;
        font-weight: 600 !important;
    }}

    div[data-baseweb="input"] {{
        background: rgba(255, 255, 255, 0.98) !important;
        border: 1px solid #D0D5DD !important;
        border-radius: 10px !important;
        min-height: 44px !important;
        box-shadow: inset 0 1px 2px rgba(16, 24, 40, 0.02);
    }}

    div[data-baseweb="input"]:focus-within {{
        border: 1px solid #1479E8 !important;
        box-shadow: 0 0 0 3px rgba(20, 121, 232, 0.12) !important;
    }}

    div[data-baseweb="input"] input {{
        color: #101828 !important;
        background: #FFFFFF !important;
        font-family: 'Inter', sans-serif !important;
    }}

    [data-testid="stTextInput"] > div {{
        background: #FFFFFF !important;
        border-radius: 10px !important;
    }}

    [data-testid="stTextInput"] input {{
        background: #FFFFFF !important;
        color: #101828 !important;
        -webkit-text-fill-color: #101828 !important;
    }}

    [data-testid="stTextInput"] input::placeholder {{
        color: #667085 !important;
    }}

    div[data-baseweb="tab-list"] {{
        gap: 8px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.3);
    }}

    button[data-baseweb="tab"] {{
        border-radius: 12px 12px 0 0;
        color: #475467;
        font-weight: 700;
        padding: 10px 14px;
    }}

    button[data-baseweb="tab"][aria-selected="true"] {{
        color: #0B5BC2;
        background: rgba(20, 121, 232, 0.08);
    }}

    [data-testid="stMetric"] {{
        background: rgba(255, 255, 255, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 14px;
    }}

    [data-testid="stTextInput"] > div:focus-within {{
        border: 1px solid #1479E8 !important;
        box-shadow: 0 0 0 3px rgba(20, 121, 232, 0.12) !important;
    }}

    div[data-baseweb="select"] > div {{
        background: rgba(255, 255, 255, 0.95) !important;
        border: 1px solid #D0D5DD !important;
        border-radius: 10px !important;
        min-height: 44px !important;
    }}

    div[data-baseweb="select"] span {{
        color: #101828 !important;
        font-family: 'Inter', sans-serif !important;
    }}

    .stButton button {{
        width: 100%;
        background: linear-gradient(135deg, #1479E8 0%, #0B5BC2 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 12px !important;
        min-height: 48px !important;
        font-family: 'Plus Jakarta Sans', 'Manrope', sans-serif !important;
        font-size: 14px !important;
        font-weight: 700 !important;
        letter-spacing: 0.2px;
        box-shadow: 0 12px 24px rgba(20, 121, 232, 0.18) !important;
        transition: all 0.2s ease;
    }}

    .stButton button:hover {{
        background: linear-gradient(135deg, #0F66D0 0%, #0A4FAF 100%) !important;
        transform: translateY(-1px);
        box-shadow: 0 16px 28px rgba(20, 121, 232, 0.24) !important;
    }}

    [data-testid="stFileUploader"] section {{
        background: rgba(255, 255, 255, 0.9);
        border: 1px solid rgba(208, 213, 221, 0.9);
        border-radius: 12px;
    }}

    [data-testid="stImage"] img {{
        border-radius: 12px !important;
        object-fit: cover !important;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
    }}

    div[data-testid="stAlert"] {{
        border-radius: 12px !important;
        font-size: 13px;
        border: 1px solid rgba(15, 23, 42, 0.08);
    }}

    .valuation-card {{
        background: linear-gradient(135deg, rgba(240, 247, 255, 0.98), rgba(255, 255, 255, 1));
        border: 1px solid rgba(125, 211, 252, 0.35);
        border-radius: 18px;
        padding: 22px;
        margin-top: 12px;
        margin-bottom: 15px;
        box-shadow: 0 12px 26px rgba(14, 116, 144, 0.08);
    }}

    .valuation-label {{
        font-size: 12px;
        font-weight: 700;
        color: #475467;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }}

    .valuation-price {{
        font-size: 32px;
        font-weight: 800;
        color: #1479E8;
        margin-top: 6px;
    }}

    .valuation-note {{
        font-size: 12px;
        color: #475467;
        margin-top: 4px;
        font-weight: 600;
    }}

    .summary-item {{
        padding: 14px 0;
        border-bottom: 1px solid rgba(234, 236, 240, 0.85);
    }}

    .summary-label {{
        font-size: 12px;
        color: #475467;
        margin-bottom: 3px;
        font-weight: 700;
    }}

    .summary-value {{
        font-size: 15px;
        color: #101828;
        font-weight: 600;
    }}

    .footer {{
        text-align: center;
        color: #475467;
        font-size: 12px;
        margin-top: 35px;
        padding-top: 20px;
        border-top: 1px solid rgba(234, 236, 240, 0.9);
        font-weight: 600;
    }}

    @media (max-width: 768px) {{
        .block-container {{
            padding-left: 12px !important;
            padding-right: 12px !important;
            padding-top: 12px !important;
            max-width: 100% !important;
        }}

        .topbar {{
            flex-direction: column !important;
            align-items: flex-start !important;
            gap: 10px !important;
            padding: 12px 14px !important;
        }}

        .top-links {{
            display: none !important;
        }}

        .hero-shell {{
            grid-template-columns: 1fr !important;
            gap: 14px !important;
        }}

        .metric-grid {{
            grid-template-columns: 1fr !important;
            gap: 12px !important;
        }}

        .main-title {{
            font-size: 2.2rem !important;
            letter-spacing: -1.5px !important;
        }}

        .subtitle {{
            font-size: 14px !important;
        }}

        .stButton button {{
            min-height: 52px !important;
            font-size: 15px !important;
        }}

        div[data-testid="stVerticalBlockBorderWrapper"] {{
            padding: 14px !important;
            border-radius: 16px !important;
        }}

        .stRadio > div {{
            flex-direction: column !important;
            align-items: flex-start !important;
            gap: 8px !important;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.25rem;
            overflow-x: auto;
            flex-wrap: nowrap;
        }}

        .stTabs [data-baseweb="tab"] {{
            white-space: nowrap;
            padding: 0.5rem 0.65rem;
        }}

        .stTextInput input, .stNumberInput input {{
            font-size: 16px !important;
        }}
    }}

    .st-key-dark_glass_theme {{
        width: 100%;
        display: flex;
        justify-content: flex-end;
        margin-bottom: 2px;
    }}

    .topbar {{
        min-height: 66px;
        padding: 12px 18px;
        border-radius: 20px;
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.22);
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.07);
    }}

    .top-context {{
        display: flex;
        align-items: center;
        gap: 10px;
        color: #475569;
        font-size: 0.83rem;
        font-weight: 700;
    }}

    .top-context-kicker {{
        color: #0f766e;
        font-size: 0.69rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }}

    .top-context-divider {{
        width: 1px;
        height: 18px;
        background: rgba(100, 116, 139, 0.35);
    }}

    .hero-shell {{
        position: relative;
        isolation: isolate;
        overflow: hidden;
        grid-template-columns: minmax(0, 1.45fr) minmax(270px, 0.8fr);
        gap: 18px;
        padding: 24px;
        border: 1px solid rgba(148, 212, 202, 0.24);
        border-radius: 28px;
        background:
            radial-gradient(circle at 8% 2%, rgba(16, 185, 129, 0.2), transparent 36%),
            radial-gradient(circle at 94% 76%, rgba(59, 130, 246, 0.18), transparent 34%),
            linear-gradient(120deg, #0b172a 0%, #123149 62%, #104b49 100%);
        box-shadow: 0 24px 54px rgba(15, 35, 52, 0.2);
    }}

    .hero-shell::before {{
        content: "";
        position: absolute;
        z-index: 0;
        top: -190px;
        right: -120px;
        width: 430px;
        height: 430px;
        border: 1px solid rgba(192, 255, 233, 0.12);
        border-radius: 50%;
        box-shadow: 0 0 0 34px rgba(192, 255, 233, 0.025), 0 0 0 72px rgba(192, 255, 233, 0.02);
        pointer-events: none;
        animation: studio-orbit 26s linear infinite;
    }}

    .hero-shell > * {{
        position: relative;
        z-index: 1;
    }}

    .hero-copy {{
        padding: 8px 10px 6px;
        border: 0;
        background: transparent;
        box-shadow: none;
        color: #f8fafc;
        animation: studio-arrive 650ms ease both;
    }}

    .hero-copy .brand {{
        color: #8fe6c6;
        letter-spacing: 0.16em;
    }}

    .main-title {{
        max-width: 760px;
        margin: 0 0 12px;
        font-size: clamp(2.45rem, 4.4vw, 4rem);
        line-height: 1.02;
        letter-spacing: -0.055em;
        background-image: linear-gradient(115deg, #ffffff 12%, #d7fff1 58%, #9debd3 100%);
    }}

    .hero-accent {{
        background: linear-gradient(90deg, #8ff0cb, #8bc7ff);
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}

    .hero-copy .subtitle {{
        max-width: 680px;
        margin-bottom: 22px;
        color: #c7d7e3;
        font-size: 0.98rem;
        font-weight: 500;
    }}

    .hero-copy .badge {{
        border-color: rgba(191, 255, 233, 0.18);
        background: rgba(255, 255, 255, 0.09);
        color: #d7fff1;
        backdrop-filter: blur(8px);
    }}

    .hero-copy .metric-card {{
        padding: 15px 15px 14px;
        border-color: rgba(255, 255, 255, 0.13);
        background: rgba(255, 255, 255, 0.075);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.07);
    }}

    .hero-copy .metric-label {{
        margin-bottom: 8px;
        color: #a9c1d0;
        letter-spacing: 0.1em;
    }}

    .hero-copy .metric-value {{
        color: #ffffff;
        letter-spacing: -0.04em;
    }}

    .hero-copy .metric-trend {{
        border-color: rgba(110, 231, 183, 0.16);
        background: rgba(16, 185, 129, 0.12);
        color: #a8f0d0;
        line-height: 1.35;
    }}

    .showcase-card {{
        min-height: 100%;
        padding: 22px;
        border-color: rgba(255, 255, 255, 0.17);
        background: linear-gradient(150deg, rgba(255,255,255,.12), rgba(15,23,42,.22));
        box-shadow: inset 0 1px 0 rgba(255,255,255,.1);
        backdrop-filter: blur(16px);
        animation: studio-arrive 760ms ease both;
    }}

    .showcase-card .mini-label {{
        color: #a9d8d1;
        letter-spacing: 0.13em;
    }}

    .showcase-card .mini-title {{
        max-width: 320px;
        font-size: clamp(1.55rem, 2.3vw, 2.1rem);
        line-height: 1.12;
        letter-spacing: -0.045em;
    }}

    .showcase-card .mini-copy {{
        color: #c6d6df;
        font-size: 0.86rem;
    }}

    .mini-stats {{
        gap: 10px;
    }}

    .mini-box {{
        min-width: 0;
    }}

    .mini-box .mini-number {{
        color: #d9fff1;
        font-size: 1.08rem;
        overflow-wrap: anywhere;
    }}

    .mini-box .mini-text {{
        color: #a9c1d0;
        font-size: 0.63rem;
        line-height: 1.4;
    }}

    @keyframes studio-arrive {{
        from {{ opacity: 0; transform: translateY(12px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    @keyframes studio-orbit {{
        from {{ transform: rotate(0deg); }}
        to {{ transform: rotate(360deg); }}
    }}

    @media (max-width: 768px) {{
        .topbar {{
            flex-direction: row !important;
            align-items: center !important;
            justify-content: space-between !important;
            gap: 8px !important;
            padding: 11px 13px !important;
        }}

        .top-context {{
            display: none;
        }}

        .hero-shell {{
            gap: 12px !important;
            padding: 16px !important;
            border-radius: 22px;
        }}

        .hero-copy {{
            padding: 5px 3px !important;
        }}

        .showcase-card {{
            min-height: 190px;
        }}

        .hero-shell::before {{
            top: -150px;
            right: -170px;
            width: 300px;
            height: 300px;
        }}
    }}

    @media (prefers-reduced-motion: reduce) {{
        .hero-shell::before, .hero-copy, .showcase-card, .metric-card {{
            animation: none !important;
        }}
    }}

    {dark_theme_css}

    </style>
    """,
    unsafe_allow_html=True
)

from ui_styles import inject_button_visibility_css
inject_button_visibility_css()

# ============================================================
# HEADER
# ============================================================

if usd_inr_rate is not None:
    median_dataset_price = pd.to_numeric(
        source_data["price"],
        errors="coerce",
    ).median()
    median_dataset_price_label = (
        format_indian_rupees(float(median_dataset_price) * usd_inr_rate)
        if pd.notna(median_dataset_price)
        else "Not available"
    )
    exchange_rate_label = (
        f"1 USD = ₹{usd_inr_rate:,.2f} · updated {exchange_rate_updated_at}"
    )
else:
    median_dataset_price_label = "Not available"
    exchange_rate_label = "USD-to-INR rate unavailable"

dataset_demand_label = f"{len(source_data):,}"
dataset_growth_label = "N/A"
growth_period_label = "No dated trend"
if {"year", "price"}.issubset(source_data.columns):
    growth_data = source_data[["year", "price"]].copy()
    growth_data["year"] = pd.to_numeric(growth_data["year"], errors="coerce")
    growth_data["price"] = pd.to_numeric(growth_data["price"], errors="coerce")
    yearly_medians = (
        growth_data.dropna(subset=["year", "price"])
        .groupby("year")["price"]
        .median()
        .sort_index()
    )
    if len(yearly_medians) >= 2:
        first_year = float(yearly_medians.index[0])
        last_year = float(yearly_medians.index[-1])
        first_median = float(yearly_medians.iloc[0])
        last_median = float(yearly_medians.iloc[-1])
        if last_year > first_year and first_median > 0 and last_median > 0:
            annualized_growth = (
                (last_median / first_median) ** (1 / (last_year - first_year)) - 1
            ) * 100
            dataset_growth_label = f"{annualized_growth:+.1f}%"
            growth_period_label = (
                f"Dataset median CAGR · {first_year:.0f}–{last_year:.0f}"
            )

render_user_navbar()

st.markdown(
    '''
    <div class="topbar">
        <div class="brand-mark">
            <span class="brand-badge">🏠</span>
            <span>AI Estate</span>
        </div>
        <div class="top-context">
            <span class="top-context-kicker">Property studio</span>
            <span class="top-context-divider"></span>
            <span>Value · Location · Potential</span>
        </div>
        <div class="status-pill"><span class="status-dot"></span>Live model</div>
    </div>
    ''',
    unsafe_allow_html=True
)
if exchange_rate_error:
    st.warning(
        f"{exchange_rate_error} India-local property estimates and INR financial "
        "calculations remain available; only features that convert USD data are affected."
    )
else:
    st.caption(
        f"Latest published exchange rate: {exchange_rate_label} "
        "· Source: ExchangeRate-API"
    )

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] .st-key-nav_home_btn button,
    [data-testid="stAppViewContainer"] .st-key-logout_btn button {
        box-sizing: border-box;
        width: 100% !important;
        min-width: 0 !important;
        min-height: 46px !important;
        padding: 0.35rem 0.25rem !important;
        border-radius: 14px !important;
        font-size: 0.78rem !important;
        white-space: nowrap !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    [data-testid="stAppViewContainer"] .st-key-nav_home_btn button {
        background: linear-gradient(135deg, #176b68, #164f62) !important;
        border: 1px solid rgba(148, 212, 202, 0.35) !important;
    }
    [data-testid="stAppViewContainer"] .st-key-logout_btn button {
        background: linear-gradient(135deg, #2879e8, #1656b9) !important;
        border: 1px solid rgba(153, 200, 255, 0.38) !important;
    }
    [data-testid="stAppViewContainer"] .st-key-nav_home_btn button [data-testid="stMarkdownContainer"] p,
    [data-testid="stAppViewContainer"] .st-key-logout_btn button [data-testid="stMarkdownContainer"] p {
        margin: 0;
        width: 100%;
        overflow: hidden;
        font-size: 0.78rem !important;
        line-height: 1.2;
        text-align: center;
        text-overflow: clip;
        white-space: nowrap !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    @media (max-width: 768px) {
        [data-testid="stAppViewContainer"] .st-key-nav_home_btn button,
        [data-testid="stAppViewContainer"] .st-key-logout_btn button {
            min-height: 42px !important;
            padding: 0.25rem 0.15rem !important;
            font-size: 0.7rem !important;
        }
        [data-testid="stAppViewContainer"] .st-key-nav_home_btn button [data-testid="stMarkdownContainer"] p,
        [data-testid="stAppViewContainer"] .st-key-logout_btn button [data-testid="stMarkdownContainer"] p {
            font-size: 0.7rem !important;
        }
        .topbar {
            flex-direction: row !important;
            align-items: center !important;
            justify-content: space-between !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

has_home_records = not source_data.empty
hero_record_value = f"{len(source_data):,}" if has_home_records else "Manual"
hero_record_note = (
    "Properties in your local dataset"
    if has_home_records
    else "No sample record is required"
)
hero_showcase_label = (
    "DATASET MEDIAN VALUE"
    if has_home_records
    else "YOUR VALUATION STUDIO"
)
hero_showcase_title = (
    median_dataset_price_label
    if has_home_records
    else "Your next estimate starts here"
)
hero_showcase_copy = (
    "Local property prices shown in INR; this dataset median is not a live valuation."
    if has_home_records
    else "Enter your home's details below. Manual valuation is ready even without local sample records."
)
hero_first_stat = dataset_demand_label if has_home_records else "Home + land"
hero_first_stat_label = "Local records" if has_home_records else "Valuation paths"
hero_second_stat = dataset_growth_label if has_home_records else (
    "GPS" if usd_inr_rate is not None else "Ready"
)
hero_second_stat_label = growth_period_label if has_home_records else (
    "Location-aware search" if usd_inr_rate is not None else "Location + valuation"
)

st.markdown(
    f"""
    <div class="hero-shell">
        <div class="hero-copy">
            <div class="brand">AI • YOUR PROPERTY STUDIO</div>
            <h1 class="main-title">Make your next move<br><span class="hero-accent">with clarity.</span></h1>
            <div class="subtitle">
                Explore a property's value, location, and potential in one personal workspace.
            </div>
            <div class="badge-container">
                <span class="badge">Instant property estimate</span>
                <span class="badge">Location-aware search</span>
                <span class="badge">Market insights</span>
            </div>
            <div class="metric-grid">
                <div class="metric-card">
                    <span class="metric-label">{'Properties indexed' if has_home_records else 'Valuation mode'}</span>
                    <span class="metric-value">{hero_record_value}</span>
                    <span class="metric-trend">{hero_record_note}</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Estimate range</span>
                    <span class="metric-value">90%</span>
                    <span class="metric-trend">Held-out residual estimate</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Exchange rate</span>
                    <span class="metric-value">{f"₹{usd_inr_rate:,.2f}" if usd_inr_rate is not None else "Unavailable"}</span>
                    <span class="metric-trend">INR per USD</span>
                </div>
            </div>
        </div>
        <div class="showcase-card">
            <div>
                <div class="mini-label">{hero_showcase_label}</div>
                <div class="mini-title">{hero_showcase_title}</div>
                <div class="mini-copy">{hero_showcase_copy}</div>
            </div>
            <div class="mini-stats">
                <div class="mini-box">
                    <span class="mini-number">{hero_first_stat}</span>
                    <span class="mini-text">{hero_first_stat_label}</span>
                </div>
                <div class="mini-box">
                    <span class="mini-number">{hero_second_stat}</span>
                    <span class="mini-text">{hero_second_stat_label}</span>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# MAIN LAYOUT
# ============================================================

left_column, right_column = st.columns(
    [1.65, 1],
    gap="large"
)


# ============================================================
# LEFT COLUMN
# ============================================================

with left_column:

    # PROPERTY DETAILS

    with st.container(border=True):

        st.markdown(
            '<div class="section-title">Property Information</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">'
            'Choose the asset type and enter its details below.'
            '</div>',
            unsafe_allow_html=True
        )

        asset_type = st.radio(
            "Asset type",
            options=["Home", "Land"],
            horizontal=True,
            key="asset_type",
            on_change=clear_live_listing_selection,
        )

        if asset_type == "Home":
            requested_listing = st.session_state.pop(
                "_requested_nearby_listing",
                None,
            )
            if data.empty:
                property_key = "Manual property entry"
                selected_property = pd.Series(
                    {
                        "id": None,
                        "price": 0.0,
                        "sqft_living": 1450.0,
                        "bedrooms": 3.0,
                        "bathrooms": 2.0,
                        "house_age": 0.0,
                        "location_score": 5.0,
                        "lat": None,
                        "long": None,
                        "area_name": "Bengaluru",
                        "city": "Bengaluru",
                    }
                )
                source_identifier = None
                dataset_identifier = "manual-entry"
                property_label = property_key
                st.caption(
                    "No local home records are loaded. Enter property details "
                    "manually below to get a valuation."
                )
            else:
                property_options = [
                    format_home_property_option(row_key)
                    for row_key in data["_row_key"]
                ]
                if requested_listing and requested_listing[0] == "Home":
                    st.session_state["home_property_record"] = property_options[
                        requested_listing[1]
                    ]
                property_key = st.selectbox(
                    "Property record",
                    options=property_options,
                    key="home_property_record",
                    on_change=clear_live_listing_selection,
                )
                row_position = property_options.index(property_key)
                selected_property = data.iloc[row_position]
                source_identifier = selected_property.get("id")
                if pd.isna(source_identifier):
                    dataset_identifier = f"row-{row_position + 1}"
                else:
                    dataset_identifier = normalize_property_id(source_identifier)
                property_label = property_key
        else:
            land_property_options = [
                (
                    f"Record {row_key + 1} • "
                    f"{land_df.iloc[row_key]['area_name']}, "
                    f"{land_df.iloc[row_key]['city']}"
                )
                for row_key in land_df["_row_key"]
            ]
            requested_listing = st.session_state.pop(
                "_requested_nearby_listing",
                None,
            )
            if requested_listing and requested_listing[0] == "Land":
                st.session_state["land_property_record"] = (
                    land_property_options[requested_listing[1]]
                )
            property_key = st.selectbox(
                "Property record",
                options=land_property_options,
                key="land_property_record",
                on_change=clear_live_listing_selection,
            )
            row_position = land_property_options.index(property_key)
            selected_property = land_df.iloc[row_position]
            source_identifier = selected_property.get("id")
            if pd.isna(source_identifier):
                source_identifier = None
            dataset_identifier = f"land-row-{row_position + 1}"
            property_label = property_key

            if st.session_state.get("_land_form_record_key") != property_key:
                form_defaults = {
                    "land_plot_area": max(
                        1.0,
                        float(selected_property["plot_area_sqft"]),
                    ),
                    "land_frontage_width": float(
                        selected_property["frontage_width_ft"]
                    ),
                    "land_zoning": str(selected_property["zoning_category"]),
                    "land_topography": str(
                        selected_property["topography_type"]
                    ),
                    "land_soil_type": str(selected_property["soil_type"]),
                    "land_road_width": float(selected_property["road_width_ft"]),
                    "land_access_road_type": str(
                        selected_property["access_road_type"]
                    ),
                    "land_distance_to_main_road": float(
                        selected_property["distance_to_main_road_m"]
                    ),
                    "land_fsi_far_ratio": float(
                        selected_property["fsi_far_ratio"]
                    ),
                    "land_corner_plot": bool(
                        selected_property["corner_plot_flag"]
                    ),
                    "land_utilities_available": bool(
                        selected_property["water_power_utility_access"]
                    ),
                    "location_score_input": max(
                        2,
                        min(
                            10,
                            int(round(float(selected_property["location_score"]))),
                        ),
                    ),
                }
                st.session_state.update(form_defaults)
                st.session_state["_land_form_record_key"] = property_key
# ============================================================
# GPS LOCATION
# ============================================================

active_property_key = f"{asset_type}:{property_key}"
if (
    st.session_state.get("_active_property_key") != active_property_key
    or (
        asset_type == "Home"
        and "home_area_input" not in st.session_state
    )
):
    st.session_state["_active_property_key"] = active_property_key
    selected_live_listing = st.session_state.get("_selected_live_listing")
    if not selected_live_listing:
        persisted_location = st.session_state.get(
            "property_location_records", {}
        ).get(active_property_key)
        if persisted_location:
            latitude_value = _coordinate_or_none(
                persisted_location.get("latitude")
            )
            longitude_value = _coordinate_or_none(
                persisted_location.get("longitude"),
                longitude=True,
            )
            if latitude_value is None or longitude_value is None:
                latitude_value = longitude_value = None
            st.session_state.selected_lat = latitude_value
            st.session_state.selected_lon = longitude_value
        else:
            latitude_value = _coordinate_or_none(
                selected_property.get("lat", selected_property.get("latitude"))
            )
            longitude_value = _coordinate_or_none(
                selected_property.get("long", selected_property.get("longitude")),
                longitude=True,
            )
            if latitude_value is None or longitude_value is None:
                latitude_value = longitude_value = None
            st.session_state.selected_lat = latitude_value
            st.session_state.selected_lon = longitude_value
        selected_area = selected_property.get("area_name")
        if pd.notna(selected_area) and str(selected_area).strip():
            city = str(selected_property.get("city", "")).strip()
            address = str(
                selected_property.get(
                    "land_address",
                    f"{selected_area}, {city}".strip(", "),
                )
            )
            st.session_state.location_query = address
            st.session_state.selected_location_label = address
            st.session_state.selected_location_source = (
                "Property record coordinates"
                if st.session_state.selected_lat is not None
                else "Locality only; property coordinates unavailable"
            )
            st.session_state.selected_location_details = get_location_details(
                None, fallback_area=f"{selected_area}, {city}".strip(", ")
            )
        else:
            st.session_state.location_query = "Selected property location"
            st.session_state.selected_location_label = "Selected property location"
            st.session_state.selected_location_source = (
                "Property record coordinates"
                if st.session_state.selected_lat is not None
                else "Coordinates unavailable"
            )
            st.session_state.selected_location_details = get_location_details(None)
        if asset_type == "Home":
            st.session_state.home_area_input = float(selected_property["sqft_living"])
            st.session_state.home_bedrooms_input = int(
                round(float(selected_property["bedrooms"]))
            )
            st.session_state.home_bathrooms_input = float(
                selected_property["bathrooms"]
            )
            st.session_state.home_age_input = int(
                round(float(selected_property["house_age"]))
            )
    elif asset_type == "Home":
        st.session_state.home_area_input = float(
            selected_live_listing.get("square_feet") or 0
        )
        st.session_state.home_bedrooms_input = int(
            round(float(selected_live_listing.get("bedrooms") or 0))
        )
        st.session_state.home_bathrooms_input = float(
            selected_live_listing.get("bathrooms") or 0
        )
        st.session_state.home_age_input = 0

st.markdown("**Find an area or use your current location**")
st.caption(
    "Search by area, city, ZIP code, or address, or use your device location. "
    "If access is blocked, the selected area remains active."
)

gps_data = browser_geolocation(
    key="ai_estate_browser_geolocation",
    default={"status": "idle"},
)
if isinstance(gps_data, dict) and gps_data.get("status") == "success":
    latitude = gps_data.get("latitude")
    longitude = gps_data.get("longitude")
    request_id = gps_data.get("request_id")
    current_coords = (latitude, longitude)
    if (
        latitude is not None
        and longitude is not None
        and request_id != st.session_state.get("_last_gps_request_id")
    ):
        if (
            -90 <= float(latitude) <= 90
            and -180 <= float(longitude) <= 180
        ):
            st.session_state["_last_gps_request_id"] = request_id
            st.session_state.last_gps_coords = current_coords
            st.session_state.selected_lat = float(latitude)
            st.session_state.selected_lon = float(longitude)
            st.session_state["micro_location_lookup"] = None
            st.session_state["micro_location_status"] = "not_calculated"
            st.session_state.location_query = "Current location"
            st.session_state.selected_location_label = "Current GPS location"
            st.session_state.selected_location_source = "Device GPS"
            st.session_state.selected_location_details = get_location_details(None)
            st.session_state.setdefault("property_location_records", {})[
                active_property_key
            ] = {
                "latitude": float(latitude),
                "longitude": float(longitude),
                "label": "Device GPS location",
                "source": "Device GPS",
            }

            try:
                geolocator = Nominatim(user_agent="ai_estate_property_valuation")
                address = geolocator.reverse(
                    (latitude, longitude), language="en", timeout=10
                )
                if address:
                    st.session_state.location_query = address.address
                    st.session_state.selected_location_label = address.address
                    st.session_state.selected_location_details = get_location_details(
                        address
                    )
            except Exception as error:
                st.warning(
                    "GPS coordinates were detected, but reverse address lookup "
                    f"failed: {error}"
                )
            st.success("Current device location detected and applied.")
    elif (
        latitude is not None
        and longitude is not None
        and not (-90 <= float(latitude) <= 90 and -180 <= float(longitude) <= 180)
    ):
        st.error("The browser returned coordinates outside the valid range.")
elif isinstance(gps_data, dict) and gps_data.get("status") == "error":
    st.warning(
        f"{gps_data.get('message', 'Location access failed')} "
        "Search or enter the property's address/coordinates manually."
    )

location = st.text_input(
    "Area, neighborhood or ZIP",
    key="location_query",
    placeholder="City, neighborhood, ZIP code or address"
)
location_details_for_input = st.session_state.get("selected_location_details") or {}
if asset_type == "Land":
    typed_location_parts_for_input = [
        part.strip()
        for part in str(location or "").split(",")
        if part.strip()
    ]
    location_city_for_input = first_location_text(
        location_details_for_input.get("city"),
        typed_location_parts_for_input[-1] if typed_location_parts_for_input else None,
        selected_property.get("city"),
    )
else:
    location_city_for_input = first_location_text(
        location_details_for_input.get("city"),
        location_details_for_input.get("area"),
    )
if not location_city_for_input:
    st.error(
        "Select a city or area with Find area, or enter one in the manual location "
        "form before estimating."
    )

if st.button("Find area"):
    if location.strip():
        try:
            result = geocode_property_address(location)
            if result:
                result_latitude, result_longitude, result_address, address_parts = result
                st.session_state.selected_lat = result_latitude
                st.session_state.selected_lon = result_longitude
                st.session_state.selected_location_label = result_address
                st.session_state.selected_location_source = "Address search result"
                st.session_state.selected_location_details = get_location_details(
                    {"address": address_parts}
                )
                st.session_state.setdefault("property_location_records", {})[
                    active_property_key
                ] = {
                    "latitude": result_latitude,
                    "longitude": result_longitude,
                    "label": result_address,
                    "source": "Address search result",
                }
                st.session_state.last_gps_coords = None
                st.session_state["micro_location_lookup"] = None
                st.session_state["micro_location_status"] = "not_calculated"
                st.success(
                    "Address geocoded and coordinates saved for this property. "
                    "The matched pin may represent a street/address match, not a "
                    "surveyed plot boundary; verify it before relying on nearby results."
                )
            else:
                st.warning(
                    "Address was not found. Enter city/locality manually and add "
                    "property coordinates if known. No city-center pin was substituted."
                )
        except (RuntimeError, ValueError) as error:
            logger.warning("Property address search failed: %s", error)
            st.warning(
                "Location search is temporarily unavailable. Enter the city and "
                "locality manually below, or enter property coordinates if known. "
                "Valuation can continue with local rates without coordinates."
            )

with st.expander("Enter location manually"):
    manual_col1, manual_col2 = st.columns(2)
    with manual_col1:
        manual_city = st.text_input("City / town", key="manual_location_city")
        manual_locality = st.text_input(
            "Locality / neighborhood (optional)",
            key="manual_location_locality",
        )
        manual_state = st.text_input("State", key="manual_location_state")
    with manual_col2:
        manual_latitude = st.text_input(
            "Latitude (optional)",
            key="manual_location_latitude",
            help="Leave both coordinates blank if they are unavailable.",
        )
        manual_longitude = st.text_input(
            "Longitude (optional)",
            key="manual_location_longitude",
        )
    if st.button("Use manual location", key="apply_manual_location"):
        if not manual_city.strip():
            st.error("Enter a city or town to use the manual location.")
        elif bool(manual_latitude.strip()) != bool(manual_longitude.strip()):
            st.error("Enter both latitude and longitude, or leave both blank.")
        else:
            manual_coordinates = None
            if manual_latitude.strip():
                try:
                    manual_coordinates = (
                        float(manual_latitude),
                        float(manual_longitude),
                    )
                except (TypeError, ValueError, OverflowError):
                    st.error("Latitude and longitude must be numeric.")
                else:
                    if (
                        not all(math.isfinite(value) for value in manual_coordinates)
                        or not -90 <= manual_coordinates[0] <= 90
                        or not -180 <= manual_coordinates[1] <= 180
                    ):
                        st.error("Enter valid latitude and longitude coordinates.")
                        manual_coordinates = None
            if not manual_latitude.strip() or manual_coordinates:
                manual_area = manual_locality.strip()
                st.session_state["selected_location_details"] = {
                    "area": manual_area,
                    "city": manual_city.strip(),
                    "state": manual_state.strip(),
                    "road": "",
                    "postcode": "",
                    "country": "India",
                }
                st.session_state["selected_location_label"] = ", ".join(
                    part for part in (manual_area, manual_city.strip(), manual_state.strip())
                    if part
                )
                st.session_state["selected_location_source"] = (
                    "Manual location entry"
                )
                st.session_state["selected_lat"] = (
                    manual_coordinates[0] if manual_coordinates else None
                )
                st.session_state["selected_lon"] = (
                    manual_coordinates[1] if manual_coordinates else None
                )
                st.session_state.setdefault("property_location_records", {})[
                    active_property_key
                ] = {
                    "latitude": manual_coordinates[0] if manual_coordinates else None,
                    "longitude": manual_coordinates[1] if manual_coordinates else None,
                    "label": st.session_state["selected_location_label"],
                    "source": "Manual location entry",
                }
                st.session_state.pop("_broker_listings_search_coordinates", None)
                st.session_state.pop("_broker_listings_search_label", None)
                st.session_state["micro_location_lookup"] = None
                st.session_state["micro_location_status"] = (
                    "not_calculated" if manual_coordinates else "unavailable"
                )
                st.session_state.pop("_location_score_coordinates", None)
                st.success(
                    "Manual location applied. " +
                    (
                        "OSM amenities can be checked for the supplied coordinates."
                        if manual_coordinates
                        else "No coordinates supplied; amenity scoring is unavailable, "
                        "but land valuation can continue."
                    )
                )

selected_coordinates = get_valid_selected_coordinates()
if selected_coordinates is not None:
    st.markdown("**Selected Location on Map**")
    location_label = str(
        st.session_state.get(
            "selected_location_label",
            st.session_state.location_query,
        )
    )
    location_source = str(
        st.session_state.get("selected_location_source", "Selected location")
    )
    location_details = st.session_state.get(
        "selected_location_details",
        get_location_details(None),
    )
    latitude, longitude = selected_coordinates
    map_controls_col1, map_controls_col2 = st.columns(2)
    with map_controls_col1:
        broker_map_radius_km = st.select_slider(
            "Nearby property radius",
            options=[1.5, 3.0, 5.0, 10.0, 20.0],
            value=5.0,
            format_func=lambda value: f"{value:.1f} km",
            key="location_map_broker_radius_km",
        )
    with map_controls_col2:
        broker_map_listing_filter = st.selectbox(
            "Show broker listings",
            ["All", "For Sale", "For Rent"],
            key="location_map_broker_listing_filter",
        )

    import broker_manager

    nearby_broker_listings = broker_manager.get_nearby_broker_listings(
        latitude,
        longitude,
        radius_km=broker_map_radius_km,
    )
    sale_count = sum(
        "sale" in str(item.get("listing_type", "")).casefold()
        for item in nearby_broker_listings
    )
    rent_count = sum(
        "rent" in str(item.get("listing_type", "")).casefold()
        for item in nearby_broker_listings
    )
    if broker_map_listing_filter == "For Sale":
        map_broker_listings = [
            item
            for item in nearby_broker_listings
            if "sale" in str(item.get("listing_type", "")).casefold()
        ]
    elif broker_map_listing_filter == "For Rent":
        map_broker_listings = [
            item
            for item in nearby_broker_listings
            if "rent" in str(item.get("listing_type", "")).casefold()
        ]
    else:
        map_broker_listings = nearby_broker_listings

    st.caption(
        f"Active broker listings within {broker_map_radius_km:.1f} km: "
        f"{sale_count} for sale · {rent_count} for rent."
    )
    if not map_broker_listings:
        st.info(
            f"No active broker listings found for {broker_map_listing_filter.lower()} "
            f"within {broker_map_radius_km:.1f} km of this location."
        )

    location_map = folium.Map(
        location=[
            latitude,
            longitude,
        ],
        zoom_start=15,
        tiles=None,
        control_scale=True,
    )
    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Tiles © Esri",
        name="Satellite imagery",
        show=True,
    ).add_to(location_map)
    folium.TileLayer(
        "OpenStreetMap",
        name="Street map",
        show=False,
    ).add_to(location_map)
    folium.Circle(
        [latitude, longitude],
        radius=broker_map_radius_km * 1000,
        color="#10b981",
        weight=1.5,
        fill=False,
        tooltip=f"Nearby property search radius: {broker_map_radius_km:.1f} km",
    ).add_to(location_map)
    folium.Marker(
        location=[
            latitude,
            longitude,
        ],
        tooltip=location_label,
        popup=location_label,
        icon=folium.Icon(color="blue", icon="home", prefix="fa"),
    ).add_to(location_map)

    map_bounds = [[latitude, longitude]]
    for listing in map_broker_listings:
        listing_latitude = float(listing["latitude"])
        listing_longitude = float(listing["longitude"])
        listing_type = str(
            listing.get("listing_type", "Availability not specified")
        )
        if "sale" in listing_type.casefold():
            marker_color = "green"
        elif "rent" in listing_type.casefold():
            marker_color = "purple"
        else:
            marker_color = "gray"
        listing_title = escape(str(listing.get("title", "Broker property")))
        listing_address = escape(
            ", ".join(
                str(value).strip()
                for value in (
                    listing.get("address"),
                    listing.get("city"),
                    listing.get("pincode"),
                )
                if value
            )
        )
        listing_popup = (
            f"<b>{listing_title}</b><br>"
            f"{escape(listing_type)} · "
            f"{escape(format_indian_rupees(float(listing.get('price_inr', 0))))}<br>"
            f"{listing_address}<br>"
            f"{listing.get('bedrooms', 'N/A')} BHK · "
            f"{float(listing.get('area_sqft', 0)):,.0f} sq.ft.<br>"
            f"{listing.get('distance_km', 0):.2f} km away"
        )
        folium.Marker(
            [listing_latitude, listing_longitude],
            tooltip=f"{listing_type}: {listing_title}",
            popup=folium.Popup(listing_popup, max_width=320),
            icon=folium.Icon(color=marker_color, icon="home", prefix="fa"),
        ).add_to(location_map)
        map_bounds.append([listing_latitude, listing_longitude])

    if len(map_bounds) > 1:
        location_map.fit_bounds(map_bounds)
    folium.LayerControl(collapsed=True).add_to(location_map)
    st_folium(
        location_map,
        height=360,
        use_container_width=True,
        returned_objects=[],
    )
    maps_url = f"https://www.google.com/maps?q={latitude:.6f},{longitude:.6f}"
    st.markdown(
        f"**Area / neighborhood:** {escape(str(location_details.get('area') or 'Not available'))}  \n"
        f"**City / town:** {escape(str(location_details.get('city') or 'Not available'))}  \n"
        f"**Road / street:** {escape(str(location_details.get('road') or 'Not available'))}  \n"
        f"**State:** {escape(str(location_details.get('state') or 'Not available'))}  \n"
        f"**Postal code:** {escape(str(location_details.get('postcode') or 'Not available'))}  \n"
        f"**Property address / location:** {escape(location_label)}  \n"
        f"**Location source:** {escape(location_source)}  \n"
        f"**Coordinates:** {latitude:.6f}, {longitude:.6f}  \n"
        f"[Open this location in Google Maps]({maps_url})"
    )
    st.caption(
        "A locality-center pin is approximate, not an exact street address. "
        "Search for the full property address or use device GPS to locate the property more precisely."
    )

if asset_type == "Home":
    col1, col2 = st.columns(2)
    with col1:
        area = st.number_input(
            "Living area (sq.ft)",
            min_value=0.0,
            step=50.0,
            key="home_area_input",
        )
        if area <= 0:
            st.error(
                "Enter a positive living area in square feet to estimate this building."
            )
        bedrooms = st.number_input(
            "Bedrooms",
            min_value=0,
            step=1,
            key="home_bedrooms_input",
        )
    with col2:
        bathrooms = st.number_input(
            "Bathrooms",
            min_value=0.0,
            step=0.25,
            key="home_bathrooms_input",
        )
        age = st.number_input(
            "Property age (years)",
            min_value=0,
            step=1,
            key="home_age_input",
        )
    cond_col1, cond_col2 = st.columns(2)
    with cond_col1:
        home_property_type = st.selectbox(
            "Property type",
            ["Apartment", "Independent House", "Villa"],
            key="home_property_type",
        )
        home_condition = st.selectbox(
            "Condition (inspect the property)",
            ["Poor", "Average", "Good", "Premium"],
            index=1,
            key="home_condition",
            help=(
                "Your assessment determines the condition adjustment. Photo clarity "
                "and lighting are reported separately and do not change the estimate."
            ),
        )
    with cond_col2:
        home_furnishing = st.selectbox(
            "Furnishing",
            ["Unfurnished", "Semi-Furnished", "Furnished"],
            key="home_furnishing",
        )
        home_parking = st.number_input(
            "Parking spaces", min_value=0, max_value=10, step=1, key="home_parking"
        )
    land_details = {}
else:
    st.caption(
        "Land value = locality land rate × plot-specific adjustments (zoning, road, "
        "corner, utilities, topography). Indicative only; verify with a registered valuer."
    )

    land_col1, land_col2 = st.columns(2)
    with land_col1:
        area = st.number_input(
            "Plot area (sq.ft)",
            min_value=1.0,
            step=100.0,
            key="land_plot_area",
        )
        if not st.session_state.get("_land_frontage_default_applied"):
            if (
                st.session_state.get("_land_form_record_key") is None
                and st.session_state.get("land_frontage_width", 0.0) == 0.0
            ):
                st.session_state.land_frontage_width = 30.0
            st.session_state["_land_frontage_default_applied"] = True
        frontage = st.number_input(
            "Frontage width (ft)",
            min_value=0.0,
            step=5.0,
            key="land_frontage_width",
        )
        zoning = st.selectbox(
            "Zoning category",
            list(dict.fromkeys([
                "Residential", "Commercial", "Industrial", "Agricultural", "Mixed-Use",
                str(selected_property["zoning_category"]),
            ])),
            key="land_zoning",
        )
        topography = st.selectbox(
            "Topography",
            list(dict.fromkeys([
                "Flat", "Sloped", "Irregular",
                str(selected_property["topography_type"]),
            ])),
            key="land_topography",
        )
        soil_type = st.selectbox(
            "Soil type",
            list(dict.fromkeys([
                "Red", "Clay", "Sandy", "Black",
                str(selected_property["soil_type"]),
            ])),
            key="land_soil_type",
        )
    with land_col2:
        road_width = st.number_input(
            "Road width (ft)",
            min_value=0.0,
            step=5.0,
            key="land_road_width",
        )
        access_road_type = st.selectbox(
            "Access road type",
            list(dict.fromkeys([
                "Paved / National Highway", "Tar Road", "Dirt Road",
                str(selected_property["access_road_type"]),
            ])),
            key="land_access_road_type",
        )
        distance_to_main_road = st.number_input(
            "Distance to main road (m)",
            min_value=0.0,
            step=25.0,
            key="land_distance_to_main_road",
        )
        fsi_far_ratio = st.number_input(
            "FAR / FSI ratio",
            min_value=0.0,
            step=0.1,
            key="land_fsi_far_ratio",
        )
        corner_plot = st.checkbox("Corner plot", key="land_corner_plot")
        utilities_available = st.checkbox(
            "Water and power utilities available",
            key="land_utilities_available",
        )
    bedrooms = bathrooms = age = 0
    land_details = {
        "frontage_width_ft": frontage,
        "zoning_category": zoning,
        "topography_type": topography,
        "soil_type": soil_type,
        "corner_plot_flag": int(corner_plot),
        "fsi_far_ratio": fsi_far_ratio,
        "road_width_ft": road_width,
        "access_road_type": access_road_type,
        "distance_to_main_road_m": distance_to_main_road,
        "utilities_available": utilities_available,
    }

location_coordinates = selected_coordinates
micro_location_lookup = st.session_state.get("micro_location_lookup")
if st.button(
    "Calculate OSM micro-location score (1.5 km)",
    key="calculate_micro_location_score",
    disabled=location_coordinates is None,
):
    update_micro_location_score(location_coordinates)

micro_location_lookup = st.session_state.get("micro_location_lookup")
has_current_micro_score = bool(
    location_coordinates is not None
    and
    micro_location_lookup
    and micro_location_lookup["coordinates"] == location_coordinates
)
if has_current_micro_score:
    if (
        st.session_state.get("_location_score_coordinates") != location_coordinates
        or "location_score_input" not in st.session_state
    ):
        st.session_state.location_score_input = int(
            round(micro_location_lookup["score"])
        )
        st.session_state["_location_score_coordinates"] = location_coordinates
    location_score = st.slider(
        "OpenStreetMap micro-location score",
        min_value=1,
        max_value=10,
        key="location_score_input",
        disabled=True,
        help="Applied only when calculated successfully from nearby OSM amenities.",
    )
else:
    location_score = None
    st.caption(
        "Micro-location score: unavailable. It is not applied to the estimate "
        "until a nearby-amenity lookup succeeds."
    )
    if location_coordinates is None:
        st.info(
            "This manual location has no coordinates. You can still estimate "
            "the plot using its city/locality and available indicative rates."
        )
    elif st.session_state.get("micro_location_status") == "unavailable":
        st.warning(
            "Live nearby amenity information is unavailable. Plot valuation "
            "remains enabled without a micro-location adjustment."
        )

if has_current_micro_score:
    st.caption(
        "OpenStreetMap density estimate within 1.5 km "
        f"(score {micro_location_lookup['score']:.1f}/10). Counts: "
        + ", ".join(
            f"{category.lower()} {details['count']}"
            for category, details in micro_location_lookup["results"].items()
        )
        + ". This is a heuristic based on mapped amenities, not a safety or quality rating."
    )

if asset_type == "Land":
    land_model_features = {
        "plot_area_sqft": area,
        "frontage_width_ft": frontage,
        "topography_type": topography,
        "soil_type": soil_type,
        "corner_plot_flag": int(corner_plot),
        "zoning_category": zoning,
        "fsi_far_ratio": fsi_far_ratio,
        "road_width_ft": road_width,
        "access_road_type": access_road_type,
        "distance_to_main_road_m": distance_to_main_road,
        "water_power_utility_access": int(utilities_available),
        "lat": location_coordinates[0] if location_coordinates else None,
        "long": location_coordinates[1] if location_coordinates else None,
        "micro_location_score": location_score,
    }

if asset_type == "Home":
    st.caption("Parking information is not present in this dataset.")

st.write("")

with st.container(border=True):
    st.markdown(
        '<div class="section-title">Property photo</div>',
        unsafe_allow_html=True
    )
    camera_photo = st.camera_input(
        "Take a live photo for visual-quality notes (optional)",
        key="camera_photo",
    )
    uploaded_photos = st.file_uploader(
        "Upload property photos (optional)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="valuation_photo_uploads",
    )
    st.caption(
        "Photos are supplemental evidence in the valuation report. Visual-quality "
        "notes do not change the estimated value."
    )
    from photo_analyzer import validate_image_file

    inspection_photos = []
    if camera_photo:
        valid_photo, photo_error, _ = validate_image_file(camera_photo)
        if valid_photo:
            photo_content = camera_photo.getvalue()
            inspection_photos.append({
                "filename": "camera-capture.jpg",
                "category": "Property photo",
                "content": photo_content,
            })
            st.image(photo_content, caption="Captured property photo", use_container_width=True)
            render_photo_quality_badge(photo_content)
        else:
            st.warning(f"Captured photo was not used: {photo_error}")
    for uploaded_photo in uploaded_photos or []:
        valid_photo, photo_error, _ = validate_image_file(uploaded_photo)
        if not valid_photo:
            st.warning(
                f"Uploaded photo '{uploaded_photo.name}' was not used: {photo_error}"
            )
            continue
        photo_content = uploaded_photo.getvalue()
        inspection_photos.append({
            "filename": uploaded_photo.name,
            "category": "Property photo",
            "content": photo_content,
        })
        st.image(
            photo_content,
            caption=f"Uploaded property photo: {uploaded_photo.name}",
            use_container_width=True,
        )
        render_photo_quality_badge(photo_content)

    external_land_vision_consent = False
    if asset_type == "Land":
        external_land_vision_consent = st.checkbox(
            "Send photographs to the configured external vision model for structured observations",
            value=False,
            key="land_external_vision_consent",
            help=(
                "Optional. If enabled, the photo bytes are sent to the model configured "
                "by the application administrator. No cloud service is used without consent."
            ),
        )

st.write("")

with st.container(border=True):
    action_title = "Land Valuation & Inspection" if asset_type == "Land" else "AI Property Valuation"
    action_button = "Estimate Land Value  →" if asset_type == "Land" else "Estimate Property Value  →"
    action_description = (
        "Estimate land value per square foot and total parcel value using the dedicated land model."
        if asset_type == "Land"
        else "Use property details for valuation; photos provide visual-quality notes only."
    )
    st.markdown(f'<div class="section-title">{action_title}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-description">{action_description}</div>',
        unsafe_allow_html=True
    )

    if st.button(
        action_button,
        type="primary",
    ):
        photo_sources = [photo["content"] for photo in inspection_photos]
        visual_analysis = None
        if photo_sources:
            try:
                if asset_type == "Land":
                    visual_analysis = analyze_land_photos(
                        photo_sources,
                        allow_external_analysis=external_land_vision_consent,
                    )
                else:
                    from vision_module import analyze_images

                    visual_analysis = analyze_images(photo_sources)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                logger.warning("Property photo analysis failed: %s", error, exc_info=True)
                st.warning(
                    f"Photo analysis is unavailable; continuing with the entered "
                    "property details."
                )

        if asset_type == "Land":
            _loc = st.session_state.get("selected_location_details") or {}
            typed_location_parts = [
                part.strip()
                for part in str(st.session_state.get("location_query") or "").split(",")
                if part.strip()
            ]
            _city = first_location_text(
                _loc.get("city"),
                typed_location_parts[-1] if typed_location_parts else None,
                selected_property.get("city"),
            )
            _locality = first_location_text(
                _loc.get("area"),
                st.session_state.get("manual_location_locality"),
                typed_location_parts[0] if len(typed_location_parts) > 1 else None,
                selected_property.get("area_name"),
            )
            if not _city:
                st.error(
                    "Enter a city/town using Find area or the manual location form "
                    "so an available local rate can be selected."
                )
            else:
                try:
                    ensure_indian_valuation_location(_loc.get("country"))
                    try:
                        approved_sales = property_dataset.get_verified_sales_dataframe()
                    except property_dataset.DatasetPersistenceError:
                        approved_sales = pd.DataFrame()
                    try:
                        approved_visual_record = (
                            property_dataset.get_approved_visual_land_model()
                        )
                    except property_dataset.DatasetPersistenceError as error:
                        logger.warning(
                            "Approved visual land model could not be loaded: %s",
                            error,
                            exc_info=True,
                        )
                        st.warning(
                            "The approved image model could not be loaded; the "
                            "details-only land estimate is retained."
                        )
                        approved_visual_record = None
                    visual_model = (
                        approved_visual_record["model"]
                        if approved_visual_record
                        else None
                    )
                    image_linked_sales_count = sum(
                        str(sale.get("land_photo_ids") or "").strip()
                        not in {"", "[]"}
                        for sale in approved_sales.to_dict(orient="records")
                    )
                    land_result = estimate_land_value(
                        city=_city,
                        locality=_locality,
                        plot_area_sqft=area,
                        country=_loc.get("country") or "India",
                        zoning=zoning,
                        corner_plot=bool(corner_plot),
                        road_width_ft=road_width,
                        access_road_type=access_road_type,
                        utilities=bool(utilities_available),
                        topography=topography,
                        distance_to_main_road_m=distance_to_main_road,
                        fsi_far_ratio=fsi_far_ratio,
                        location_score=float(location_score) if has_current_micro_score else None,
                        visual_analysis=visual_analysis,
                        visual_adjustment_model=visual_model,
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    logger.exception("Indicative land valuation failed.")
                    st.error(_friendly_valuation_error(error, is_land=True))
                else:
                    st.session_state.last_land_valuation = {
                        "property_name": property_label,
                        "property_key": active_property_key,
                        "inspection_timestamp": datetime.now(timezone.utc).isoformat(
                            timespec="seconds"
                        ),
                        "plot_area_sqft": float(area),
                        "frontage_width_ft": float(frontage),
                        "road_width_ft": float(road_width),
                        "zoning": zoning,
                        "access_road_type": access_road_type,
                        "topography": topography,
                        "dimensions": (
                            f"{float(frontage):g} ft frontage"
                            if float(frontage) > 0
                            else None
                        ),
                        "price_per_sqft": land_result["price_per_sqft"],
                        "total_price": land_result["predicted_value"],
                        "target_currency": "INR",
                        "city": _city,
                        "locality": _locality,
                        "state": _loc.get("state", ""),
                        "latitude": (
                            location_coordinates[0]
                            if location_coordinates
                            else None
                        ),
                        "longitude": (
                            location_coordinates[1]
                            if location_coordinates
                            else None
                        ),
                        "micro_location_score": (
                            location_score if has_current_micro_score else None
                        ),
                        "valuation_basis": land_result["basis"],
                        "valuation_factors": land_result["factors"],
                        "minimum_value": land_result["lower_bound"],
                        "maximum_value": land_result["upper_bound"],
                        "interval_error": land_result["predicted_value"] * land_result["uncertainty_pct"] / 100,
                        "feature_contributions": [],
                        "model_metrics": {},
                        "base_land_value": land_result["base_value"],
                        "base_price_per_sqft": land_result["base_price_per_sqft"],
                        "visual_adjustment_pct": land_result["visual_adjustment_pct"],
                        "visual_adjustment_applied": land_result["visual_adjustment_applied"],
                        "visual_adjustment_reason": land_result["visual_adjustment_reason"],
                        "visual_model_validation_status": (
                            "approved" if approved_visual_record else "not_activated"
                        ),
                        "visual_model_dataset_records": image_linked_sales_count,
                        "visual_model_record_id": (
                            approved_visual_record["model_record_id"]
                            if approved_visual_record
                            else None
                        ),
                        "visual_observations": (
                            visual_analysis if visual_analysis else None
                        ),
                        "photos": inspection_photos,
                    }
                    st.metric(
                        "Total Land Parcel Value (INR)",
                        format_indian_rupees(land_result["predicted_value"]),
                    )
                    st.metric(
                        "Estimated Price per sq. ft. (INR)",
                        format_indian_rupees(land_result["price_per_sqft"]),
                    )
                    st.markdown("**Base and image-enhanced valuation**")
                    st.table(
                        pd.DataFrame(
                            [
                                ("Base land value", format_indian_rupees(land_result["base_value"])),
                                ("Base price per sq. ft.", format_indian_rupees(land_result["base_price_per_sqft"])),
                                (
                                    "Validated image adjustment",
                                    (
                                        f"{land_result['visual_adjustment_pct']:+.2f}%"
                                        if land_result["visual_adjustment_applied"]
                                        else "0.00% (not calibrated)"
                                    ),
                                ),
                                (
                                    "Image model status",
                                    (
                                        "Administrator-approved production model"
                                        if approved_visual_record
                                        else "Not activated; image adjustment is 0%"
                                    ),
                                ),
                                (
                                    "Verified image-linked land sales",
                                    str(image_linked_sales_count),
                                ),
                                ("Adjusted price per sq. ft.", format_indian_rupees(land_result["price_per_sqft"])),
                                ("Final estimated plot value", format_indian_rupees(land_result["predicted_value"])),
                            ],
                            columns=["Valuation component", "INR"],
                        )
                    )
                    st.caption(
                        f"Range {format_indian_rupees(land_result['lower_bound'])} to "
                        f"{format_indian_rupees(land_result['upper_bound'])} "
                        f"(±{land_result['uncertainty_pct']:.0f}%) · {land_result['basis']}. "
                        "Indicative estimate, not a registered valuation."
                    )
                    st.markdown("**Adjustment factors**")
                    st.table(
                        pd.DataFrame(
                            [(k, f"{v:.3f}×") for k, v in land_result["factors"].items()],
                            columns=["Factor", "Multiplier"],
                        )
                    )
                    for _warning in land_result["warnings"]:
                        st.warning(_warning)
                    if has_current_micro_score:
                        st.metric(
                            "Micro-location score (OSM)",
                            f"{location_score}/10",
                        )
                    else:
                        st.caption(
                            "Micro-location score unavailable; no location-score "
                            "adjustment was applied."
                        )
        else:
            _loc = st.session_state.get("selected_location_details") or {}
            _city = _loc.get("city") or _loc.get("area") or ""
            _locality = _loc.get("area") or str(selected_property.get("area_name", ""))
            if not _city:
                st.error("Search for the property's city or area first so a local price rate can be used.")
            else:
                _score = float(location_score) if has_current_micro_score else None
                try:
                    ensure_indian_valuation_location(_loc.get("country"))
                    home_result = estimate_home_value(
                        city=_city,
                        locality=_locality,
                        property_type=home_property_type,
                        area_sqft=area,
                        bedrooms=bedrooms,
                        bathrooms=bathrooms,
                        age_years=age,
                        furnishing=home_furnishing,
                        parking_spaces=home_parking,
                        condition=home_condition,
                        location_score=_score,
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    logger.exception("Indicative building valuation failed.")
                    st.error(_friendly_valuation_error(error, is_land=False))
                else:
                    valuation_attributes = {
                        "Property type": home_property_type,
                        "Property ID": (
                            normalize_property_id(source_identifier)
                            if pd.notna(source_identifier)
                            else "Not available"
                        ),
                        "Living area (sq.ft)": f"{area:,.0f}",
                        "Bedrooms": str(bedrooms),
                        "Bathrooms": f"{bathrooms:g}",
                        "Age (years)": str(age),
                        "Locality": _locality or str(selected_property.get("area_name", "Not available")),
                        "Condition": home_condition,
                        "Location score": (
                            f"{location_score}/10"
                            if has_current_micro_score
                            else "Unavailable"
                        ),
                        "Latitude": (
                            f"{location_coordinates[0]:.6f}"
                            if location_coordinates
                            else "Not provided"
                        ),
                        "Longitude": (
                            f"{location_coordinates[1]:.6f}"
                            if location_coordinates
                            else "Not provided"
                        ),
                        "Inspection timestamp": datetime.now(timezone.utc).isoformat(
                            timespec="seconds"
                        ),
                    }
                    if visual_analysis:
                        valuation_attributes["Photo clarity score"] = (
                            f"{visual_analysis['quality_score']:.0f}/100"
                        )
                    st.session_state.last_valuation = {
                        "property_name": property_label,
                        "property_key": active_property_key,
                        "predicted_value": float(home_result["predicted_value"]),
                        "lower_bound": float(home_result["lower_bound"]),
                        "upper_bound": float(home_result["upper_bound"]),
                        "currency": "INR",
                        "area_name": _locality,
                        "latitude": (
                            location_coordinates[0] if location_coordinates else None
                        ),
                        "longitude": (
                            location_coordinates[1] if location_coordinates else None
                        ),
                        "attributes": valuation_attributes,
                        "feature_contributions": [
                            (name, value - 1.0)
                            for name, value in home_result["factors"].items()
                        ],
                        "photos": inspection_photos,
                        "model_features": {},
                        "interval_error": 0.0,
                        "visual_quality_score": (
                            float(visual_analysis["quality_score"])
                            if visual_analysis
                            else None
                        ),
                    }
                    st.session_state.pop("generated_ai_listing", None)
                    render_valuation_gauge(
                        st.session_state.last_valuation,
                        key="valuation_gauge_primary",
                    )
                    st.caption(
                        f"Basis: {home_result['basis']} · ±{home_result['uncertainty_pct']:.0f}% range · "
                        f"{format_indian_rupees(home_result['price_per_sqft'])}/sq.ft. "
                        "Indicative estimate, not a registered valuation."
                    )
                    st.markdown("**How this estimate was built**")
                    st.table(
                        pd.DataFrame(
                            [(k, f"{v:.3f}×") for k, v in home_result["factors"].items()],
                            columns=["Factor", "Multiplier"],
                        )
                    )
                    for _warning in home_result["warnings"]:
                        st.warning(_warning)
        if visual_analysis and asset_type == "Land":
            land_cues = visual_analysis.get("land_visual_cues", {})
            st.markdown("**Land photo analysis**")
            cue_columns = st.columns(3)
            cue_columns[0].metric(
                "Green vegetation pixels",
                f"{land_cues.get('vegetation_area_pct', 0.0):.1f}%",
            )
            cue_columns[1].metric(
                "Earth-tone pixels",
                f"{land_cues.get('earth_tone_area_pct', 0.0):.1f}%",
            )
            cue_columns[2].metric(
                "Image edge density",
                f"{land_cues.get('edge_density_pct', 0.0):.1f}%",
            )
            st.caption(
                "Local image cues are supportive evidence only; they do not detect "
                "legal boundaries, exact area, soil quality, ownership, location, "
                "or underground infrastructure."
            )
            observations = visual_analysis.get("observations", {})
            if isinstance(observations, dict):
                visible_rows = []
                unknown_rows = []
                for field, observation in observations.items():
                    if not isinstance(observation, dict):
                        continue
                    value = observation.get("value")
                    confidence = float(observation.get("confidence") or 0.0)
                    evidence = str(observation.get("evidence") or "No evidence supplied.")
                    if observation.get("observable") and value:
                        visible_rows.append(
                            (
                                field.replace("_", " ").title(),
                                str(value).replace("_", " ").title(),
                                f"{confidence:.0%}",
                                evidence,
                            )
                        )
                    else:
                        unknown_rows.append(field.replace("_", " ").title())
                if visible_rows:
                    st.table(
                        pd.DataFrame(
                            visible_rows,
                            columns=["Characteristic", "Observation", "Confidence", "Visual evidence"],
                        )
                    )
                if unknown_rows:
                    st.caption(
                        "Unobservable fields: " + ", ".join(sorted(set(unknown_rows)))
                    )
            st.info(
                land_result["visual_adjustment_reason"]
                if land_result["visual_adjustment_applied"]
                else "Image analysis provided supporting observations only. "
                "No validated image-based price adjustment is active."
            )
        elif visual_analysis:
            st.markdown("**Image insights**")
            st.write(
                "Photo clarity and lighting score: "
                f"{visual_analysis.get('quality_score', 0):.0f}/100"
            )
            visual_labels = visual_analysis.get("key_visual_features", [])
            if visual_labels:
                st.caption(
                    "General image labels (not property verification): "
                    + ", ".join(visual_labels)
                )
            st.caption(
                "Photos do not determine property type, condition, area, or value; "
                "the estimate uses the entered property details."
            )
# ============================================================
# RIGHT COLUMN
# ============================================================

with right_column:

    st.write("")
if (
    st.session_state.selected_lat is not None
    and st.session_state.selected_lon is not None
):
    st.write("")

st.write("")
dashboard_tabs = [
    "🏡 Nearby Properties & Land for Sale",
    "Valuation",
    "📸 AI Photo Analysis",
    "AI Studio",
    "Market Trends",
    "Investment Calculator",
]
selected_home_feature = st.session_state.pop("_home_selected_feature", None)
home_feature_tab = {
    "🏠 AI Property Valuation": "Valuation",
    "🌿 AI Land Valuation": "Valuation",
    "📸 AI Property Image Analysis": "📸 AI Photo Analysis",
    "✍️ Property Listing & Marketing": "AI Studio",
    "🛠️ Renovation Cost Estimator": "AI Studio",
    "📄 Property Reports": "Valuation",
}
default_dashboard_tab = home_feature_tab.get(selected_home_feature)
nearby_tab, report_tab, photo_analysis_tab, ai_studio_tab, market_tab, investment_tab = st.tabs(
    dashboard_tabs,
    default=default_dashboard_tab,
)

with nearby_tab:
    st.subheader("🏡 Nearby Properties & Land for Sale")
    broker_subtab, dataset_tab, live_tab, combined_tab = st.tabs(
        [
            "🏢 Broker Direct Listings",
            "🏠 Dataset Listings (Internal)",
            "🌐 Live Market Listings",
            "🔀 Combined View",
        ]
    )

    nearby_coordinates = get_valid_selected_coordinates()
    nearby_latitude = nearby_coordinates[0] if nearby_coordinates else None
    nearby_longitude = nearby_coordinates[1] if nearby_coordinates else None
    nearby_location_name = str(
        st.session_state.get("selected_location_label")
        or st.session_state.get("location_query")
        or "selected location"
    )
    location_details_for_live_api = st.session_state.get(
        "selected_location_details", get_location_details(None)
    )
    location_city = str(
        location_details_for_live_api.get("city")
        or location_details_for_live_api.get("area")
        or "Unknown"
    )

    radius_km = st.select_slider(
        "Search radius",
        options=[1.5, 3.0, 5.0, 10.0, 20.0],
        value=5.0,
        format_func=lambda value: f"{value:.1f} km",
        key="nearby_property_radius_km",
    )

with broker_subtab:
    st.caption(
        "Search broker-uploaded properties near your device, or search active "
        "broker listings by location or details below. Allow location access "
        "when your browser asks, or choose Search this property & show map on a listing card."
    )
    broker_search_gps = browser_geolocation(
        key="broker_listings_search_geolocation",
        default={"status": "idle"},
    )
    if (
        isinstance(broker_search_gps, dict)
        and broker_search_gps.get("status") == "success"
    ):
        request_id = broker_search_gps.get("request_id")
        if request_id != st.session_state.get(
            "_broker_listings_last_gps_request_id"
        ):
            st.session_state["_broker_listings_last_gps_request_id"] = request_id
            try:
                gps_latitude = float(broker_search_gps.get("latitude"))
                gps_longitude = float(broker_search_gps.get("longitude"))
            except (TypeError, ValueError, OverflowError):
                st.error("The browser returned invalid GPS coordinates.")
            else:
                if (
                    np.isfinite(gps_latitude)
                    and np.isfinite(gps_longitude)
                    and -90 <= gps_latitude <= 90
                    and -180 <= gps_longitude <= 180
                ):
                    st.session_state["_broker_listings_search_coordinates"] = (
                        gps_latitude,
                        gps_longitude,
                    )
                    st.session_state["_broker_listings_search_label"] = (
                        "your current GPS location"
                    )
                    st.success("Broker listings search updated to your current location.")
                else:
                    st.error("The browser returned coordinates outside the valid range.")
    elif (
        isinstance(broker_search_gps, dict)
        and broker_search_gps.get("status") == "error"
    ):
        request_id = broker_search_gps.get("request_id")
        if request_id != st.session_state.get(
            "_broker_listings_last_gps_request_id"
        ):
            st.session_state["_broker_listings_last_gps_request_id"] = request_id
            st.session_state.pop("_broker_listings_search_coordinates", None)
            st.session_state.pop("_broker_listings_search_label", None)
            st.warning(
                f"{broker_search_gps.get('message', 'Location access failed')} "
                "Using the selected search location instead."
            )

    broker_search_coordinates = st.session_state.get(
        "_broker_listings_search_coordinates"
    )
    if broker_search_coordinates:
        broker_search_latitude, broker_search_longitude = broker_search_coordinates
        broker_search_location_label = st.session_state.get(
            "_broker_listings_search_label",
            "your current GPS location",
        )
        st.caption(
            f"Searching broker listings near {broker_search_location_label} "
            f"({broker_search_latitude:.5f}, {broker_search_longitude:.5f})."
        )
    else:
        broker_search_latitude = nearby_latitude
        broker_search_longitude = nearby_longitude
        st.caption(f"Search center: {nearby_location_name}.")

    if broker_search_latitude is None or broker_search_longitude is None:
        st.info(
            "Nearby broker listings require coordinates. Add latitude and "
            "longitude in the manual location form; land valuation can still "
            "use the entered city and locality."
        )
    else:
        from broker_portal_ui import render_broker_listings_in_dashboard

        render_broker_listings_in_dashboard(
            target_lat=broker_search_latitude,
            target_lon=broker_search_longitude,
            radius_km=radius_km,
            usd_inr_rate=usd_inr_rate,
        )

with dataset_tab:
    st.caption(
        "Local property records and sample land dataset. "
        "These are not verified active listings or live market offers."
    )
    try:
        if nearby_coordinates is None:
            all_nearby_records = pd.DataFrame(
                columns=[
                    "asset_type",
                    "property_id",
                    "area_name",
                    "distance_km",
                    "plot_area_sqft",
                    "total_price_inr",
                    "price_per_sqft_inr",
                    "record",
                    "frontage_width_ft",
                ]
            )
        else:
            all_nearby_records = nearby_property_records(
                data,
                land_df,
                nearby_latitude,
                nearby_longitude,
                usd_inr_rate,
            )
    except (TypeError, ValueError, OverflowError) as error:
        st.error(f"Could not search nearby local records: {error}")
    else:
        within_radius = all_nearby_records[
            all_nearby_records["distance_km"] <= radius_km
        ].copy()
        used_nearest_fallback = within_radius.empty
        if used_nearest_fallback:
            nearby_records = all_nearby_records.head(3).copy()
            st.info(
                f"No matching property listings found within {radius_km:.1f} km "
                f"of {nearby_location_name}. Showing the nearest 3 available "
                "comparables instead."
            )
        else:
            nearby_records = within_radius
            st.write(
                f"Found **{len(nearby_records)}** local dataset record(s) within "
                f"**{radius_km:.1f} km** of **{nearby_location_name}**."
            )

        if nearby_records.empty:
            st.info("No property or land records with valid coordinates are available.")
        else:
            if usd_inr_rate is None and (
                nearby_records["asset_type"] == "Home"
            ).any():
                st.warning(
                    "Home prices are recorded in USD; their INR amounts are "
                    "unavailable until the exchange-rate service responds. Land "
                    "sample prices are shown in INR."
                )

            table_records = nearby_records.copy()
            table_records["total_price_inr"] = table_records[
                "price_total_inr"
            ].map(
                lambda value: (
                    format_indian_rupees(value)
                    if value is not None and pd.notna(value)
                    else "Unavailable"
                )
            )
            table_records["price_per_sqft_inr"] = table_records[
                "price_per_sqft_inr"
            ].map(
                lambda value: (
                    format_indian_rupees(value)
                    if value is not None and pd.notna(value)
                    else "Unavailable"
                )
            )
            table_records["frontage_width_ft"] = table_records[
                "frontage_width_ft"
            ].map(lambda value: f"{value:,.1f} ft" if pd.notna(value) else "N/A")
            st.dataframe(
                table_records[
                    [
                        "asset_type",
                        "property_id",
                        "area_name",
                        "distance_km",
                        "plot_area_sqft",
                        "frontage_width_ft",
                        "total_price_inr",
                        "price_per_sqft_inr",
                    ]
                ].rename(
                    columns={
                        "asset_type": "Property type",
                        "property_id": "Record ID",
                        "area_name": "Locality / address",
                        "distance_km": "Distance (km)",
                        "plot_area_sqft": "Plot area (sq.ft)",
                        "frontage_width_ft": "Frontage",
                        "total_price_inr": "Total price (INR)",
                        "price_per_sqft_inr": "Price per sq.ft (INR)",
                    }
                ).style.format(
                    {
                        "Distance (km)": "{:.2f}",
                        "Plot area (sq.ft)": "{:,.0f}",
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )

            nearby_map = make_nearby_listings_map(
                nearby_records,
                nearby_latitude,
                nearby_longitude,
                nearby_location_name,
            )
            nearby_map_state = st_folium(
                nearby_map,
                height=470,
                use_container_width=True,
                returned_objects=["last_object_clicked"],
                key="nearby_property_listings_map",
            )

            st.markdown("#### Side-by-side comparable matrix")
            compatible_records = nearby_records[
                nearby_records["asset_type"] == asset_type
            ]
            comparison_options = {
                (
                    f"{row['record']} · {row['distance_km']:.2f} km · "
                    f"{row['property_id']}"
                ): row_index
                for row_index, row in compatible_records.iterrows()
            }
            clicked_comparison = None
            clicked_marker = (
                nearby_map_state.get("last_object_clicked")
                if isinstance(nearby_map_state, dict)
                else None
            )
            if isinstance(clicked_marker, dict):
                clicked_lat = clicked_marker.get("lat")
                clicked_lon = clicked_marker.get("lng")
                if clicked_lat is not None and clicked_lon is not None:
                    for label, row_index in comparison_options.items():
                        candidate = nearby_records.loc[row_index]
                        distance_m = geodesic(
                            (float(clicked_lat), float(clicked_lon)),
                            (
                                float(candidate["latitude"]),
                                float(candidate["longitude"]),
                            ),
                        ).meters
                        if distance_m <= 50:
                            clicked_comparison = label
                            break
            selected_comparison_labels = st.multiselect(
                "Select records shown on the map to compare",
                options=list(comparison_options),
                default=[clicked_comparison] if clicked_comparison else [],
                key="nearby_comparison_selection",
            )
            if selected_comparison_labels:
                current_total_inr = None
                current_area_sqft = float(area)
                current_value = st.session_state.get("last_valuation")
                if asset_type == "Home" and current_value:
                    current_total_inr = float(current_value["predicted_value"])
                    current_area_sqft = float(
                        str(
                            current_value["attributes"].get(
                                "Living area (sq.ft)",
                                area,
                            )
                        ).replace(",", "")
                    )
                elif asset_type == "Land":
                    current_land_value = st.session_state.get("last_land_valuation")
                    if current_land_value:
                        if current_land_value["target_currency"] == "INR":
                            current_total_inr = float(current_land_value["total_price"])
                        elif usd_inr_rate is not None:
                            current_total_inr = (
                                float(current_land_value["total_price"])
                                * usd_inr_rate
                            )
                        current_area_sqft = float(
                            current_land_value.get("plot_area_sqft", area)
                        )
                current_ppsf_inr = (
                    current_total_inr / current_area_sqft
                    if current_total_inr is not None and current_area_sqft > 0
                    else None
                )
                matrix_rows = [
                    {
                        "Property": "Current property",
                        "Distance (km)": 0.0,
                        "Area (sq.ft)": current_area_sqft,
                        "Total price (INR)": current_total_inr,
                        "Price / sq.ft (INR)": current_ppsf_inr,
                        "Price variance (INR)": 0.0 if current_total_inr is not None else None,
                        "Area difference (sq.ft)": 0.0,
                        "Price / sq.ft difference (INR)": 0.0,
                    }
                ]
                for label in selected_comparison_labels:
                    comparable = nearby_records.loc[
                        comparison_options[label]
                    ]
                    comparable_area = float(comparable["comparison_area_sqft"])
                    comparable_total = comparable["price_total_inr"]
                    comparable_ppsf = comparable["price_per_sqft_inr"]
                    matrix_rows.append(
                        {
                            "Property": str(comparable["property_id"]),
                            "Distance (km)": float(comparable["distance_km"]),
                            "Area (sq.ft)": comparable_area,
                            "Total price (INR)": comparable_total,
                            "Price / sq.ft (INR)": comparable_ppsf,
                            "Price variance (INR)": (
                                float(comparable_total) - current_total_inr
                                if comparable_total is not None
                                and current_total_inr is not None
                                else None
                            ),
                            "Area difference (sq.ft)": (
                                comparable_area - current_area_sqft
                            ),
                            "Price / sq.ft difference (INR)": (
                                float(comparable_ppsf) - current_ppsf_inr
                                if comparable_ppsf is not None
                                and current_ppsf_inr is not None
                                else None
                            ),
                        }
                    )
                st.dataframe(
                    pd.DataFrame(matrix_rows).style.format(
                        {
                            "Distance (km)": "{:.2f}",
                            "Area (sq.ft)": "{:,.0f}",
                            "Total price (INR)": lambda value: (
                                format_indian_rupees(value) if pd.notna(value) else "N/A"
                            ),
                            "Price / sq.ft (INR)": lambda value: (
                                format_indian_rupees(value) if pd.notna(value) else "N/A"
                            ),
                            "Price variance (INR)": lambda value: (
                                format_indian_rupees(value) if pd.notna(value) else "N/A"
                            ),
                            "Area difference (sq.ft)": "{:+,.0f}",
                            "Price / sq.ft difference (INR)": lambda value: (
                                format_indian_rupees(value) if pd.notna(value) else "N/A"
                            ),
                        },
                        na_rep="N/A",
                    ).background_gradient(
                        cmap="RdYlGn_r",
                        subset=[
                            "Price variance (INR)",
                            "Price / sq.ft difference (INR)",
                        ],
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
                if current_total_inr is None:
                    st.caption(
                        "Run a valuation to compare price variance against the current "
                        "property. Nearby home prices require the live INR conversion rate."
                    )

            listing_options = [
                (
                    f"{row['record']} · {row['distance_km']:.2f} km · "
                    f"{row['property_id']}"
                )
                for row in nearby_records.to_dict(orient="records")
            ]
            selected_listing_option = st.selectbox(
                "Choose a nearby record to inspect",
                listing_options,
                key="nearby_listing_to_inspect",
            )
            selected_listing_index = listing_options.index(
                selected_listing_option
            )
            selected_listing = nearby_records.iloc[selected_listing_index]
            st.button(
                "Inspect / Load into valuation form",
                on_click=select_nearby_listing,
                args=(
                    selected_listing["asset_type"],
                    int(selected_listing["row_key"]),
                ),
                key="load_nearby_listing",
            )

    st.divider()
    from sale_submission_ui import render_sale_submission_ui

    render_sale_submission_ui(st.session_state.get("auth_user"))

with report_tab:
    st.subheader("Valuation report and locality amenities")
    last_valuation = st.session_state.get("last_valuation")
    if last_valuation:
        render_valuation_gauge(
            last_valuation,
            key="valuation_gauge_report",
        )
        finish_score = last_valuation["attributes"].get(
            "Property finish & lighting score"
        )
        if finish_score:
            st.metric("Property finish & lighting score", finish_score)
        try:
            summary_pdf = generate_valuation_summary_pdf(
                property_name=last_valuation["property_name"],
                predicted_value=last_valuation["predicted_value"],
                lower_bound=last_valuation["lower_bound"],
                upper_bound=last_valuation["upper_bound"],
                attributes=last_valuation["attributes"],
                latitude=last_valuation["latitude"],
                longitude=last_valuation["longitude"],
                exchange_rate=None,
                inspection_timestamp=last_valuation["attributes"][
                    "Inspection timestamp"
                ],
                photo_quality_summary=last_valuation["attributes"].get(
                    "Photo clarity score",
                    "No photo analysis",
                ),
                location_score=last_valuation["attributes"].get(
                    "Location score",
                    "Not available",
                ),
            )
        except Exception as error:
            st.error(f"Could not generate the PDF valuation summary: {error}")
        else:
            st.download_button(
                "Download Valuation Report",
                data=summary_pdf,
                file_name="ai-estate-valuation-summary.pdf",
                mime="application/pdf",
                key="valuation_summary_download",
            )

        try:
            valuation_pdf = generate_valuation_pdf(
                property_name=last_valuation["property_name"],
                predicted_value=last_valuation["predicted_value"],
                lower_bound=last_valuation["lower_bound"],
                upper_bound=last_valuation["upper_bound"],
                attributes=last_valuation["attributes"],
                area_name=last_valuation["area_name"],
                latitude=last_valuation["latitude"],
                longitude=last_valuation["longitude"],
                feature_contributions=last_valuation["feature_contributions"],
                photos=last_valuation["photos"],
                exchange_rate=None,
                exchange_rate_updated_at=None,
            )
        except Exception as error:
            st.error(f"Could not generate the valuation PDF: {error}")
        else:
            st.download_button(
                "Download detailed valuation report (PDF)",
                data=valuation_pdf,
                file_name="ai-estate-valuation-report.pdf",
                mime="application/pdf",
                key="valuation_report_download",
            )
    else:
        st.info("Run a property valuation to generate its report and explanations.")

    last_land_valuation = st.session_state.get("last_land_valuation")
    if last_land_valuation:
        st.markdown("**Latest dedicated land estimate**")
        target_currency = last_land_valuation["target_currency"]
        conversion_rate = (
            1.0 if target_currency == "INR" else usd_inr_rate
        )
        if conversion_rate is None:
            st.metric(
                "Estimated total land value (USD)",
                f"${last_land_valuation['total_price']:,.2f}",
            )
            st.metric(
                "Estimated land value per sq.ft (USD)",
                f"${last_land_valuation['price_per_sqft']:,.2f}",
            )
            st.warning(
                "The USD-to-INR service is unavailable; showing the model's "
                "original USD currency."
            )
        else:
            st.metric(
                "Estimated total land value (INR)",
                format_indian_rupees(
                    last_land_valuation["total_price"] * conversion_rate
                ),
            )
            st.metric(
                "Estimated land value per sq.ft (INR)",
                format_indian_rupees(
                    last_land_valuation["price_per_sqft"] * conversion_rate
                ),
            )
        st.caption(
            f"{last_land_valuation['property_name']} · "
            f"{last_land_valuation['plot_area_sqft']:,.0f} sq.ft · "
            f"training target {target_currency}/sq.ft"
        )
        land_metrics = last_land_valuation.get("model_metrics", {})
        if land_metrics:
            st.caption(
                f"Holdout R² {land_metrics['r2']:.3f} · "
                f"MAE {land_metrics['mae']:,.2f} {target_currency}/sq.ft · "
                f"RMSE {land_metrics['rmse']:,.2f} {target_currency}/sq.ft"
            )
        if last_land_valuation["feature_contributions"]:
            if target_currency == "INR" or usd_inr_rate is not None:
                st.markdown("**TreeSHAP land value drivers**")
                render_land_contributions(
                    last_land_valuation["feature_contributions"],
                    last_land_valuation["plot_area_sqft"],
                    target_currency,
                    usd_inr_rate,
                )
            else:
                st.info(
                    "Land TreeSHAP contributions in INR are unavailable until "
                    "the exchange-rate service responds."
                )
        land_pdf_attributes = {
            "Property type": last_land_valuation.get("zoning"),
            "Plot area (sq.ft)": last_land_valuation.get("plot_area_sqft"),
            "Frontage (ft)": last_land_valuation.get("frontage_width_ft"),
            "Road width (ft)": last_land_valuation.get("road_width_ft"),
            "Access road": last_land_valuation.get("access_road_type"),
            "Topography": last_land_valuation.get("topography"),
            "Base land value (INR)": last_land_valuation.get("base_land_value"),
            "Base rate (INR/sq.ft)": last_land_valuation.get("base_price_per_sqft"),
            "Image adjustment (%)": last_land_valuation.get("visual_adjustment_pct"),
            "Final value (INR)": last_land_valuation.get("total_price"),
            "Minimum value (INR)": last_land_valuation.get("minimum_value"),
            "Maximum value (INR)": last_land_valuation.get("maximum_value"),
            "Locality": last_land_valuation.get("locality"),
            "City": last_land_valuation.get("city"),
            "State": last_land_valuation.get("state"),
        }
        try:
            land_summary_pdf = generate_valuation_summary_pdf(
                property_name=str(
                    last_land_valuation.get("property_name") or "Land property"
                ),
                predicted_value=last_land_valuation.get("total_price"),
                lower_bound=last_land_valuation.get("minimum_value"),
                upper_bound=last_land_valuation.get("maximum_value"),
                attributes={
                    key: str(value) if value is not None else "Not available"
                    for key, value in land_pdf_attributes.items()
                },
                latitude=last_land_valuation.get("latitude"),
                longitude=last_land_valuation.get("longitude"),
                exchange_rate=None,
                inspection_timestamp=last_land_valuation.get(
                    "inspection_timestamp",
                    "Not available",
                ),
            )
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            st.error(f"Could not generate the land valuation summary PDF: {error}")
        else:
            st.download_button(
                "Download Land Valuation Summary (PDF)",
                data=land_summary_pdf,
                file_name="ai-estate-land-valuation-summary.pdf",
                mime="application/pdf",
                key="land_valuation_summary_download",
            )
        try:
            land_report_pdf = generate_valuation_pdf(
                property_name=str(
                    last_land_valuation.get("property_name") or "Land property"
                ),
                predicted_value=last_land_valuation.get("total_price"),
                lower_bound=last_land_valuation.get("minimum_value"),
                upper_bound=last_land_valuation.get("maximum_value"),
                attributes={
                    key: str(value) if value is not None else "Not available"
                    for key, value in land_pdf_attributes.items()
                },
                area_name=str(last_land_valuation.get("locality") or ""),
                latitude=last_land_valuation.get("latitude"),
                longitude=last_land_valuation.get("longitude"),
                feature_contributions=[],
                photos=last_land_valuation.get("photos", []),
            )
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            st.error(f"Could not generate the land valuation PDF: {error}")
        else:
            st.download_button(
                "Download Land Valuation Report (PDF)",
                data=land_report_pdf,
                file_name="ai-estate-land-valuation-report.pdf",
                mime="application/pdf",
                key="land_valuation_report_download",
            )

with photo_analysis_tab:
    from photo_analyzer import render_photo_analysis_ui
    import property_dataset
    from price_model import MODEL_PATH, TrainingDataError, load_or_train_model

    try:
        property_dataset.initialize_dataset_store()
        photo_approved_sales = property_dataset.get_verified_sales_dataframe()
        photo_dataset_status = property_dataset.get_dataset_dashboard()
        photo_valuation_bundle = None
        if photo_dataset_status["ready"]:
            photo_valuation_bundle = load_or_train_model(
                photo_approved_sales,
                model_path=MODEL_PATH,
            )
    except (
        OSError,
        TrainingDataError,
        ValueError,
        TypeError,
        EOFError,
        RuntimeError,
        ImportError,
        AttributeError,
        property_dataset.DatasetPersistenceError,
    ) as error:
        st.error(f"Could not load the verified-sale photo valuation model: {error}")
        render_photo_analysis_ui()
    else:
        render_photo_analysis_ui(
            photo_valuation_bundle,
            verified_sales=photo_approved_sales,
        )

with ai_studio_tab:
    st.subheader("AI property listing & renovation studio")
    last_valuation = st.session_state.get("last_valuation")
    last_land_valuation = st.session_state.get("last_land_valuation")
    if not last_valuation and not last_land_valuation:
        st.info("Run a property or land valuation first to prepare listing copy.")
    else:
        if last_valuation:
            listing_attributes = last_valuation["attributes"]
            marketing_inputs = {
                "property_type": listing_attributes.get("Property type"),
                "property_name": last_valuation.get("property_name"),
                "living_area_sqft": listing_attributes.get("Living area (sq.ft)"),
                "bedrooms": listing_attributes.get("Bedrooms"),
                "bathrooms": listing_attributes.get("Bathrooms"),
                "age_years": listing_attributes.get("Age (years)"),
                "locality": listing_attributes.get("Locality"),
                "city": last_valuation.get("city") or listing_attributes.get("City"),
                "price_inr": last_valuation.get("predicted_value"),
                "price_per_sqft_inr": last_valuation.get("price_per_sqft"),
                "dimensions": listing_attributes.get("Dimensions"),
                "facing": listing_attributes.get("Facing"),
                "visual_quality_score": last_valuation.get("visual_quality_score"),
                "finish_lighting_score": listing_attributes.get(
                    "Property finish & lighting score"
                ),
                "location_score": listing_attributes.get("Location score"),
            }
        else:
            zoning_type = str(last_land_valuation.get("zoning") or "").casefold()
            detected_category = (
                "Agricultural land"
                if "agricultural" in zoning_type
                else "Commercial plot"
                if "commercial" in zoning_type
                else "Industrial property"
                if "industrial" in zoning_type
                else "Residential vacant plot"
            )
            listing_attributes = {
                "Property type": detected_category,
                "Locality": last_land_valuation.get("locality"),
                "Plot area (sq.ft)": last_land_valuation.get("plot_area_sqft"),
                "Frontage (ft)": last_land_valuation.get("frontage_width_ft"),
                "Road width (ft)": last_land_valuation.get("road_width_ft"),
                "Zoning": last_land_valuation.get("zoning"),
                "Access road": last_land_valuation.get("access_road_type"),
                "Topography": last_land_valuation.get("topography"),
            }
            marketing_inputs = {
                **listing_attributes,
                "property_type": detected_category,
                "city": last_land_valuation.get("city"),
                "price_inr": last_land_valuation.get("total_price"),
                "price_per_sqft_inr": last_land_valuation.get("price_per_sqft"),
                "dimensions": last_land_valuation.get("dimensions"),
            }
        st.markdown("#### Listing & marketing copy")
        st.caption(
            "Uses the configured OpenAI API only after you click generate. "
            "Property details below are sent to that API; no photo is sent."
        )
        default_marketing_category = str(
            marketing_inputs.get("property_type") or "Apartment"
        )
        marketing_categories = [
            "Independent house",
            "Apartment / flat",
            "Residential vacant plot",
            "Commercial plot",
            "Commercial building",
            "Agricultural land",
            "Shop / office",
            "Industrial property",
        ]
        category_aliases = {
            "Independent House": "Independent house",
            "Apartment": "Apartment / flat",
            "Villa": "Independent house",
        }
        default_marketing_category = category_aliases.get(
            default_marketing_category,
            default_marketing_category,
        )
        if default_marketing_category not in marketing_categories:
            default_marketing_category = "Apartment / flat"
        marketing_category = st.selectbox(
            "Property category for marketing",
            marketing_categories,
            index=marketing_categories.index(default_marketing_category),
            key="ai_marketing_category",
        )
        marketing_inputs["property_type"] = marketing_category
        if st.button(
            "Generate property listing",
            type="primary",
            key="generate_ai_listing",
        ):
            st.session_state.pop("generated_ai_listing", None)
            try:
                generated_listing = generate_property_listing(marketing_inputs)
            except (RuntimeError, ValueError) as error:
                st.error(f"Could not generate listing copy: {error}")
            else:
                st.session_state.generated_ai_listing = generated_listing
        generated_listing = st.session_state.get("generated_ai_listing")
        if generated_listing:
            st.markdown(f"### {generated_listing['title']}")
            st.markdown(f"**{generated_listing['headline']}**")
            st.markdown("**Key features**")
            for feature in generated_listing["key_features"]:
                st.markdown(f"- {feature}")
            st.markdown("**Professional property description**")
            st.write(generated_listing["description"])
            st.markdown("**Social media advertisement**")
            st.write(generated_listing["social_media_ad"])

        st.divider()
        st.markdown("#### Renovation what-if simulator")
        st.caption(
            "Indicative India-market cost ranges; model deltas are scenario estimates, "
            "not guaranteed renovation returns."
        )
        upgrades = st.multiselect(
            "Select virtual upgrades",
            [
                "Add one bathroom",
                "Kitchen renovation",
                "Modern flooring",
                "Solar panels",
            ],
            key="renovation_upgrades",
        )
        if not upgrades:
            st.info("Choose upgrades to re-run the valuation model and estimate ROI.")
        elif not last_valuation or not last_valuation.get("model_features"):
            st.info(
                "The renovation simulator requires a residential valuation with "
                "a compatible active model."
            )
        elif usd_inr_rate is None:
            st.error("Renovation ROI needs the current USD-to-INR rate.")
        else:
            living_area = float(last_valuation["model_features"].get("sqft_living", 0))
            scenario_features = dict(last_valuation["model_features"])
            unmodeled_upgrades = []
            if "Add one bathroom" in upgrades:
                scenario_features["bathrooms"] = (
                    float(scenario_features.get("bathrooms", 0)) + 1
                )
            if any(
                upgrade in upgrades
                for upgrade in ("Kitchen renovation", "Modern flooring")
            ):
                if "is_renovated" in model_features:
                    scenario_features["is_renovated"] = 1.0
                else:
                    unmodeled_upgrades.extend(
                        upgrade
                        for upgrade in upgrades
                        if upgrade in ("Kitchen renovation", "Modern flooring")
                    )
            if "Solar panels" in upgrades:
                unmodeled_upgrades.append("Solar panels")

            try:
                scenario_data = pd.DataFrame(
                    [
                        {
                            column: float(scenario_features.get(column, 0.0))
                            for column in model_features
                        }
                    ],
                    columns=model_features,
                )
                scenario_value = float(model.predict(scenario_data)[0])
                if not math.isfinite(scenario_value):
                    raise ValueError("The model returned an invalid scenario estimate.")
                cost_ranges = [
                    renovation_cost_range(upgrade, living_area)
                    for upgrade in upgrades
                ]
            except (TypeError, ValueError, RuntimeError) as error:
                st.error(f"Could not calculate the renovation scenario: {error}")
            else:
                total_cost_low = sum(cost[0] for cost in cost_ranges)
                total_cost_high = sum(cost[1] for cost in cost_ranges)
                value_bump_inr = (
                    scenario_value * usd_inr_rate
                    - float(last_valuation["predicted_value"])
                )
                roi_at_high_cost = (
                    (value_bump_inr - total_cost_high) / total_cost_high * 100
                    if total_cost_high > 0
                    else 0.0
                )
                roi_at_low_cost = (
                    (value_bump_inr - total_cost_low) / total_cost_low * 100
                    if total_cost_low > 0
                    else 0.0
                )
                result_columns = st.columns(3)
                result_columns[0].metric(
                    "Model-estimated value bump",
                    format_indian_rupees(value_bump_inr),
                )
                result_columns[1].metric(
                    "Indicative renovation cost",
                    f"{format_indian_rupees(total_cost_low)}–"
                    f"{format_indian_rupees(total_cost_high)}",
                )
                result_columns[2].metric(
                    "Projected ROI range",
                    f"{roi_at_high_cost:.1f}% to {roi_at_low_cost:.1f}%",
                )
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Upgrade": upgrade,
                                "Estimated cost low (INR)": cost[0],
                                "Estimated cost high (INR)": cost[1],
                            }
                            for upgrade, cost in zip(upgrades, cost_ranges)
                        ]
                    ).style.format(
                        {
                            "Estimated cost low (INR)": format_indian_rupees,
                            "Estimated cost high (INR)": format_indian_rupees,
                        }
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
                if unmodeled_upgrades:
                    st.warning(
                        "The model has no dedicated energy-efficiency or solar input. "
                        "Solar panels do not add a learned price premium here. Kitchen "
                        "and flooring are represented only by the training dataset's "
                        "general is_renovated flag when available. Unmodeled items "
                        "therefore have no modeled uplift."
                    )
                st.caption(
                    "Model scenario changes are limited to the bathroom count and, "
                    "where supported, the general renovation flag. Feature effects "
                    "are learned associations, not causal renovation appraisals. "
                    "Cost ranges are planning estimates and vary by city and scope."
                )

with report_tab:
    st.markdown("**Nearby amenities (OpenStreetMap)**")
    st.caption(
        "Searches up to 1.5 km from the selected map coordinates. Scores reflect "
        "the nearest mapped feature only and depend on OSM coverage."
    )
    amenity_coordinates = get_valid_selected_coordinates()
    if amenity_coordinates is None:
        st.info("Nearby amenities are unavailable without valid coordinates.")
        amenity_latitude = amenity_longitude = None
    else:
        amenity_latitude, amenity_longitude = amenity_coordinates
        if st.button("Check nearby amenities", key="check_nearby_amenities"):
            try:
                amenity_results = cached_nearby_amenities(
                    amenity_latitude,
                    amenity_longitude,
                )
            except (RuntimeError, ValueError) as error:
                st.warning(
                    "Live nearby amenity information is unavailable: " + str(error)
                )
            else:
                st.session_state.amenity_lookup = {
                    "latitude": amenity_latitude,
                    "longitude": amenity_longitude,
                    "results": amenity_results,
                }
    amenity_lookup = st.session_state.get("amenity_lookup")
    if (
        amenity_coordinates is not None
        and
        amenity_lookup
        and amenity_lookup["latitude"] == amenity_latitude
        and amenity_lookup["longitude"] == amenity_longitude
    ):
        amenity_columns = st.columns(2)
        for index, (category, details) in enumerate(
            amenity_lookup["results"].items()
        ):
            with amenity_columns[index % len(amenity_columns)]:
                nearest = details["nearest_distance_m"]
                distance_label = (
                    f"{nearest:.0f} m away" if nearest is not None else "Not mapped nearby"
                )
                st.markdown(
                    f"**{category}** · {details['count']} found · {distance_label}"
                )
                st.progress(int(details["score"]), text=f"Proximity score: {details['score']}/100")
        st.caption("Amenity data © OpenStreetMap contributors; queried via Overpass API.")
        render_amenity_radar(
            amenity_lookup["results"],
            key="micro_location_amenity_radar",
        )

    st.markdown("**Nearby historical sales comparables**")
    st.caption(
        "The top three feature-similar records from the local historical dataset "
        "within 2 km are shown. These are not live or independently verified "
        "market transactions."
    )
    comparable_valuation = st.session_state.get("last_valuation")
    if (
        comparable_valuation
        and comparable_valuation.get("property_key") != active_property_key
    ):
        comparable_valuation = None
    comparable_attributes = (
        comparable_valuation.get("attributes", {})
        if comparable_valuation
        else {}
    )
    try:
        comparable_features = {
            "living_area": float(
                str(
                    comparable_attributes.get(
                        "Living area (sq.ft)",
                        area,
                    )
                ).replace(",", "")
            ),
            "bedrooms": float(
                comparable_attributes.get("Bedrooms", bedrooms)
            ),
            "bathrooms": float(
                comparable_attributes.get("Bathrooms", bathrooms)
            ),
            "age": float(
                comparable_attributes.get("Age (years)", age)
            ),
        }
        valuation_coordinates = (
            (
                comparable_valuation.get("latitude"),
                comparable_valuation.get("longitude"),
            )
            if comparable_valuation
            and comparable_valuation.get("property_key") == active_property_key
            else (None, None)
        )
        comparable_coordinates = (
            valuation_coordinates
            if get_valid_selected_coordinates() is None
            and _coordinate_or_none(valuation_coordinates[0]) is not None
            and _coordinate_or_none(valuation_coordinates[1], longitude=True) is not None
            else get_valid_selected_coordinates()
        )
        if comparable_coordinates is None:
            raise ValueError("No property-specific coordinates are available.")
        comparable_latitude, comparable_longitude = comparable_coordinates
    except (TypeError, ValueError, OverflowError) as error:
        if amenity_coordinates is None:
            st.info(
                "Nearby historical comparables are unavailable without "
                "coordinates; this does not affect plot valuation."
            )
        else:
            st.error(
                f"Could not read the current property features for comparisons: {error}"
            )
    else:
        excluded_property_id = comparable_attributes.get("Property ID")
        if excluded_property_id == "Not available":
            excluded_property_id = None
        try:
            verified_sales = property_dataset.get_verified_sales_dataframe()
            comparable_type = (
                (
                    "Agricultural land"
                    if "agricultural" in str(zoning).casefold()
                    else "Commercial plot"
                    if "commercial" in str(zoning).casefold()
                    else "Industrial plot"
                    if "industrial" in str(zoning).casefold()
                    else "Residential Plot"
                )
                if asset_type == "Land"
                else home_property_type
            )
            target_area = (
                area
                if asset_type == "Land"
                else comparable_features["living_area"]
            )
            comparables = nearby_verified_sales(
                verified_sales,
                latitude=comparable_latitude,
                longitude=comparable_longitude,
                property_type=comparable_type,
                area_sqft=target_area,
                radius_m=2000,
            )
        except (
            ValueError,
            property_dataset.DatasetPersistenceError,
        ) as error:
            st.error(f"Could not prepare historical comparables: {error}")
        else:
            if comparables.empty:
                st.info(
                    "No valid historical sales records were found within 2 km "
                    "of this property's location."
                )
            else:
                comp_columns = st.columns(len(comparables))
                for index, (_, comparable) in enumerate(comparables.iterrows()):
                    with comp_columns[index].container(border=True):
                        st.markdown(
                            f"**Verified sale {index + 1} · "
                            f"{comparable['Property Type']}**"
                        )
                        st.metric(
                            "Recorded sale price (INR)",
                            format_indian_rupees(
                                comparable["Verified Price (INR)"]
                            ),
                        )
                        st.metric(
                            "Area",
                            f"{comparable['Area (sq.ft.)']:,.0f} sq.ft",
                        )
                        st.metric(
                            "Distance",
                            f"{comparable['Distance (m)'] / 1000:.2f} km",
                        )
                        st.caption(
                            f"{comparable['Locality']} · {comparable['Sale Date']}"
                        )
                st.caption(
                    "Only administrator-approved completed sales with recorded "
                    "coordinates are shown. Search radius is 2 km; no demo rows, "
                    "approximate pins, or unverified listings are substituted."
                )

with market_tab:
    st.subheader("Historical dataset snapshot")
    st.caption(
        "This chart summarizes the local training dataset, not live market data. "
        "Only years present in the dataset are shown. Historical prices are "
        "converted using the latest published exchange rate, not historical rates."
    )
    if "year" in source_data and "price" in source_data:
        trend_data = source_data[["year", "price"]].copy()
        trend_data["year"] = pd.to_numeric(trend_data["year"], errors="coerce")
        trend_data["price"] = pd.to_numeric(trend_data["price"], errors="coerce")
        if "area_name" in source_data:
            trend_data["area_name"] = source_data["area_name"]
            locality_options = ["All localities"] + sorted(
                trend_data["area_name"].dropna().astype(str).unique().tolist()
            )
            selected_market_area = st.selectbox(
                "Locality",
                locality_options,
                key="market_trends_area",
            )
            if selected_market_area != "All localities":
                trend_data = trend_data[
                    trend_data["area_name"] == selected_market_area
                ]
        trend_data = trend_data.dropna(subset=["year", "price"])
        if trend_data.empty:
            st.info("There are no dated price records for this locality.")
        elif usd_inr_rate is None:
            st.error("INR market-trend values are unavailable without the exchange rate.")
        else:
            median_by_year = (
                trend_data.groupby("year", as_index=False)["price"]
                .median()
                .sort_values("year")
            )
            median_by_year["price"] *= usd_inr_rate
            chart_data = median_by_year.rename(
                columns={
                    "year": "Year",
                    "price": "Median recorded price (INR)",
                }
            )
            st.line_chart(
                chart_data,
                x="Year",
                y="Median recorded price (INR)",
            )
            st.dataframe(
                chart_data.style.format(
                    {
                        "Median recorded price (INR)": lambda value: (
                            format_indian_rupees(value)
                        )
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )
            if median_by_year["year"].nunique() < 2:
                st.caption(
                    "Only one year is available for this selection; no price trend "
                    "can be inferred."
                )
    else:
        st.info("This dataset has no year and price fields for a historical snapshot.")

with investment_tab:
    st.subheader("Rental yield and financing")
    last_valuation = st.session_state.get("last_valuation")
    if not last_valuation:
        st.info("Run a property valuation first; ROI estimates use its predicted value.")
    else:
        st.caption(
            "Planning scenario only. Adjust the assumptions; projected rent is "
            "calculated from the editable annual gross yield assumption."
        )
        rent_yield = st.slider(
            "Expected annual gross rent yield (%)",
            min_value=1.0,
            max_value=15.0,
            value=4.0,
            step=0.25,
            help="Editable planning assumption; this is not an observed rent quote.",
            key="investment_rent_yield",
        )
        annual_appreciation = st.slider(
            "Expected annual property appreciation (%)",
            min_value=0.0,
            max_value=15.0,
            value=5.0,
            step=0.25,
            help="Planning assumption used to estimate future property value and investor equity.",
            key="investment_annual_appreciation",
        )
        finance_col1, finance_col2 = st.columns(2)
        with finance_col1:
            down_payment_pct = st.slider(
                "Down payment (%)",
                min_value=0,
                max_value=100,
                value=20,
                help="Share of the estimated property value paid upfront.",
                key="investment_down_payment",
            )
            annual_interest_pct = st.slider(
                "Annual interest rate (%)",
                min_value=0.0,
                max_value=20.0,
                value=7.0,
                step=0.25,
                key="investment_interest_rate",
            )
        with finance_col2:
            loan_term_years = st.slider(
                "Loan tenure (years)",
                min_value=1,
                max_value=40,
                value=20,
                key="investment_loan_term",
            )
            monthly_maintenance = st.slider(
                "Expected monthly maintenance (INR)",
                min_value=0,
                max_value=500000,
                value=20000,
                step=5000,
                key="investment_maintenance",
            )
        try:
            investment_metrics = calculate_investment_metrics(
                property_value=float(last_valuation["predicted_value"]),
                annual_rent_yield_pct=float(rent_yield),
                down_payment_pct=float(down_payment_pct),
                annual_interest_pct=float(annual_interest_pct),
                loan_term_years=int(loan_term_years),
                monthly_maintenance=float(monthly_maintenance),
            )
            cash_flow_projection = project_investment_cash_flows(
                property_value=float(last_valuation["predicted_value"]),
                annual_rent_yield_pct=float(rent_yield),
                down_payment_pct=float(down_payment_pct),
                annual_interest_pct=float(annual_interest_pct),
                loan_term_years=int(loan_term_years),
                annual_appreciation_pct=float(annual_appreciation),
                monthly_maintenance=float(monthly_maintenance),
            )
        except ValueError as error:
            st.error(f"Could not calculate investment estimates: {error}")
        else:
            metric_columns = st.columns(3)
            metric_columns[0].metric(
                "Estimated monthly rent",
                format_indian_rupees(investment_metrics["monthly_rent"]),
            )
            metric_columns[1].metric(
                "Annual gross rental income",
                format_indian_rupees(
                    investment_metrics["annual_gross_rent"]
                ),
            )
            metric_columns[2].metric(
                "Estimated cap rate",
                f"{investment_metrics['cap_rate_pct']:.2f}%",
            )
            detail_columns = st.columns(3)
            detail_columns[0].metric(
                "Estimated monthly mortgage",
                format_indian_rupees(
                    investment_metrics["monthly_mortgage"]
                ),
            )
            detail_columns[1].metric(
                "Monthly cash flow after loan & maintenance",
                format_indian_rupees(
                    investment_metrics["monthly_cash_flow"]
                ),
            )
            detail_columns[2].metric(
                "Down payment",
                format_indian_rupees(
                    investment_metrics["down_payment"]
                ),
            )
            st.caption(
                "Cap rate = (annual gross rent − annual maintenance) ÷ property "
                "value. Amounts are calculated directly in INR. Mortgage payments "
                "exclude taxes, insurance, fees, vacancy, "
                "and other operating costs; actual financing and rent will vary."
            )
            st.markdown("**10-year cash flow and equity projection**")
            st.caption(
                "Projection uses the selected rent yield and appreciation assumptions. "
                "ROI includes cumulative operating cash flow and estimated equity growth "
                "relative to the initial down payment. Rent is estimated at the selected "
                "yield on projected property value; taxes, transaction costs, vacancy, "
                "and other costs are not modeled."
            )
            projection_table = pd.DataFrame(cash_flow_projection).rename(
                columns={
                    "year": "Year",
                    "gross_rent": "Gross rent (INR)",
                    "maintenance": "Maintenance (INR)",
                    "debt_service": "Debt service (INR)",
                    "net_cash_flow": "Net cash flow (INR)",
                    "cumulative_cash_flow": "Cumulative cash flow (INR)",
                    "property_value": "Estimated property value (INR)",
                    "remaining_loan": "Remaining loan (INR)",
                    "equity": "Estimated equity (INR)",
                    "roi_pct": "ROI (%)",
                }
            )
            currency_columns = [
                column for column in projection_table.columns
                if column.endswith("(INR)")
            ]
            st.dataframe(
                projection_table.style.format(
                    {
                        column: lambda value: format_indian_rupees(value)
                        for column in currency_columns
                    } | {"ROI (%)": lambda value: f"{value:.1f}%"},
                    na_rep="N/A",
                ),
                hide_index=True,
                use_container_width=True,
            )
            if down_payment_pct > 0:
                roi_chart_data = pd.DataFrame(
                    {
                        "Year": [row["year"] for row in cash_flow_projection],
                        "ROI (%)": [row["roi_pct"] for row in cash_flow_projection],
                    }
                )
                roi_chart = px.line(
                    roi_chart_data,
                    x="Year",
                    y="ROI (%)",
                    markers=True,
                    title="Projected 10-year investor ROI",
                )
                roi_chart.update_traces(
                    hovertemplate="Year %{x}<br>ROI %{y:.1f}%<extra></extra>"
                )
                roi_chart.update_layout(
                    yaxis_title="ROI on initial down payment",
                    xaxis_dtick=1,
                    hovermode="x unified",
                )
                roi_chart.add_hline(y=0, line_dash="dash", line_color="gray")
                st.plotly_chart(roi_chart, use_container_width=True)
            else:
                st.info(
                    "ROI relative to an initial down payment is undefined when the "
                    "down payment is 0%; the 10-year cash-flow projection is still shown."
                )

# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        AI-Based Real Estate Valuation • Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)