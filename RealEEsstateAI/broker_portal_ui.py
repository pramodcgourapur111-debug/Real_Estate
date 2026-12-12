"""
Interactive Broker Portal UI for RealEEsstateAI.
Provides photo capture via live camera or upload, interactive Leaflet location tagging,
AI listing copywriting, valuation benchmarking, listing management, and dashboard integration.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import html
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, MutableMapping
from urllib.parse import quote, urlencode
import folium
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from geopy.distance import geodesic
from streamlit_folium import st_folium

import broker_auth_manager
import broker_manager
import broker_valuation
import property_dataset
from india_finance import render_acquisition_calculator
from pdf_generator import generate_client_appraisal_pdf
from price_model import (
    MODEL_PATH as VERIFIED_MODEL_PATH,
    MIN_TRAINING_RECORDS,
    assess_valuation_readiness,
    load_or_train_model,
)
from proptech_features import format_indian_rupees
from vision_module import assess_photo_quality
from valuation_evidence import comparable_sales, confidence_from_comps
from xai_engine import explain_prediction


broker_browser_geolocation = components.declare_component(
    "ai_estate_broker_geolocation",
    path=str(Path(__file__).resolve().parent / "components" / "geolocation"),
)


def _store_broker_pin(state: MutableMapping[str, Any], latitude: float, longitude: float) -> None:
    latitude = float(latitude)
    longitude = float(longitude)
    if (
        not np.isfinite(latitude)
        or not np.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        raise ValueError("Latitude or longitude is outside the valid geographic range.")
    state["broker_pin_lat"] = latitude
    state["broker_pin_lon"] = longitude
    state["broker_pin_confirmed"] = True


def _sync_broker_pin_from_coordinate_inputs(
    state: MutableMapping[str, Any] | None = None,
) -> None:
    if state is None:
        state = st.session_state
    _store_broker_pin(
        state,
        state["broker_lat_input"],
        state["broker_lon_input"],
    )


def _is_new_broker_map_click(
    state: MutableMapping[str, Any],
    latitude: float,
    longitude: float,
    state_key: str = "_broker_last_map_click",
) -> bool:
    click = (float(latitude), float(longitude))
    if click == state.get(state_key):
        return False
    state[state_key] = click
    return True


def _city_key(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]", "", value.casefold())
    return {"bangalore": "bengaluru", "davanagere": "davangere"}.get(normalized, normalized)


def _geocode_broker_property_address(
    address: str,
    city: str,
    pincode: str,
    state: str,
) -> Any | None:
    from geopy.extra.rate_limiter import RateLimiter
    from geopy.geocoders import Nominatim

    address = address.strip()
    normalized_address = re.sub(
        r"\bwhite\s+field\b",
        "Whitefield",
        address,
        flags=re.IGNORECASE,
    )

    def build_query(address_part: str, include_pincode: bool) -> str:
        parts = (
            address_part,
            city.strip(),
            pincode.strip() if include_pincode else "",
            state.strip(),
            "India",
        )
        return ", ".join(part for part in parts if part)

    queries = [
        build_query(address, include_pincode=True),
        build_query(normalized_address, include_pincode=True),
        build_query(normalized_address, include_pincode=False),
        build_query(address, include_pincode=False),
    ]
    geolocator = Nominatim(user_agent="ai_estate_broker", timeout=6)
    geocode = RateLimiter(
        geolocator.geocode,
        min_delay_seconds=1,
        max_retries=0,
        swallow_exceptions=False,
    )
    for query in dict.fromkeys(queries):
        result = geocode(query, addressdetails=True)
        if result:
            return result
    return None


def _filter_broker_listings_by_query(
    listings: list[dict[str, Any]],
    query: str,
) -> list[dict[str, Any]]:
    terms = query.casefold().split()
    if not terms:
        return list(listings)

    searchable_fields = (
        "title",
        "headline",
        "property_type",
        "listing_type",
        "address",
        "city",
        "state",
        "pincode",
        "description",
        "furnishing",
        "broker_name",
        "broker_agency",
        "area_sqft",
        "price_inr",
        "bedrooms",
        "bathrooms",
        "balconies",
        "floor",
        "total_floors",
        "property_age",
        "rera_id",
    )
    matches = []
    for listing in listings:
        searchable_text = " ".join(
            str(listing.get(field, ""))
            for field in searchable_fields
        )
        amenities = listing.get("amenities", [])
        if isinstance(amenities, (list, tuple, set)):
            searchable_text += " " + " ".join(str(item) for item in amenities)
        bedrooms = listing.get("bedrooms")
        if bedrooms is not None:
            searchable_text += f" {bedrooms} bhk"
        searchable_text = searchable_text.casefold()
        if all(term in searchable_text for term in terms):
            matches.append(listing)
    return matches


def _set_broker_listing_search_mode(mode: str) -> None:
    st.session_state["_broker_listing_search_mode"] = mode


def _get_photo_bytes(
    photo_rel_path: str,
    listing_id: str,
) -> bytes | None:
    """Read stored photo file bytes safely."""
    return broker_manager.get_broker_listing_photo_bytes(
        photo_rel_path,
        listing_id,
    )


def _listing_gallery_images(
    listing: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    listing_id = str(listing.get("listing_id") or "")
    if not listing_id:
        return [], 0

    raw_photo_files = listing.get("photo_files", [])
    if not isinstance(raw_photo_files, (list, tuple)):
        raw_photo_files = []
    photo_paths = [
        str(path).strip()
        for path in raw_photo_files
        if str(path).strip()
    ]
    primary_photo = str(listing.get("primary_photo") or "").strip()
    if primary_photo:
        photo_paths = [primary_photo] + [
            path for path in photo_paths if path != primary_photo
        ]
    photo_paths = list(dict.fromkeys(photo_paths))

    photo_details = listing.get("photo_details", [])
    details_by_path = {
        str(photo.get("path")): photo
        for photo in photo_details
        if isinstance(photo, dict) and photo.get("path")
    } if isinstance(photo_details, (list, tuple)) else {}

    photos = []
    unavailable_count = 0
    seen_content_hashes = set()
    for photo_path in photo_paths:
        photo_bytes = _get_photo_bytes(photo_path, listing_id)
        if not photo_bytes:
            unavailable_count += 1
            continue
        content_hash = hashlib.sha256(photo_bytes).hexdigest()
        if content_hash in seen_content_hashes:
            continue
        seen_content_hashes.add(content_hash)
        metadata = details_by_path.get(photo_path, {})
        photos.append(
            {
                "path": photo_path,
                "bytes": photo_bytes,
                "filename": str(
                    metadata.get("filename")
                    or Path(photo_path).name
                ),
                "tag": str(metadata.get("tag") or ""),
            }
        )
    return photos, unavailable_count


def _set_listing_gallery_index(
    listing_id: str,
    index: int,
) -> None:
    st.session_state[f"_broker_gallery_index_{listing_id}"] = index


def _move_listing_gallery(
    listing_id: str,
    delta: int,
    photo_count: int,
) -> None:
    if photo_count < 1:
        return
    key = f"_broker_gallery_index_{listing_id}"
    current_index = int(st.session_state.get(key, 0))
    st.session_state[key] = (current_index + delta) % photo_count


@st.dialog("Property photo gallery", width="large")
def _show_listing_photo_viewer(
    listing_id: str,
    photos: list[dict[str, Any]],
) -> None:
    if not photos:
        st.info("No uploaded property photos are available.")
        return
    index_key = f"_broker_gallery_index_{listing_id}"
    current_index = int(st.session_state.get(index_key, 0)) % len(photos)
    previous, counter, following = st.columns([1, 2, 1])
    with previous:
        st.button(
            "← Previous",
            key=f"broker_gallery_viewer_previous_{listing_id}",
            disabled=len(photos) < 2,
            on_click=_move_listing_gallery,
            args=(listing_id, -1, len(photos)),
        )
    with counter:
        st.markdown(
            f"<div style='text-align:center;padding:.5rem'>"
            f"Image {current_index + 1} of {len(photos)}</div>",
            unsafe_allow_html=True,
        )
    with following:
        st.button(
            "Next →",
            key=f"broker_gallery_viewer_next_{listing_id}",
            disabled=len(photos) < 2,
            on_click=_move_listing_gallery,
            args=(listing_id, 1, len(photos)),
        )
    current_photo = photos[current_index]
    caption = current_photo["filename"]
    if current_photo["tag"]:
        caption = f"{caption} · {current_photo['tag']}"
    st.image(
        current_photo["bytes"],
        caption=caption,
        width="stretch",
    )


def _render_listing_gallery(listing: dict[str, Any]) -> None:
    listing_id = str(listing.get("listing_id") or "unknown")
    photos, unavailable_count = _listing_gallery_images(listing)
    if unavailable_count:
        st.warning(
            f"{unavailable_count} uploaded photo(s) could not be loaded from storage."
        )
    if not photos:
        st.info("No property photos were uploaded for this listing.")
        return

    index_key = f"_broker_gallery_index_{listing_id}"
    current_index = int(st.session_state.get(index_key, 0)) % len(photos)
    previous, image_column, following = st.columns([0.12, 0.76, 0.12])
    with previous:
        st.button(
            "‹",
            key=f"broker_gallery_previous_{listing_id}",
            help="Previous property photo",
            disabled=len(photos) < 2,
            on_click=_move_listing_gallery,
            args=(listing_id, -1, len(photos)),
        )
    with image_column:
        current_photo = photos[current_index]
        caption = current_photo["filename"]
        if current_photo["tag"]:
            caption = f"{caption} · {current_photo['tag']}"
        st.image(
            current_photo["bytes"],
            caption=caption,
            width="stretch",
        )
        st.caption(f"Image {current_index + 1}/{len(photos)}")
        if st.button(
            "Open full-screen gallery",
            key=f"broker_gallery_fullscreen_{listing_id}",
            use_container_width=True,
        ):
            _show_listing_photo_viewer(listing_id, photos)
    with following:
        st.button(
            "›",
            key=f"broker_gallery_next_{listing_id}",
            help="Next property photo",
            disabled=len(photos) < 2,
            on_click=_move_listing_gallery,
            args=(listing_id, 1, len(photos)),
        )

    for offset in range(0, len(photos), 5):
        thumbnail_columns = st.columns(min(5, len(photos) - offset))
        for photo_index in range(
            offset,
            min(offset + 5, len(photos)),
        ):
            photo = photos[photo_index]
            with thumbnail_columns[photo_index - offset]:
                st.image(photo["bytes"], width="stretch")
                st.button(
                    f"{photo_index + 1}",
                    key=f"broker_gallery_thumbnail_{listing_id}_{photo_index}",
                    type="secondary",
                    use_container_width=True,
                    on_click=_set_listing_gallery_index,
                    args=(listing_id, photo_index),
                )


def render_broker_portal(
    default_lat: float,
    default_lon: float,
    usd_inr_rate: float | None = None,
):
    """Render the full Broker Portal view in Streamlit, gated behind broker authentication."""
    if not broker_auth_manager.is_broker_authenticated():
        broker_auth_manager.render_broker_login_card()
        return

    current_broker = broker_auth_manager.get_current_broker() or {}
    _render_broker_profile_card(current_broker)

    _, top_c2 = st.columns([5, 1])
    with top_c2:
        if st.button("Logout Broker", key="broker_portal_logout_btn", help="Sign out of the broker workspace", use_container_width=True):
            broker_auth_manager.logout_broker()

    publish_tab, manage_tab, analytics_tab, valuation_tools_tab = st.tabs(
        [
            "Publish New Property",
            "My Broker Listings & Leads",
            "Portfolio Analytics",
            "Evidence-first Valuation Tools",
        ]
    )

    with publish_tab:
        _render_publish_form(default_lat, default_lon, current_broker=current_broker)

    with manage_tab:
        _render_listings_management(usd_inr_rate, current_broker=current_broker)

    with analytics_tab:
        _render_broker_analytics(usd_inr_rate)

    with valuation_tools_tab:
        _render_broker_valuation_workspace()


def _approved_sales_snapshot() -> pd.DataFrame:
    return property_dataset.get_verified_sales_dataframe()


def _render_broker_valuation_workspace() -> None:
    st.subheader("Batch valuation & client appraisal")
    st.caption(
        "Production valuations use approved, recent INR sales only. Each batch row "
        "also requires at least 50 approved sales in its exact city/locality."
    )
    try:
        approved_sales = _approved_sales_snapshot()
        dashboard = property_dataset.get_dataset_dashboard()
    except (property_dataset.DatasetPersistenceError, OSError) as error:
        st.error(f"Could not load approved transaction data: {error}")
        return

    model_bundle = None
    model_error = None
    if dashboard["ready"]:
        try:
            model_bundle = load_or_train_model(
                approved_sales,
                model_path=VERIFIED_MODEL_PATH,
                allow_training=False,
            )
        except (
            OSError,
            ValueError,
            TypeError,
            RuntimeError,
            ImportError,
            AttributeError,
        ) as error:
            model_error = str(error)
    if model_bundle is None:
        st.session_state.pop("broker_batch_valuation_result", None)
    readiness = assess_valuation_readiness(
        approved_sales,
        model_bundle,
        model_error=model_error,
        pending_records=dashboard["pending_records"],
    )
    st.metric(
        "Approved valid recent INR sales",
        f"{readiness['valid_records']}/{MIN_TRAINING_RECORDS}",
    )
    if not readiness["available"]:
        st.warning(
            "Batch valuation is disabled: " + readiness["reason"]
        )

    uploaded = st.file_uploader(
        "Upload property CSV for batch valuation",
        type=["csv"],
        key="broker_batch_valuation_csv",
        help=(
            "Required columns: state, district, city, locality, property_type, "
            "built_up_area_sqft, bedrooms, bathrooms, property_age_years. "
            "Optional: taluk, pincode, carpet_area_sqft, floors, parking_spaces, "
            "amenities, latitude and longitude."
        ),
    )
    if uploaded is None:
        return
    if uploaded.size > 10 * 1024 * 1024:
        st.error("CSV upload exceeds the 10 MB limit.")
        return
    upload_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
    if st.session_state.get("_broker_batch_upload_hash") != upload_hash:
        st.session_state.pop("broker_batch_valuation_result", None)
        st.session_state["_broker_batch_upload_hash"] = upload_hash
    try:
        batch = pd.read_csv(uploaded)
        validated = broker_valuation.validate_batch_csv(batch)
    except (
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ) as error:
        st.error(f"Could not validate uploaded CSV: {error}")
        return
    st.caption(f"Validated {len(validated)} row(s).")
    if st.button(
        "Validate rows and value eligible localities",
        type="primary",
        key="broker_run_batch_valuation",
    ):
        try:
            st.session_state["broker_batch_valuation_result"] = broker_valuation.value_batch(
                validated,
                approved_sales,
                model_bundle,
            )
        except (ValueError, RuntimeError, TypeError) as error:
            st.error(f"Batch valuation failed: {error}")

    enriched = st.session_state.get("broker_batch_valuation_result")
    if not isinstance(enriched, pd.DataFrame):
        return
    st.dataframe(enriched, hide_index=True, use_container_width=True)
    st.download_button(
        "Download enriched CSV",
        data=enriched.to_csv(index=False).encode("utf-8-sig"),
        file_name="ai-estate-enriched-valuations.csv",
        mime="text/csv",
        key="broker_batch_enriched_download",
    )
    successful = enriched.index[enriched["valuation_status"].eq("Valuation ready")].tolist()
    if not successful:
        st.info("No row has enough approved locality evidence for a client appraisal report.")
        return
    selected_index = st.selectbox(
        "Select a successfully valued property for its client PDF",
        successful,
        format_func=lambda index: (
            f"Row {index + 1}: {enriched.loc[index].get('locality', '')}, "
            f"{enriched.loc[index].get('city', '')} · "
            f"{format_indian_rupees(float(enriched.loc[index]['predicted_value_inr']))}"
        ),
        key="broker_appraisal_row",
    )
    selected = enriched.loc[selected_index]
    details = {
        key: selected.get(key)
        for key in (
            "state",
            "district",
            "taluk",
            "pincode",
            "city",
            "locality",
            "property_type",
            "built_up_area_sqft",
            "carpet_area_sqft",
            "bedrooms",
            "bathrooms",
            "property_age_years",
            "floor_number",
            "total_floors",
            "amenities",
            "latitude",
            "longitude",
        )
    }
    try:
        explanation = explain_prediction(model_bundle, details)
        comps = comparable_sales(approved_sales, details)
        confidence = confidence_from_comps(
            comps,
            locality=str(details.get("locality") or ""),
            city=str(details.get("city") or ""),
            approved_sales=approved_sales,
        )
        local_baseline = None
        if confidence["local_records"]:
            area = pd.to_numeric(
                pd.Series(
                    [
                        details.get("carpet_area_sqft")
                        or details.get("built_up_area_sqft")
                        or 0
                    ]
                ),
                errors="coerce",
            ).iloc[0]
            if pd.notna(area) and area > 0:
                local_baseline = confidence["median_rate_inr_sqft"] * float(area)
        explanation = explain_prediction(
            model_bundle,
            details,
            reference_baseline_inr=local_baseline,
        )
    except (ImportError, KeyError, TypeError, ValueError, RuntimeError) as error:
        st.error(f"Could not prepare client appraisal evidence: {error}")
        return
    st.metric(
        "Local comparable evidence score",
        f"{confidence['score']:.1f}%",
        f"{confidence['local_records']} approved sales",
    )
    acquisition = render_acquisition_calculator(
        float(selected["predicted_value_inr"]),
        float(details.get("built_up_area_sqft") or 0),
        carpet_area_sqft=(
            float(details["carpet_area_sqft"])
            if details.get("carpet_area_sqft")
            else None
        ),
        context_id=f"broker:{selected_index}:{details.get('city')}:{details.get('locality')}",
    )
    photo_uploads = st.file_uploader(
        "Optional appraisal report photos",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="broker_client_appraisal_photos",
    )
    report_photos = []
    if photo_uploads:
        from photo_analyzer import validate_image_file

        for upload in photo_uploads[:4]:
            content = upload.getvalue()
            valid, reason, _ = validate_image_file(upload)
            if not valid:
                st.error(f"{upload.name}: {reason}")
                continue
            report_photos.append(
                {"filename": upload.name, "category": "Supplemental photo", "content": content}
            )
    try:
        report_bytes = generate_client_appraisal_pdf(
            property_details={
                key: value
                for key, value in details.items()
                if value is not None and not pd.isna(value)
            },
            lower_bound_inr=float(selected["lower_bound_inr"]),
            upper_bound_inr=float(selected["upper_bound_inr"]),
            confidence_pct=float(confidence["score"]),
            contributions=explanation["contributions"],
            comps=comps.to_dict(orient="records"),
            acquisition=acquisition,
            photos=report_photos,
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        st.error(f"Could not generate the broker appraisal PDF: {error}")
        return
    st.download_button(
        "Generate Client Appraisal PDF",
        data=report_bytes,
        file_name="ai-estate-broker-client-appraisal.pdf",
        mime="application/pdf",
        key="broker_client_appraisal_pdf",
    )


def _render_publish_form(
    default_lat: float,
    default_lon: float,
    current_broker: dict | None = None,
):
    """Render the interactive property submission form with Leaflet location & camera capture."""
    st.subheader("1. Live On-Site Camera & Property Photo Studio")
    st.caption("Capture photos live on-site with your phone or laptop camera, or upload high-resolution images. Our vision engine assesses clarity and lighting automatically.")

    if "broker_camera_gallery" not in st.session_state:
        st.session_state.broker_camera_gallery = []

    photo_col1, photo_col2 = st.columns([1.2, 1.0])
    
    with photo_col1:
        st.markdown("##### Live On-Site Camera Capture")
        camera_scene = st.selectbox(
            "Select Room / Scene Tag:",
            ["Living Room", "Master Bedroom", "Modern Kitchen", "Bathroom", "Exterior Facade", "Balcony View", "Dining Area"],
            key="broker_camera_scene_tag",
        )
        camera_photo = st.camera_input("Capture Live Property Photo (Mobile / Laptop Camera)", key="broker_live_camera_input")
        
        if camera_photo is not None:
            c_add1, c_add2 = st.columns([1, 1])
            with c_add1:
                if st.button("➕ Add Camera Photo to Gallery", key="btn_add_camera_photo_to_gallery", type="primary", use_container_width=True):
                    photo_bytes = camera_photo.getvalue()
                    tag_clean = camera_scene.lower().replace(" ", "_")
                    timestamp_str = datetime.now(timezone.utc).strftime("%H%M%S")
                    new_item = {
                        "filename": f"{tag_clean}_{timestamp_str}.jpg",
                        "bytes": photo_bytes,
                        "tag": camera_scene,
                        "is_primary": len(st.session_state.broker_camera_gallery) == 0,
                    }
                    st.session_state.broker_camera_gallery.append(new_item)
                    st.success(f"Added {camera_scene} photo to listing gallery!")
                    st.rerun()
            with c_add2:
                if st.button("Clear Live Camera", key="btn_clear_live_camera", use_container_width=True):
                    st.rerun()
    
    with photo_col2:
        st.markdown("##### Upload High-Resolution Property Files")
        uploaded_photos = st.file_uploader(
            "Upload Photos (Living, Bedroom, Kitchen, Exterior)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="broker_file_uploader",
        )
        if st.session_state.broker_camera_gallery:
            if st.button("Clear All Camera Photos", key="btn_clear_all_camera_gallery"):
                st.session_state.broker_camera_gallery = []
                st.rerun()

    # Collect all photos (both multi-shot camera gallery + live camera + file uploads)
    st_photos = list(st.session_state.broker_camera_gallery)
    
    # If a live camera photo was taken but not yet added to gallery, include it as well
    if camera_photo is not None:
        already_added = any(p.get("bytes") == camera_photo.getvalue() for p in st_photos)
        if not already_added:
            st_photos.append({
                "filename": f"live_camera_{camera_scene.lower().replace(' ', '_')}.jpg",
                "bytes": camera_photo.getvalue(),
                "tag": camera_scene,
                "is_primary": len(st_photos) == 0,
            })
    
    if uploaded_photos:
        for idx, up in enumerate(uploaded_photos):
            st_photos.append({
                "filename": up.name,
                "bytes": up.getvalue(),
                "tag": "Uploaded File",
                "is_primary": (len(st_photos) == 0 and idx == 0),
            })

    if st_photos:
        st.markdown(f"**{len(st_photos)} property photo(s) attached:**")
        preview_cols = st.columns(min(len(st_photos), 4))
        for p_idx, p_data in enumerate(st_photos):
            with preview_cols[p_idx % 4]:
                st.image(p_data["bytes"], caption=f"{p_data.get('tag', 'Photo')}: {p_data['filename']}", width="stretch")
                try:
                    q_res = assess_photo_quality(p_data["bytes"])
                    stars = q_res.get("stars", 4)
                    st.caption(f"Clarity: {'★' * stars}{'☆' * (5 - stars)} ({q_res.get('quality_score', 80):.0f}/100)")
                except Exception as error:
                    st.warning(
                        f"Photo quality analysis unavailable for "
                        f"{p_data['filename']}: {error}"
                    )

    st.markdown("---")
    st.subheader("2. Pin Location via Interactive Leaflet Map")
    st.caption("Click anywhere on the interactive map to precisely pin the building entrance or plot boundaries.")

    # Geolocation session state
    if "broker_pin_lat" not in st.session_state:
        st.session_state.broker_pin_lat = float(default_lat)
    if "broker_pin_lon" not in st.session_state:
        st.session_state.broker_pin_lon = float(default_lon)
    if "broker_pin_confirmed" not in st.session_state:
        st.session_state.broker_pin_confirmed = False

    loc_btn_col, search_addr_col = st.columns([1, 2])
    with loc_btn_col:
        gps_data = broker_browser_geolocation(
            key="broker_browser_geolocation",
            default={"status": "idle"},
        )
        if isinstance(gps_data, dict) and gps_data.get("status") == "success":
            request_id = gps_data.get("request_id")
            if request_id != st.session_state.get("_broker_last_gps_request_id"):
                st.session_state["_broker_last_gps_request_id"] = request_id
                try:
                    gps_lat = float(gps_data.get("latitude"))
                    gps_lon = float(gps_data.get("longitude"))
                except (TypeError, ValueError, OverflowError):
                    st.error("The browser returned invalid GPS coordinates.")
                else:
                    if (
                        np.isfinite(gps_lat)
                        and np.isfinite(gps_lon)
                        and -90 <= gps_lat <= 90
                        and -180 <= gps_lon <= 180
                    ):
                        st.session_state.last_gps_coords = (gps_lat, gps_lon)
                        _store_broker_pin(st.session_state, gps_lat, gps_lon)
                        st.success(f"GPS locked: {gps_lat:.4f}, {gps_lon:.4f}")
                    else:
                        st.error("The browser returned coordinates outside the valid range.")
        elif isinstance(gps_data, dict) and gps_data.get("status") == "error":
            st.warning(
                f"{gps_data.get('message', 'Location access failed')} "
                "You can still select a location on the map."
            )

    with search_addr_col:
        manual_search = st.text_input(
            "Search neighborhood or city to center map",
            value="",
            placeholder="e.g. Indiranagar, Whitefield, Koramangala",
            key="broker_search_neighborhood",
        )
        if manual_search and st.button("Search Location", key="broker_geocode_btn"):
            try:
                from geopy.geocoders import Nominatim
                geo = Nominatim(user_agent="ai_estate_broker", timeout=6)
                res = geo.geocode(manual_search)
                if res:
                    _store_broker_pin(st.session_state, res.latitude, res.longitude)
                    st.rerun()
                else:
                    st.warning("Location not found. Please try another query or click the map directly.")
            except Exception as e:
                st.error(f"Search error: {e}")

    # Build Interactive Leaflet Map for Broker
    curr_lat = float(st.session_state.broker_pin_lat)
    curr_lon = float(st.session_state.broker_pin_lon)

    broker_leaflet_map = folium.Map(
        location=[curr_lat, curr_lon],
        zoom_start=15,
        tiles=None,
        control_scale=True,
    )
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri",
        name="Satellite Imagery",
        show=False,
    ).add_to(broker_leaflet_map)
    folium.TileLayer(
        "OpenStreetMap",
        name="Street Map",
        show=True,
    ).add_to(broker_leaflet_map)

    # Marker for the current pinned property
    folium.Marker(
        [curr_lat, curr_lon],
        tooltip="Property Pin (Click anywhere on map to relocate)",
        popup=f"Selected Property Coordinates:<br>Lat: {curr_lat:.5f}<br>Lon: {curr_lon:.5f}",
        icon=folium.Icon(color="red", icon="home", prefix="fa"),
    ).add_to(broker_leaflet_map)

    # 500m & 1km radius circles around property
    folium.Circle([curr_lat, curr_lon], radius=500, color="#10b981", weight=1.5, fill=False, tooltip="500m Neighborhood Walkability").add_to(broker_leaflet_map)
    folium.Circle([curr_lat, curr_lon], radius=1000, color="#3b82f6", weight=1.5, fill=False, tooltip="1 km Vicinity").add_to(broker_leaflet_map)
    folium.LayerControl(collapsed=True).add_to(broker_leaflet_map)

    map_interaction = st_folium(
        broker_leaflet_map,
        height=380,
        width="stretch",
        returned_objects=["last_clicked"],
        key="broker_leaflet_pin_map",
    )

    # Handle map click event to update pinned coordinates
    if isinstance(map_interaction, dict) and map_interaction.get("last_clicked"):
        click_lat = map_interaction["last_clicked"].get("lat")
        click_lon = map_interaction["last_clicked"].get("lng")
        if click_lat is not None and click_lon is not None:
            if _is_new_broker_map_click(st.session_state, click_lat, click_lon) and (
                abs(click_lat - curr_lat) > 0.0001 or abs(click_lon - curr_lon) > 0.0001
            ):
                _store_broker_pin(st.session_state, click_lat, click_lon)
                st.rerun()

    # Reverse geocode the pinned coordinates
    geo_details = broker_manager.reverse_geocode_coords(curr_lat, curr_lon)
    if geo_details.get("geocoding_error"):
        st.warning(
            "Reverse geocoding failed; enter the address manually. "
            f"{geo_details['geocoding_error']}"
        )

    st.session_state["broker_lat_input"] = curr_lat
    st.session_state["broker_lon_input"] = curr_lon
    coord_display_c1, coord_display_c2, coord_display_c3 = st.columns([1, 1, 2])
    with coord_display_c1:
        prop_lat = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            format="%.6f",
            key="broker_lat_input",
            on_change=_sync_broker_pin_from_coordinate_inputs,
        )
    with coord_display_c2:
        prop_lon = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            format="%.6f",
            key="broker_lon_input",
            on_change=_sync_broker_pin_from_coordinate_inputs,
        )
    with coord_display_c3:
        st.markdown(f"**Reverse Geocoded Location:**  \n`{geo_details.get('full_address') or 'Coordinates selected'}`")

    st.markdown("---")
    st.subheader("3. Property Specifications & Commercial Details")

    spec_c1, spec_c2 = st.columns(2)
    with spec_c1:
        prop_title = st.text_input("Property / Project Title*", value="", placeholder="e.g. Prestige Lakeview 3 BHK Luxury Apartment", key="broker_form_title")
        prop_type = st.selectbox(
            "Property Type*",
            [
                "Select property type",
                "Apartment / Flat",
                "Independent House / Villa",
                "Plot / Land",
                "Commercial Space",
                "Penthouse",
            ],
            key="broker_form_type",
        )
        listing_type = st.selectbox(
            "Listing Purpose*",
            ["Select listing purpose", "For Sale", "For Rent / Lease"],
            key="broker_form_listing_type",
        )
        price_label = (
            "Monthly Rent (INR)*"
            if listing_type == "For Rent / Lease"
            else "Asking Price (INR)*"
        )
        asking_price = st.number_input(
            price_label,
            min_value=0,
            value=0,
            step=50000,
            format="%d",
            key="broker_form_price",
        )
        
        formatted_price = format_indian_rupees(float(asking_price))
        st.caption(f"{price_label.removesuffix('*')} preview: **{formatted_price}**")

    with spec_c2:
        bedrooms = st.selectbox(
            "Bedrooms / BHK",
            ["Not provided", 1, 2, 3, 4, 5, 6],
            key="broker_form_bhk",
        )
        bathrooms = st.selectbox(
            "Bathrooms",
            ["Not provided", 1, 2, 3, 4, 5],
            key="broker_form_bath",
        )
        balconies = st.selectbox(
            "Balconies",
            ["Not provided", 0, 1, 2, 3, 4],
            key="broker_form_balcony",
        )
        area_label = (
            "Plot Area (sq.ft)*"
            if prop_type == "Plot / Land"
            else "Super Built-up Area (sq.ft)*"
        )
        area_sqft = st.number_input(
            area_label,
            min_value=0.0,
            value=0.0,
            step=25.0,
            format="%.1f",
            key="broker_form_area",
        )
        
        if area_sqft > 0:
            calc_ppsf = asking_price / area_sqft
            st.caption(
                f"Calculated Rate: **{format_indian_rupees(calc_ppsf)}/sq.ft**"
            )
        else:
            st.caption("Enter the area to calculate price per square foot.")

    spec_c3, spec_c4, spec_c5 = st.columns(3)
    with spec_c3:
        furnishing = st.selectbox(
            "Furnishing Status",
            ["Not provided", "Semi-Furnished", "Furnished", "Unfurnished"],
            key="broker_form_furnishing",
        )
    with spec_c4:
        floor_num = st.selectbox(
            "Property Floor",
            ["Not provided", *range(0, 51)],
            key="broker_form_floor",
        )
    with spec_c5:
        total_floors = st.selectbox(
            "Total Building Floors",
            ["Not provided", *range(1, 101)],
            key="broker_form_total_floors",
        )

    with st.expander("Additional property details (optional)"):
        detail_c1, detail_c2, detail_c3 = st.columns(3)
        with detail_c1:
            carpet_area_sqft = st.number_input(
                "Carpet area (sq.ft)",
                min_value=0.0,
                value=0.0,
                key="broker_form_carpet_area",
            )
            built_up_area_sqft = st.number_input(
                "Built-up area (sq.ft)",
                min_value=0.0,
                value=0.0,
                key="broker_form_built_up_area",
            )
            plot_area_sqft = st.number_input(
                "Plot area (sq.ft)",
                min_value=0.0,
                value=0.0,
                key="broker_form_plot_area",
            )
        with detail_c2:
            super_built_up_area_sqft = st.number_input(
                "Super built-up area (sq.ft)",
                min_value=0.0,
                value=0.0,
                key="broker_form_super_built_up_area",
            )
            age_choice = st.selectbox(
                "Property age",
                ["Not provided", "New / 0 years", *range(1, 101)],
                key="broker_form_property_age",
            )
            facing = st.selectbox(
                "Facing direction",
                [
                    "Not provided",
                    "North",
                    "North-East",
                    "East",
                    "South-East",
                    "South",
                    "South-West",
                    "West",
                    "North-West",
                ],
                key="broker_form_facing",
            )
        with detail_c3:
            parking_availability = st.selectbox(
                "Parking availability",
                [
                    "Not provided",
                    "No dedicated parking",
                    "Open parking",
                    "Covered parking",
                    "Open and covered parking",
                ],
                key="broker_form_parking",
            )
            security_deposit_inr = st.number_input(
                "Security deposit (INR, if applicable)",
                min_value=0,
                value=0,
                key="broker_form_security_deposit",
            )
            maintenance_charges_inr = st.number_input(
                "Maintenance (INR/month, if applicable)",
                min_value=0,
                value=0,
                key="broker_form_maintenance",
            )
        negotiability = st.selectbox(
            "Negotiability",
            ["Not provided", "Negotiable", "Not negotiable"],
            key="broker_form_negotiability",
        )

    st.markdown("##### Locality & Address Details")
    resolved_pincode = st.session_state.pop("_broker_resolved_pincode", None)
    if resolved_pincode:
        st.session_state["broker_form_pincode"] = resolved_pincode
    address_search_notice = st.session_state.pop(
        "_broker_address_search_notice",
        None,
    )
    addr_c1, addr_c2, addr_c3 = st.columns([2, 1, 1])
    with addr_c1:
        address_text = st.text_input("Street Address / Neighborhood*", value=geo_details.get("address") or "", placeholder="e.g. 100 Feet Road, Indiranagar", key="broker_form_address")
    with addr_c2:
        city_text = st.text_input("City*", value=geo_details.get("city") or "", key="broker_form_city")
    with addr_c3:
        pincode_text = st.text_input("Pincode", value=geo_details.get("pincode") or "", key="broker_form_pincode")
    location_c1, location_c2, location_c3 = st.columns(3)
    with location_c1:
        locality_text = st.text_input(
            "Locality",
            value=geo_details.get("address") or "",
            key="broker_form_locality",
        )
    with location_c2:
        area_name_text = st.text_input(
            "Area / neighborhood",
            value="",
            key="broker_form_area_name",
        )
    with location_c3:
        state_text = st.text_input(
            "State",
            value=geo_details.get("state") or "",
            key="broker_form_state",
        )
    nearby_landmarks = st.text_input(
        "Nearby landmarks",
        value="",
        placeholder="Enter broker-provided landmarks, if any",
        key="broker_form_landmarks",
    )
    st.caption(
        "The map initially centers on a default location. Confirm the property's "
        "actual pin using GPS, address search, map click, or coordinate inputs before publishing."
    )

    if address_search_notice:
        st.info(address_search_notice)

    if st.button("Set map from property address", key="broker_geocode_property_address"):
        try:
            result = _geocode_broker_property_address(
                address_text,
                city_text,
                pincode_text,
                geo_details.get("state", ""),
            )
            if result:
                _store_broker_pin(st.session_state, result.latitude, result.longitude)
                raw_address = getattr(result, "raw", {})
                address_details = (
                    raw_address.get("address", {})
                    if isinstance(raw_address, dict)
                    else {}
                )
                resolved_postcode = (
                    address_details.get("postcode")
                    if isinstance(address_details, dict)
                    else None
                )
                if resolved_postcode:
                    resolved_postcode = str(resolved_postcode)
                    if resolved_postcode != pincode_text.strip():
                        st.session_state["_broker_resolved_pincode"] = resolved_postcode
                        st.session_state["_broker_address_search_notice"] = (
                            f"Map pin matched {result.address}. Pincode updated to "
                            f"{resolved_postcode} to match the resolved location."
                        )
                    else:
                        st.session_state["_broker_address_search_notice"] = (
                            f"Map pin matched {result.address}."
                        )
                else:
                    st.session_state["_broker_address_search_notice"] = (
                        f"Map pin matched {result.address}. Check that the pincode "
                        "matches the property before submitting."
                    )
                st.rerun()
            else:
                st.warning("Property address not found. Refine the address or pin the property on the map.")
        except Exception as error:
            st.error(f"Address search failed: {error}")

    pinned_city = str(geo_details.get("city") or "").strip()
    entered_city = city_text.strip()
    location_city_mismatch = bool(
        pinned_city
        and entered_city
        and _city_key(pinned_city) != _city_key(entered_city)
        and _city_key(pinned_city) not in _city_key(entered_city)
        and _city_key(entered_city) not in _city_key(pinned_city)
    )
    if location_city_mismatch:
        st.warning(
            f"The map pin resolves to {pinned_city}, but the listing city is {entered_city}. "
            "Use the property-address search, GPS, or map to correct the pin before publishing."
        )

    st.markdown("##### Amenities Checklist")
    amenity_options = [
        "Covered Parking",
        "24/7 Security",
        "Power Backup",
        "High-speed Lift",
        "24/7 Water Supply",
        "Gymnasium",
        "Swimming Pool",
        "Club House",
        "Children Play Area",
        "CCTV Surveillance",
        "Piped Gas",
        "Private Garden",
        "Landscaped Garden",
        "Rainwater Harvesting",
        "EV Charging Station",
        "Intercom Facility",
        "Jogging Track",
        "Vaastu Compliant",
    ]
    selected_amenities = st.multiselect(
        "Select Available Amenities",
        amenity_options,
        default=[],
        key="broker_form_amenities",
    )
    other_amenities_text = st.text_input(
        "Other amenities (comma-separated)",
        key="broker_form_other_amenities",
    )
    amenities = list(selected_amenities)
    amenity_keys = {str(item).strip().casefold() for item in amenities}
    for amenity in re.split(r"[,;\n]", other_amenities_text):
        clean_amenity = amenity.strip()
        if clean_amenity and clean_amenity.casefold() not in amenity_keys:
            amenities.append(clean_amenity)
            amenity_keys.add(clean_amenity.casefold())

    st.markdown("##### Legal and additional information")
    legal_c1, legal_c2 = st.columns(2)
    with legal_c1:
        approval_details = st.text_input(
            "Approval details",
            key="broker_form_approval_details",
        )
        ownership_type = st.selectbox(
            "Ownership type",
            [
                "Not provided",
                "Freehold",
                "Leasehold",
                "Co-operative society",
                "Other",
            ],
            key="broker_form_ownership_type",
        )
    with legal_c2:
        property_documents_status = st.selectbox(
            "Property documents status",
            [
                "Not provided",
                "Available",
                "Pending",
                "Not available",
            ],
            key="broker_form_documents_status",
        )
        additional_information = st.text_area(
            "Additional property information",
            key="broker_form_additional_information",
        )

    st.markdown("---")
    st.subheader("4. Broker / Agency Credentials")
    st.caption("Review the contact and registration details from your authenticated broker profile.")

    broker_name_default = (current_broker or {}).get("full_name") or ""
    broker_phone_default = (current_broker or {}).get("phone") or ""
    broker_agency_default = (current_broker or {}).get("agency_name") or ""
    broker_rera_default = (current_broker or {}).get("rera_id") or ""

    broker_c1, broker_c2, broker_c3, broker_c4 = st.columns(4)
    with broker_c1:
        broker_name = st.text_input("Broker Full Name*", value=broker_name_default, key="broker_form_name")
    with broker_c2:
        broker_phone = st.text_input("WhatsApp / Phone Number*", value=broker_phone_default, key="broker_form_phone")
    with broker_c3:
        broker_agency = st.text_input("Agency / Firm Name", value=broker_agency_default, key="broker_form_agency")
    with broker_c4:
        rera_id = st.text_input("RERA Registration ID", value=broker_rera_default, key="broker_form_rera")

    st.markdown("---")
    st.subheader("5. ✨ AI Marketing Copy & Valuation Benchmark")

    ai_copy_col, ai_val_col = st.columns([1, 1])
    
    with ai_copy_col:
        st.markdown("**Fact-based listing draft**")
        st.caption(
            "Create editable listing text from entered details only; "
            "no amenities or property features are inferred."
        )
        
        if st.button("Create fact-based listing draft", key="broker_ai_generate_btn"):
            copy_details = {
                "title": prop_title,
                "property_type": prop_type,
                "listing_type": listing_type,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "area_sqft": area_sqft,
                "furnishing": furnishing,
                "floor": floor_num,
                "address": address_text,
                "city": city_text,
                "amenities": amenities,
                "price_inr": asking_price,
            }
            generated_copy = broker_manager.generate_smart_listing_copy(copy_details)
            st.session_state["broker_generated_headline"] = generated_copy.get("headline", "")
            st.session_state["broker_generated_desc"] = generated_copy.get("description", "")
            st.session_state["broker_generated_features"] = generated_copy.get("key_features", [])
            st.success("Draft created from the entered property details.")

        current_headline = st.text_input(
            "Listing Headline",
            value=st.session_state.get("broker_generated_headline", ""),
            key="broker_headline_input",
        )
        current_description = st.text_area(
            "Marketing Description",
            value=st.session_state.get("broker_generated_desc", ""),
            height=120,
            key="broker_desc_input",
        )

    with ai_val_col:
        st.markdown("**AI Valuation & Market Check**")
        st.info(
            "A verified INR estimate is not available in the broker publishing form. "
            "Use the Property Value Estimator, which checks approved-sale and model readiness."
        )

    st.markdown("---")
    # Submit button
    if st.button("Publish Broker Listing to Main Dashboard", type="primary", use_container_width=True, key="broker_publish_btn"):
        # Validations
        if not prop_title.strip():
            st.error("Please enter a property title.")
            return
        if prop_type == "Select property type":
            st.error("Please select the property's type.")
            return
        if listing_type == "Select listing purpose":
            st.error("Please select whether the property is for sale or rent.")
            return
        if asking_price <= 0:
            st.error("Enter a positive asking price or monthly rent in INR.")
            return
        if area_sqft <= 0:
            st.error("Enter the property's super built-up or plot area.")
            return
        if not address_text.strip():
            st.error("Please enter a street address or neighborhood.")
            return
        if not city_text.strip():
            st.error("Please enter the property's city.")
            return
        if location_city_mismatch:
            st.error("The map pin and listing city do not match. Correct the pin before publishing.")
            return
        if not st.session_state.get("broker_pin_confirmed", False):
            st.error(
                "Confirm the property's actual location using GPS, address search, "
                "the map, or coordinate inputs before publishing."
            )
            return
        if not broker_name.strip() or not broker_phone.strip():
            st.error("Please provide broker name and phone number.")
            return
        if len(re.sub(r"\D", "", broker_phone)) < 10:
            st.error("Enter a broker phone number with at least 10 digits.")
            return
        if not st_photos:
            st.warning("Please attach at least one photo (click live photo or upload) so buyers can inspect the property.")
            return

        if age_choice == "New / 0 years":
            property_age = 0
        else:
            property_age = _optional_form_number(age_choice)
        bedroom_count = _optional_form_number(bedrooms)
        bathroom_count = _optional_form_number(bathrooms)
        balcony_count = _optional_form_number(balconies)
        floor_value = _optional_form_number(floor_num)
        total_floor_count = _optional_form_number(total_floors)
        listing_record = {
            "title": prop_title.strip(),
            "property_type": prop_type,
            "listing_type": listing_type,
            "price_inr": int(asking_price),
            "monthly_rent_inr": (
                int(asking_price)
                if listing_type == "For Rent / Lease"
                else None
            ),
            "bedrooms": bedroom_count,
            "bhk_configuration": (
                f"{bedroom_count} BHK"
                if bedroom_count is not None
                else None
            ),
            "bathrooms": bathroom_count,
            "balconies": balcony_count,
            "area_sqft": float(area_sqft),
            "super_built_up_area_sqft": (
                float(super_built_up_area_sqft)
                if super_built_up_area_sqft > 0
                else (
                    float(area_sqft)
                    if prop_type != "Plot / Land"
                    else None
                )
            ),
            "built_up_area_sqft": (
                float(built_up_area_sqft)
                if built_up_area_sqft > 0
                else None
            ),
            "carpet_area_sqft": (
                float(carpet_area_sqft)
                if carpet_area_sqft > 0
                else None
            ),
            "plot_area_sqft": (
                float(plot_area_sqft)
                if plot_area_sqft > 0
                else (
                    float(area_sqft)
                    if prop_type == "Plot / Land"
                    else None
                )
            ),
            "furnishing": (
                None if furnishing == "Not provided" else furnishing
            ),
            "floor": floor_value,
            "total_floors": total_floor_count,
            "property_age": property_age,
            "facing": None if facing == "Not provided" else facing,
            "parking_availability": (
                None
                if parking_availability == "Not provided"
                else parking_availability
            ),
            "security_deposit_inr": (
                int(security_deposit_inr)
                if security_deposit_inr > 0
                else None
            ),
            "maintenance_charges_inr": (
                int(maintenance_charges_inr)
                if maintenance_charges_inr > 0
                else None
            ),
            "negotiability": (
                None if negotiability == "Not provided" else negotiability
            ),
            "amenities": amenities,
            "latitude": float(prop_lat),
            "longitude": float(prop_lon),
            "address": address_text.strip(),
            "locality": locality_text.strip() or None,
            "area_name": area_name_text.strip() or None,
            "city": city_text.strip(),
            "state": state_text.strip() or None,
            "pincode": pincode_text.strip(),
            "nearby_landmarks": nearby_landmarks.strip() or None,
            "approval_details": approval_details.strip() or None,
            "ownership_type": (
                None
                if ownership_type == "Not provided"
                else ownership_type
            ),
            "property_documents_status": (
                None
                if property_documents_status == "Not provided"
                else property_documents_status
            ),
            "additional_information": additional_information.strip() or None,
            "broker_name": broker_name.strip(),
            "broker_phone": broker_phone.strip(),
            "broker_email": (current_broker or {}).get("email") or "",
            "broker_agency": broker_agency.strip(),
            "broker_id": (current_broker or {}).get("broker_id") or "",
            "rera_id": rera_id.strip(),
            "headline": current_headline.strip(),
            "description": current_description.strip(),
        }

        with st.spinner("Submitting listing for admin review..."):
            saved = broker_manager.save_broker_listing(listing_record, st_photos)
            st.success(
                "Listing submitted for admin review. It will be published after approval. "
                f"Listing ID: **{saved['listing_id']}**"
            )
            st.balloons()


def _property_contact_links(
    listing: dict[str, Any],
) -> list[tuple[str, str]]:
    """Build only supported contact actions from explicitly stored contact fields."""
    links: list[tuple[str, str]] = []
    phone = str(listing.get("broker_phone") or "").strip()
    phone_digits = re.sub(r"\D", "", phone)
    if re.fullmatch(r"\+?[0-9\s().-]+", phone) and 7 <= len(phone_digits) <= 15:
        links.append(("Call Property Agent", f"tel:{phone_digits}"))
        whatsapp_digits = None
        if phone.startswith("+"):
            whatsapp_digits = phone_digits
        elif len(phone_digits) == 10:
            whatsapp_digits = f"91{phone_digits}"
        elif len(phone_digits) == 11 and phone_digits.startswith("0"):
            whatsapp_digits = f"91{phone_digits[1:]}"
        elif len(phone_digits) == 12 and phone_digits.startswith("91"):
            whatsapp_digits = phone_digits
        if whatsapp_digits:
            message = (
                f"Hello, I am enquiring about your listing "
                f"'{str(listing.get('title') or 'property')}'."
            )
            links.append(
                (
                    "WhatsApp Enquiry",
                    "https://wa.me/"
                    + whatsapp_digits
                    + "?"
                    + urlencode({"text": message}),
                )
            )
    email_address = str(listing.get("broker_email") or "").strip()
    if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email_address):
        links.append(("Send Email", f"mailto:{quote(email_address, safe='@.')}"))
    return links


def _render_broker_profile_card(broker: dict[str, Any]) -> None:
    with st.container(border=True):
        profile_column, contact_column = st.columns([1.5, 1], gap="medium")
        with profile_column:
            st.subheader(_display_value(broker.get("full_name") or "Broker account"))
            st.caption("Authenticated broker profile")
            st.markdown("**Brokerage**")
            st.text(_display_value(broker.get("agency_name")))
            details = st.columns(2)
            with details[0]:
                st.caption("RERA registration")
                st.text(_display_value(broker.get("rera_id")))
            with details[1]:
                st.caption("Broker ID")
                st.text(_display_value(broker.get("broker_id")))
            if broker.get("broker_verified") is True:
                st.success("Verified broker partner")

        with contact_column:
            st.markdown("**Broker contact**")
            phone = _display_value(broker.get("phone"))
            email = _display_value(broker.get("email"))
            if phone != "Not provided":
                st.text(f"Phone: {phone}")
            if email != "Not provided":
                st.text(f"Email: {email}")
            contact_links = _property_contact_links(
                {
                    "broker_phone": broker.get("phone"),
                    "broker_email": broker.get("email"),
                    "title": "broker profile",
                }
            )
            if contact_links:
                link_columns = st.columns(min(2, len(contact_links)), gap="small")
                for index, (label, href) in enumerate(contact_links):
                    with link_columns[index % len(link_columns)]:
                        st.link_button(label, href, width="stretch")
            if phone == "Not provided":
                st.caption("Phone number not provided.")
            if email == "Not provided":
                st.caption("Email not provided.")


def _render_portfolio_listing_summary(item: dict[str, Any]) -> None:
    price = _listing_number(item.get("price_inr"))
    area = _listing_number(item.get("area_sqft"))
    price_text = format_indian_rupees(price) if price is not None else "Price not provided"
    area_text = f"{area:,.0f} sq.ft" if area is not None else "Area not provided"
    rate_text = (
        f"{format_indian_rupees(price / area)}/sq.ft"
        if price is not None and area is not None and area > 0
        else "Rate not provided"
    )
    summary, price_column = st.columns([1.5, 1], gap="medium")
    with summary:
        st.caption(
            f"{_display_value(item.get('listing_id'))} · "
            f"{_display_value(item.get('status') or 'Active')}"
        )
        st.subheader(_display_value(item.get("title") or "Property"))
        location = ", ".join(
            value
            for value in (
                _display_value(item.get("address")),
                _display_value(item.get("city")),
            )
            if value != "Not provided"
        )
        st.caption(f"Location: {location or 'Location not provided'}")
    with price_column:
        st.metric("Asking price", price_text)
        st.caption(f"{area_text} · {rate_text}")


def _render_listings_management(usd_inr_rate: float | None, current_broker: dict | None = None):
    """Render list of broker listings with status update, scope filtering, and delete capabilities."""
    st.subheader("Broker Property Portfolio & Leads")
    all_listings = broker_manager.get_all_broker_listings()

    if not all_listings:
        st.info("No broker listings found. Use the 'Publish New Property' tab to add your first property.")
        return

    agency_name = (current_broker or {}).get("agency_name") or "My Agency"
    agency_label = _display_value(agency_name)
    broker_uname = (current_broker or {}).get("username") or ""
    broker_id = (current_broker or {}).get("broker_id") or ""

    col_scope, col_st = st.columns([1, 1])
    with col_scope:
        scope = st.radio(
            "Listings Scope",
            [f"My Agency Listings ({agency_label})", "All Broker Network Listings"],
            horizontal=True,
            key="broker_manage_scope",
        )
    with col_st:
        filter_status = st.selectbox(
            "Filter Listings by Status",
            ["All", *broker_manager.LISTING_STATUSES],
            index=0,
            key="broker_manage_filter",
        )

    if scope.startswith("My Agency"):
        filtered = [
            item for item in all_listings
            if (broker_id and item.get("broker_id") == broker_id)
            or (agency_name and agency_name.lower() in str(item.get("broker_agency", "")).lower())
            or (broker_uname and broker_uname.lower() in str(item.get("broker_name", "")).lower())
        ]
        if filtered:
            listings = filtered
        else:
            st.info(
                "Showing all network listings (no listings matched "
                f"'{agency_label}' exclusively yet)."
            )
            listings = all_listings
    else:
        listings = all_listings
    if filter_status != "All":
        display_listings = [item for item in listings if item.get("status") == filter_status]
    else:
        display_listings = listings

    st.caption(f"Showing {len(display_listings)} property listings.")

    for item in display_listings:
        listing_id = item["listing_id"]
        with st.container(border=True):
            _render_portfolio_listing_summary(item)

            # Details & Actions row
            c_photo, c_specs, c_actions = st.columns([1, 2, 1])
            with c_photo:
                _render_listing_gallery(item)
                stars = _listing_number(item.get("photo_stars"))
                if stars is not None:
                    safe_stars = max(0, min(5, int(stars)))
                    st.caption(
                        f"Photo quality: {'★' * safe_stars}"
                        f"{'☆' * (5 - safe_stars)}"
                    )
                else:
                    st.caption("Photo quality analysis unavailable.")

            with c_specs:
                st.text(
                    f"Specs: {_display_value(item.get('bedrooms'))} BHK · "
                    f"{_display_value(item.get('bathrooms'))} Bath · "
                    f"{_display_value(item.get('furnishing'))} · "
                    f"Floor {_display_value(item.get('floor'))}/"
                    f"{_display_value(item.get('total_floors'))}"
                )
                st.text(
                    f"Broker: {_display_value(item.get('broker_name'))} "
                    f"({_display_value(item.get('broker_agency'))}) · "
                    f"Phone: {_display_value(item.get('broker_phone'))}"
                )
                latitude = _listing_number(item.get("latitude"))
                longitude = _listing_number(item.get("longitude"))
                gps_text = (
                    f"{latitude:.5f}, {longitude:.5f}"
                    if latitude is not None and longitude is not None
                    else "Location not provided"
                )
                st.text(f"GPS Coordinates: {gps_text}")
                st.caption(f"Headline: {_display_value(item.get('headline'))}")

            with c_actions:
                current_st = item.get("status", "Active")
                if current_st == broker_manager.PENDING_REVIEW_STATUS:
                    st.info("Awaiting admin review. Buyers can see it after approval.")
                elif current_st == "Rejected":
                    st.warning("This submission was rejected and is not visible to buyers.")
                else:
                    status_options = ["Active", "Under Offer", "Sold", "Rented"]
                    if current_st not in status_options:
                        status_options.append(current_st)
                    new_st = st.selectbox(
                        "Status",
                        status_options,
                        index=status_options.index(current_st),
                        key=f"status_sel_{listing_id}",
                    )
                    if new_st != current_st:
                        if st.button("Update Status", key=f"up_st_btn_{listing_id}"):
                            if broker_manager.update_broker_listing_status(listing_id, new_st):
                                st.success("Status updated!")
                                st.rerun()
                            else:
                                st.error("The listing status could not be updated.")

                with st.expander("Correct saved GPS location"):
                    st.caption(
                        "For an exact property pin, capture GPS while on-site or "
                        "click the property's position on the satellite map."
                    )
                    gps_data = broker_browser_geolocation(
                        key=f"broker_listing_geolocation_{listing_id}",
                        default={"status": "idle"},
                    )
                    request_key = f"_broker_listing_gps_request_{listing_id}"
                    if (
                        isinstance(gps_data, dict)
                        and gps_data.get("status") == "success"
                        and gps_data.get("request_id") != st.session_state.get(request_key)
                    ):
                        st.session_state[request_key] = gps_data.get("request_id")
                        try:
                            gps_lat = float(gps_data.get("latitude"))
                            gps_lon = float(gps_data.get("longitude"))
                        except (TypeError, ValueError, OverflowError):
                            st.error("The browser returned invalid GPS coordinates.")
                        else:
                            if (
                                not np.isfinite(gps_lat)
                                or not np.isfinite(gps_lon)
                                or not -90 <= gps_lat <= 90
                                or not -180 <= gps_lon <= 180
                            ):
                                st.error("The browser returned coordinates outside the valid range.")
                            else:
                                st.session_state[f"broker_edit_lat_{listing_id}"] = gps_lat
                                st.session_state[f"broker_edit_lon_{listing_id}"] = gps_lon
                    edit_lat_key = f"broker_edit_lat_{listing_id}"
                    edit_lon_key = f"broker_edit_lon_{listing_id}"
                    if edit_lat_key not in st.session_state:
                        st.session_state[edit_lat_key] = float(item.get("latitude", 0.0))
                    if edit_lon_key not in st.session_state:
                        st.session_state[edit_lon_key] = float(item.get("longitude", 0.0))

                    edit_latitude = float(st.session_state[edit_lat_key])
                    edit_longitude = float(st.session_state[edit_lon_key])
                    edit_map = folium.Map(
                        location=[edit_latitude, edit_longitude],
                        zoom_start=17,
                        tiles=None,
                        control_scale=True,
                    )
                    folium.TileLayer(
                        tiles=(
                            "https://server.arcgisonline.com/ArcGIS/rest/"
                            "services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                        ),
                        attr="Tiles © Esri",
                        name="Satellite imagery",
                        show=False,
                    ).add_to(edit_map)
                    folium.TileLayer(
                        "OpenStreetMap",
                        name="Street map",
                        show=True,
                    ).add_to(edit_map)
                    folium.Marker(
                        [edit_latitude, edit_longitude],
                        tooltip="Saved property pin",
                        icon=folium.Icon(color="red", icon="home", prefix="fa"),
                    ).add_to(edit_map)
                    edit_map_click = st_folium(
                        edit_map,
                        height=320,
                        width="stretch",
                        returned_objects=["last_clicked"],
                        key=f"broker_listing_edit_map_{listing_id}",
                    )
                    if (
                        isinstance(edit_map_click, dict)
                        and edit_map_click.get("last_clicked")
                    ):
                        clicked = edit_map_click["last_clicked"]
                        clicked_latitude = clicked.get("lat")
                        clicked_longitude = clicked.get("lng")
                        if (
                            clicked_latitude is not None
                            and clicked_longitude is not None
                            and _is_new_broker_map_click(
                                st.session_state,
                                clicked_latitude,
                                clicked_longitude,
                                state_key=f"_broker_edit_map_click_{listing_id}",
                            )
                            and (
                                abs(float(clicked_latitude) - edit_latitude) > 0.00001
                                or abs(float(clicked_longitude) - edit_longitude) > 0.00001
                            )
                        ):
                            st.session_state[edit_lat_key] = float(clicked_latitude)
                            st.session_state[edit_lon_key] = float(clicked_longitude)
                            st.rerun()

                    edit_lat_col, edit_lon_col = st.columns(2)
                    with edit_lat_col:
                        edited_lat = st.number_input(
                            "Latitude",
                            min_value=-90.0,
                            max_value=90.0,
                            format="%.6f",
                            key=edit_lat_key,
                        )
                    with edit_lon_col:
                        edited_lon = st.number_input(
                            "Longitude",
                            min_value=-180.0,
                            max_value=180.0,
                            format="%.6f",
                            key=edit_lon_key,
                        )
                    if st.button("Save corrected location", key=f"save_location_{listing_id}"):
                        if broker_manager.update_broker_listing_location(
                            listing_id,
                            edited_lat,
                            edited_lon,
                        ):
                            st.success("Listing GPS location updated.")
                            st.rerun()
                        else:
                            st.error("This listing could not be found; its location was not changed.")

                if st.button("Delete Listing", key=f"del_btn_{listing_id}", type="secondary"):
                    broker_manager.delete_broker_listing(listing_id)
                    st.warning(f"Listing {listing_id} deleted.")
                    st.rerun()

            st.markdown("---")


def _render_broker_analytics(usd_inr_rate: float | None):
    """Render broker portfolio analytics, price distributions, and inventory summary."""
    st.subheader("Broker Portfolio & Performance Analytics")
    listings = broker_manager.get_all_broker_listings()

    if not listings:
        st.info("No listings currently available for analytics.")
        return

    df = pd.DataFrame(listings)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Published Listings", len(df))
    with m2:
        total_val = float(df["price_inr"].sum())
        st.metric("Total Portfolio Value", format_indian_rupees(total_val))
    with m3:
        avg_ppsf = (df["price_inr"] / df["area_sqft"].replace(0, 1)).mean()
        st.metric("Avg Rate / sq.ft", format_indian_rupees(avg_ppsf))
    with m4:
        active_count = len(df[df["status"] == "Active"])
        st.metric("Active Live Listings", f"{active_count} / {len(df)}")

    ch_col1, ch_col2 = st.columns(2)
    with ch_col1:
        if "property_type" in df:
            fig_types = px.pie(
                df,
                names="property_type",
                title="Listings by Property Category",
                hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Prism,
            )
            fig_types.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#f8fafc"))
            st.plotly_chart(fig_types, use_container_width=True)

    with ch_col2:
        if "furnishing" in df:
            fig_furn = px.bar(
                df.groupby("furnishing")["price_inr"].mean().reset_index(),
                x="furnishing",
                y="price_inr",
                title="Average Asking Price by Furnishing Status (INR)",
                color="furnishing",
            )
            fig_furn.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#f8fafc"))
            st.plotly_chart(fig_furn, use_container_width=True)


def _display_value(value: Any) -> str:
    if value is None:
        return "Not provided"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (list, tuple, set)):
        values = [
            text
            for item in value
            if (text := _display_value(item)) != "Not provided"
        ]
        return ", ".join(values) if values else "Not provided"
    if pd.isna(value):
        return "Not provided"
    text = html.unescape(str(value))
    text = re.sub(r"</?[A-Za-z][^>]*>", " ", text)
    text = " ".join(text.split())
    return text if text else "Not provided"


def _listing_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) else None


def _optional_form_number(value: Any) -> int | None:
    if value is None or str(value).strip().casefold() in {"", "not provided"}:
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _render_listing_detail_grid(fields: list[tuple[str, Any]]) -> None:
    columns = st.columns(2)
    for index, (label, value) in enumerate(fields):
        with columns[index % 2]:
            st.markdown(f"**{label}**")
            st.text(_display_value(value))


def _toggle_listing_description(listing_id: str) -> None:
    key = f"_broker_description_expanded_{listing_id}"
    st.session_state[key] = not st.session_state.get(key, False)


def _render_complete_listing_details(listing: dict[str, Any]) -> None:
    listing_type = str(listing.get("listing_type") or "").casefold()
    is_rental = "rent" in listing_type or "lease" in listing_type
    price = _listing_number(listing.get("price_inr"))
    area = (
        _listing_number(listing.get("area_sqft"))
        or _listing_number(listing.get("super_built_up_area_sqft"))
        or _listing_number(listing.get("built_up_area_sqft"))
    )
    monthly_rent = (
        _listing_number(listing.get("monthly_rent_inr"))
        or (price if is_rental else None)
    )
    price_for_area = monthly_rent if is_rental else price
    price_per_sqft = (
        price_for_area / area
        if price_for_area is not None and area is not None and area > 0
        else None
    )
    super_built_up_area = listing.get("super_built_up_area_sqft")
    if (
        super_built_up_area is None
        and "plot" not in str(listing.get("property_type") or "").casefold()
        and "land" not in str(listing.get("property_type") or "").casefold()
    ):
        super_built_up_area = listing.get("area_sqft")
    amenities = listing.get("amenities", [])
    if not isinstance(amenities, (list, tuple, set)):
        amenities = []
    amenities = [str(item).strip() for item in amenities if str(item).strip()]

    with st.expander("View complete property information", expanded=False):
        st.markdown("#### Basic property information")
        _render_listing_detail_grid(
            [
                ("Property title", listing.get("title")),
                ("Broker headline", listing.get("headline")),
                ("Property type", listing.get("property_type")),
                ("Listing type", listing.get("listing_type")),
                ("BHK configuration", listing.get("bhk_configuration") or listing.get("bedrooms")),
                ("Bedrooms", listing.get("bedrooms")),
                ("Bathrooms", listing.get("bathrooms")),
                ("Balconies", listing.get("balconies")),
                ("Furnishing", listing.get("furnishing")),
                ("Availability / listing status", listing.get("status")),
            ]
        )

        st.markdown("#### Pricing")
        _render_listing_detail_grid(
            [
                (
                    "Monthly rent (INR)"
                    if is_rental
                    else "Total asking price (INR)",
                    format_indian_rupees(price_for_area)
                    if price_for_area is not None
                    else None,
                ),
                (
                    "Price per square foot"
                    if not is_rental
                    else "Monthly rent per square foot",
                    format_indian_rupees(price_per_sqft)
                    if price_per_sqft is not None
                    else None,
                ),
                ("Security deposit (INR)", listing.get("security_deposit_inr")),
                ("Maintenance charges (INR/month)", listing.get("maintenance_charges_inr")),
                ("Negotiability", listing.get("negotiability")),
            ]
        )

        st.markdown("#### Size and structure")
        _render_listing_detail_grid(
            [
                ("Carpet area (sq.ft)", listing.get("carpet_area_sqft")),
                ("Built-up area (sq.ft)", listing.get("built_up_area_sqft")),
                (
                    "Super built-up area (sq.ft)",
                    super_built_up_area,
                ),
                ("Plot area (sq.ft)", listing.get("plot_area_sqft")),
                ("Floor number", listing.get("floor")),
                ("Total floors", listing.get("total_floors")),
                ("Property age (years)", listing.get("property_age")),
                ("Facing direction", listing.get("facing")),
                ("Parking availability", listing.get("parking_availability")),
            ]
        )

        st.markdown("#### Location")
        _render_listing_detail_grid(
            [
                ("Full property address", listing.get("address")),
                ("Locality", listing.get("locality")),
                ("Area", listing.get("area_name") or listing.get("area")),
                ("City", listing.get("city")),
                ("State", listing.get("state")),
                ("PIN code", listing.get("pincode")),
                ("Nearby landmarks", listing.get("nearby_landmarks")),
            ]
        )
        latitude = _listing_number(listing.get("latitude"))
        longitude = _listing_number(listing.get("longitude"))
        if (
            latitude is not None
            and longitude is not None
            and -90 <= latitude <= 90
            and -180 <= longitude <= 180
        ):
            st.link_button(
                "Open property in Google Maps",
                f"https://www.google.com/maps/search/?api=1&query={latitude},{longitude}",
            )
        else:
            st.caption("Map coordinates not provided.")

        st.markdown("#### Amenities and facilities")
        if amenities:
            st.text(" · ".join(_display_value(item) for item in amenities))
        else:
            st.caption("No amenities were provided for this listing.")

        st.markdown("#### Legal and additional information")
        _render_listing_detail_grid(
            [
                ("RERA registration", listing.get("rera_id")),
                ("Approval details", listing.get("approval_details")),
                ("Ownership type", listing.get("ownership_type")),
                ("Property documents status", listing.get("property_documents_status")),
                ("Additional information", listing.get("additional_information")),
            ]
        )

        st.markdown("#### Broker information")
        broker_fields = [
            ("Broker name", listing.get("broker_name")),
            ("Agency", listing.get("broker_agency")),
            ("Broker ID", listing.get("broker_id")),
            ("Broker RERA registration", listing.get("rera_id")),
            ("Contact number", listing.get("broker_phone")),
            ("Email", listing.get("broker_email")),
        ]
        if isinstance(listing.get("broker_verified"), bool):
            broker_fields.append(
                (
                    "Broker verification",
                    "Verified" if listing["broker_verified"] else "Not verified",
                )
            )
        _render_listing_detail_grid(broker_fields)

        description = _display_value(listing.get("description"))
        st.markdown("#### Full property description")
        if description == "Not provided":
            st.caption("No description was provided.")
        else:
            st.text(description)


def render_broker_listings_in_dashboard(
    target_lat: float,
    target_lon: float,
    radius_km: float = 10.0,
    usd_inr_rate: float | None = None,
):
    """
    Renders broker listings inside the Main Dashboard under "Nearby Properties & Land for Sale".
    Includes direct contact buttons (Call, WhatsApp), submitted location pins, and photo-quality cues.
    """
    st.subheader("Broker Direct Listings (Location Tagged)")
    st.caption(
        "Properties uploaded by brokers with location pins, submitted photos, "
        "and direct contact details."
    )

    search_query = st.text_input(
        "Search broker properties by location or details",
        placeholder="Try a city, neighborhood, property type, or feature",
        key="broker_listing_location_search",
        on_change=_set_broker_listing_search_mode,
        args=("text",),
    ).strip()
    nearby_search_active = (
        st.session_state.get("_broker_listing_search_mode") == "nearby"
    )

    if nearby_search_active:
        nearby_brokers = broker_manager.get_nearby_broker_listings(
            target_lat,
            target_lon,
            radius_km=radius_km,
        )
        if not nearby_brokers:
            st.info(
                f"No active broker listings found within {radius_km:.1f} km "
                "of this property."
            )
    elif search_query:
        nearby_brokers = _filter_broker_listings_by_query(
            broker_manager.get_all_broker_listings(status="Active"),
            search_query,
        )
        if not nearby_brokers:
            st.info(
                "No active broker listings matched "
                f"“{_display_value(search_query)}”."
            )
    else:
        nearby_brokers = broker_manager.get_nearby_broker_listings(
            target_lat,
            target_lon,
            radius_km=radius_km,
        )

    if not nearby_brokers and not search_query and not nearby_search_active:
        st.info(
            f"No available properties found within the selected radius "
            f"({radius_km:.1f} km)."
        )

    result_description = (
        f"within {radius_km:.1f} km"
        if nearby_search_active or not search_query
        else f'matching “{_display_value(search_query)}”'
    )
    st.caption(
        f"Found {len(nearby_brokers)} broker direct property offer(s) "
        f"{result_description}."
    )

    for listing_index, listing in enumerate(nearby_brokers):
        listing_id = listing.get("listing_id")
        card_key = str(listing_id or listing_index)
        price_val = _listing_number(listing.get("price_inr"))
        area_val = (
            _listing_number(listing.get("area_sqft"))
            or _listing_number(listing.get("super_built_up_area_sqft"))
            or _listing_number(listing.get("built_up_area_sqft"))
        )
        is_rental = "rent" in str(listing.get("listing_type") or "").casefold()
        monthly_rent = _listing_number(listing.get("monthly_rent_inr"))
        display_price = (
            (monthly_rent if monthly_rent is not None else price_val)
            if is_rental
            else price_val
        )
        ppsf_val = (
            display_price / area_val
            if display_price is not None and area_val is not None and area_val > 0
            else None
        )
        distance_val = _listing_number(listing.get("distance_km"))
        distance_badge = (
            f"{distance_val:.2f} km away"
            if distance_val is not None
            else "Search match"
        )
        location_text = ", ".join(
            display
            for value in (
                listing.get("address"),
                listing.get("locality"),
                listing.get("area_name") or listing.get("area"),
                listing.get("city"),
                listing.get("state"),
                listing.get("pincode"),
            )
            if (display := _display_value(value)) != "Not provided"
        )
        title = _display_value(listing.get("title"))
        listing_status = _display_value(listing.get("status"))
        broker_verified = listing.get("broker_verified") is True
        price_label = "Monthly rent" if is_rental else "Asking price"
        price_text = (
            format_indian_rupees(display_price)
            if display_price is not None
            else "Price not provided"
        )
        area_text = (
            f"{area_val:,.0f} sq.ft"
            if area_val is not None
            else "Area not provided"
        )
        rate_text = (
            (
                f"{format_indian_rupees(ppsf_val)} / sq.ft/month"
                if is_rental
                else f"{format_indian_rupees(ppsf_val)} / sq.ft"
            )
            if ppsf_val is not None
            else "Rate not provided"
        )

        with st.container(border=True):
            header_col, price_col = st.columns([1.5, 1])
            with header_col:
                listing_badges = ["Broker direct listing", distance_badge]
                if broker_verified:
                    listing_badges.insert(1, "Verified broker")
                st.caption(" · ".join(listing_badges))
                st.markdown(
                    f"<div class='ae-property-title'>{html.escape(title)}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='ae-property-meta'><strong>Location:</strong> "
                    f"{html.escape(location_text or 'Location not provided')}</div>",
                    unsafe_allow_html=True,
                )
            with price_col:
                st.metric(price_label, price_text)
                st.caption(f"{rate_text} · {area_text}")
                st.markdown(
                    f"<div class='ae-property-meta'><strong>Status:</strong> "
                    f"{html.escape(listing_status)}</div>",
                    unsafe_allow_html=True,
                )

            p_col, info_col, contact_col = st.columns([1.15, 1.8, 1.05])
            with p_col:
                _render_listing_gallery(listing)
                stars = _listing_number(listing.get("photo_stars"))
                quality = _listing_number(listing.get("photo_quality_score"))
                if stars is not None and quality is not None:
                    safe_stars = max(0, min(5, int(stars)))
                    st.caption(
                        f"Photo clarity heuristic: {'★' * safe_stars}"
                        f"{'☆' * (5 - safe_stars)} ({quality:.0f}/100)"
                    )
                elif listing.get("photo_quality_status") == "partial":
                    st.caption("Photo quality analysis is only partially available.")
                else:
                    st.caption("Photo quality analysis unavailable.")

            with info_col:
                property_type = _display_value(listing.get("property_type"))
                listing_type = _display_value(listing.get("listing_type"))
                bedrooms = _display_value(listing.get("bedrooms"))
                bathrooms = _display_value(listing.get("bathrooms"))
                furnishing = _display_value(listing.get("furnishing"))
                floor = _display_value(listing.get("floor"))
                total_floors = _display_value(listing.get("total_floors"))
                st.markdown(
                    f"<div class='ae-property-meta'>{html.escape(property_type)} · "
                    f"{html.escape(listing_type)}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='ae-property-meta'><strong>Specs:</strong> "
                    f"{html.escape(bedrooms)} bedrooms · {html.escape(bathrooms)} "
                    f"bathrooms · {html.escape(furnishing)}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='ae-property-meta'><strong>Floor:</strong> "
                    f"{html.escape(floor)} / {html.escape(total_floors)}</div>",
                    unsafe_allow_html=True,
                )
                description = _display_value(listing.get("description"))
                st.caption("Description")
                if description != "Not provided":
                    description_key = f"_broker_description_expanded_{card_key}"
                    expanded = st.session_state.get(description_key, False)
                    shown_description = (
                        description
                        if expanded or len(description) <= 320
                        else f"{description[:320].rstrip()}…"
                    )
                    st.markdown(
                        f"<div class='ae-property-meta'>{html.escape(shown_description)}</div>",
                        unsafe_allow_html=True,
                    )
                    if len(description) > 320:
                        st.button(
                            "Read Less" if expanded else "Read More",
                            key=f"broker_description_toggle_{card_key}",
                            on_click=_toggle_listing_description,
                            args=(card_key,),
                        )
                else:
                    st.caption("Description not provided.")

                amenities = listing.get("amenities", [])
                if not isinstance(amenities, (list, tuple, set)):
                    amenities = []
                if amenities:
                    amenity_text = ", ".join(
                        _display_value(amenity)
                        for amenity in amenities
                        if _display_value(amenity) != "Not provided"
                    )
                    if amenity_text:
                        st.markdown(
                            f"<div class='ae-property-meta'><strong>Amenities:</strong> "
                            f"{html.escape(amenity_text)}</div>",
                            unsafe_allow_html=True,
                        )
                _render_complete_listing_details(listing)

            with contact_col:
                broker_name = _display_value(listing.get("broker_name"))
                broker_phone = _display_value(listing.get("broker_phone"))
                broker_agency = _display_value(listing.get("broker_agency"))
                st.markdown(
                    f"<div class='ae-property-meta'><strong>Broker:</strong> "
                    f"{html.escape(broker_name)}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='ae-property-meta'><strong>Agency:</strong> "
                    f"{html.escape(broker_agency)}</div>",
                    unsafe_allow_html=True,
                )
                if broker_phone != "Not provided":
                    st.markdown(
                        f"<div class='ae-property-meta'><strong>Phone:</strong> "
                        f"{html.escape(broker_phone)}</div>",
                        unsafe_allow_html=True,
                    )
                if broker_verified:
                    st.success("Broker verification recorded")
                contact_links = _property_contact_links(listing)
                if contact_links:
                    for label, href in contact_links:
                        st.link_button(
                            label,
                            href,
                            width="stretch",
                        )
                if not any(label == "Call Property Agent" for label, _ in contact_links):
                    st.caption("Agent phone number not provided.")
                if not any(label == "Send Email" for label, _ in contact_links):
                    st.caption("Agent email not provided.")

            if st.button(
                "Search nearby properties",
                key=f"broker_search_near_listing_{listing_id or listing_index}",
                help=(
                    "Find active broker listings within the selected search "
                    "radius and show them on the map."
                ),
            ):
                try:
                    listing_latitude = float(listing["latitude"])
                    listing_longitude = float(listing["longitude"])
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    st.error(f"Cannot search near this listing: invalid coordinates ({error}).")
                else:
                    if (
                        np.isfinite(listing_latitude)
                        and np.isfinite(listing_longitude)
                        and -90 <= listing_latitude <= 90
                        and -180 <= listing_longitude <= 180
                    ):
                        st.session_state["_broker_listings_search_coordinates"] = (
                            listing_latitude,
                            listing_longitude,
                        )
                        st.session_state["_broker_listings_search_label"] = (
                            location_text or "selected broker property"
                        )
                        st.session_state["_broker_location_map_listing_key"] = (
                            listing_id or listing_index
                        )
                        st.session_state["_broker_listing_search_mode"] = "nearby"
                        st.rerun()
                    else:
                        st.error(
                            "Cannot search near this listing: coordinates are outside "
                            "the valid range."
                        )

            map_listing_key = listing_id or listing_index
            if (
                st.session_state.get("_broker_location_map_listing_key")
                == map_listing_key
            ):
                try:
                    map_latitude = float(listing["latitude"])
                    map_longitude = float(listing["longitude"])
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    st.error(f"Cannot show this property's map: invalid coordinates ({error}).")
                else:
                    if (
                        np.isfinite(map_latitude)
                        and np.isfinite(map_longitude)
                        and -90 <= map_latitude <= 90
                        and -180 <= map_longitude <= 180
                    ):
                        nearby_brokers = broker_manager.get_nearby_broker_listings(
                            map_latitude,
                            map_longitude,
                            radius_km=radius_km,
                        )
                        property_map = folium.Map(
                            location=[map_latitude, map_longitude],
                            zoom_start=15,
                            tiles=None,
                            control_scale=True,
                        )
                        folium.TileLayer(
                            tiles=(
                                "https://server.arcgisonline.com/ArcGIS/rest/"
                                "services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                            ),
                            attr="Tiles © Esri",
                            name="Satellite imagery",
                            show=False,
                        ).add_to(property_map)
                        folium.TileLayer(
                            "OpenStreetMap",
                            name="Street map",
                            show=True,
                        ).add_to(property_map)
                        folium.LayerControl(collapsed=True).add_to(property_map)
                        folium.Circle(
                            [map_latitude, map_longitude],
                            radius=radius_km * 1000,
                            color="#795548",
                            weight=2,
                            fill=True,
                            fill_opacity=0.08,
                            tooltip=f"Nearby search radius: {radius_km:.1f} km",
                        ).add_to(property_map)
                        selected_title = html.escape(
                            str(listing.get("title") or "Selected property")
                        )
                        selected_area = html.escape(
                            ", ".join(
                                str(value).strip()
                                for value in (
                                    listing.get("address"),
                                    listing.get("locality"),
                                    listing.get("area_name") or listing.get("area"),
                                    listing.get("city"),
                                    listing.get("state"),
                                    listing.get("pincode"),
                                )
                                if value and str(value).strip()
                            )
                        )
                        folium.Marker(
                            [map_latitude, map_longitude],
                            tooltip=f"{selected_title} · {selected_area}",
                            popup=folium.Popup(
                                f"<b>{selected_title}</b><br>"
                                f"Area / layout / city: {selected_area or 'Not provided'}<br>"
                                f"{map_latitude:.6f}, {map_longitude:.6f}",
                                max_width=320,
                            ),
                            icon=folium.Icon(color="darkred", icon="home", prefix="fa"),
                        ).add_to(property_map)
                        map_bounds = [[map_latitude, map_longitude]]
                        skipped_listing_markers = 0
                        marker_error = None
                        for nearby_listing in nearby_brokers:
                            try:
                                nearby_latitude = float(nearby_listing["latitude"])
                                nearby_longitude = float(nearby_listing["longitude"])
                            except (KeyError, TypeError, ValueError, OverflowError) as error:
                                skipped_listing_markers += 1
                                marker_error = error
                                continue
                            if (
                                not np.isfinite(nearby_latitude)
                                or not np.isfinite(nearby_longitude)
                                or not -90 <= nearby_latitude <= 90
                                or not -180 <= nearby_longitude <= 180
                            ):
                                skipped_listing_markers += 1
                                marker_error = ValueError(
                                    "coordinates are outside valid ranges"
                                )
                                continue
                            if nearby_listing.get("listing_id") == listing_id:
                                continue
                            nearby_type_value = str(
                                nearby_listing.get("listing_type", "Property")
                            )
                            marker_color = (
                                "green"
                                if "sale" in nearby_type_value.casefold()
                                else "purple"
                                if "rent" in nearby_type_value.casefold()
                                else "blue"
                            )
                            nearby_type = html.escape(nearby_type_value)
                            nearby_title = html.escape(
                                str(nearby_listing.get("title") or "Broker property")
                            )
                            nearby_address = html.escape(
                                ", ".join(
                                    str(value).strip()
                                    for value in (
                                        nearby_listing.get("address"),
                                        nearby_listing.get("locality"),
                                        nearby_listing.get("area_name")
                                        or nearby_listing.get("area"),
                                        nearby_listing.get("city"),
                                        nearby_listing.get("state"),
                                    )
                                    if value
                                )
                            )
                            nearby_price = _listing_number(
                                nearby_listing.get("price_inr")
                            )
                            nearby_price_text = (
                                format_indian_rupees(nearby_price)
                                if nearby_price is not None
                                else "Price not provided"
                            )
                            nearby_distance = _listing_number(
                                nearby_listing.get("distance_km")
                            )
                            nearby_distance_text = (
                                f"{nearby_distance:.2f} km away"
                                if nearby_distance is not None
                                else "Distance unavailable"
                            )
                            nearby_popup = (
                                f"<b>{nearby_title}</b><br>"
                                f"{nearby_type} · "
                                f"{html.escape(nearby_price_text)}"
                                f"<br>Area / layout / city: {nearby_address}"
                                f"<br>{nearby_distance_text}"
                            )
                            folium.Marker(
                                [nearby_latitude, nearby_longitude],
                                tooltip=(
                                    f"{nearby_type}: {nearby_title} · "
                                    f"{nearby_address}"
                                ),
                                popup=folium.Popup(nearby_popup, max_width=320),
                                icon=folium.Icon(
                                    color=marker_color,
                                    icon="home",
                                    prefix="fa",
                                ),
                            ).add_to(property_map)
                            map_bounds.append([nearby_latitude, nearby_longitude])
                        if skipped_listing_markers:
                            st.warning(
                                f"Skipped {skipped_listing_markers} nearby broker "
                                f"listing marker(s) with invalid coordinates. "
                                f"Last error: {marker_error}"
                            )
                        st.caption(
                            f"Showing {len(nearby_brokers)} active broker "
                            f"listing(s) within {radius_km:.1f} km."
                        )
                        st.markdown("**Property location and surrounding area**")
                        st.caption(
                            f"Broker-uploaded location: "
                            f"{listing.get('address', '')}, {listing.get('city', '')} "
                            f"· {radius_km:.1f} km search radius. The pin reflects the "
                            "broker's saved coordinates; ask the broker to update "
                            "it if it does not mark the exact property."
                        )
                        st_folium(
                            property_map,
                            height=380,
                            width="stretch",
                            returned_objects=[],
                            key=f"broker_listing_location_map_{map_listing_key}",
                        )
                    else:
                        st.error(
                            "Cannot show this property's map: coordinates are "
                            "outside the valid range."
                        )

            st.markdown("---")
