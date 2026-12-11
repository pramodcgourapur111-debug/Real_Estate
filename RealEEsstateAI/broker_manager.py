"""
Broker Portal and Real-Time Property Listing Management Module.
Provides persistent storage, live Leaflet location tagging, camera/photo capture,
AI-powered photo quality inspection, listing copy generation, and main dashboard integration.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4
import numpy as np
import pandas as pd
from geopy.distance import geodesic
from geopy.exc import GeocoderServiceError
from geopy.geocoders import Nominatim

from vision_module import assess_photo_quality

BROKER_DATA_DIR = Path(__file__).resolve().parent / "broker_data"
LISTINGS_FILE = BROKER_DATA_DIR / "listings.json"
PHOTOS_DIR = BROKER_DATA_DIR / "photos"
PENDING_REVIEW_STATUS = "Pending Review"
LISTING_STATUSES = (
    PENDING_REVIEW_STATUS,
    "Active",
    "Under Offer",
    "Sold",
    "Rented",
    "Rejected",
)


def init_broker_storage():
    """Ensure broker data directories and the listings index exist."""
    BROKER_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    if not LISTINGS_FILE.exists():
        LISTINGS_FILE.write_text("[]", encoding="utf-8")


# Initialize upon module import
init_broker_storage()


def get_all_broker_listings(status: str | None = None) -> list[dict]:
    """Return all broker listings, optionally filtered by status, sorted newest first."""
    init_broker_storage()
    try:
        data = json.loads(LISTINGS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        deduplicated = []
        seen_listing_ids = set()
        seen_record_keys = set()
        for item in data:
            if not isinstance(item, dict):
                continue
            listing_id = str(item.get("listing_id", "")).strip()
            if listing_id and listing_id in seen_listing_ids:
                continue
            record_key = (
                str(item.get("title", "")).strip().lower(),
                str(item.get("address", "")).strip().lower(),
                str(item.get("price_inr", "")).strip(),
            )
            if not listing_id:
                if record_key in seen_record_keys:
                    continue
            else:
                seen_listing_ids.add(listing_id)
            seen_record_keys.add(record_key)
            raw_photo_files = item.get("photo_files", [])
            if not isinstance(raw_photo_files, (list, tuple)):
                raw_photo_files = []
            photo_files = list(
                dict.fromkeys(
                    str(path).strip()
                    for path in raw_photo_files
                    if str(path).strip()
                )
            )
            primary_photo = str(item.get("primary_photo") or "").strip()
            if primary_photo and primary_photo not in photo_files:
                photo_files.insert(0, primary_photo)
            elif primary_photo:
                photo_files.remove(primary_photo)
                photo_files.insert(0, primary_photo)
            item["photo_files"] = photo_files
            deduplicated.append(item)
        if deduplicated != data:
            LISTINGS_FILE.write_text(
                json.dumps(deduplicated, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        data = deduplicated
        if status:
            data = [item for item in data if item.get("status") == status]
        return sorted(data, key=lambda x: x.get("created_at", ""), reverse=True)
    except (OSError, json.JSONDecodeError):
        return []


def get_broker_listing(listing_id: str) -> dict | None:
    """Retrieve a single broker listing by its ID."""
    listings = get_all_broker_listings()
    for item in listings:
        if item.get("listing_id") == listing_id:
            return item
    return None


def get_broker_listing_photo_bytes(
    photo_rel_path: str,
    listing_id: str,
) -> bytes | None:
    """Read a photo only from the owning listing's directory."""
    relative_parts = str(photo_rel_path).replace("\\", "/").split("/")
    if (
        len(relative_parts) < 2
        or relative_parts[0] != str(listing_id)
        or any(part in {"", ".", ".."} for part in relative_parts)
    ):
        return None
    try:
        photos_root = PHOTOS_DIR.resolve()
        photo_path = (photos_root / Path(*relative_parts)).resolve()
        photo_path.relative_to(photos_root)
    except (OSError, ValueError):
        return None

    if not photo_path.is_file():
        return None
    try:
        return photo_path.read_bytes()
    except OSError:
        return None


def save_broker_listing(
    metadata: dict[str, Any],
    photos: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Persist a newly submitted broker property listing with photos and AI scores.
    Each photo entry in photos should be: {"filename": str, "bytes": bytes, "is_primary": bool}
    """
    init_broker_storage()
    now_utc = datetime.now(timezone.utc)
    listing_id = f"BRK-{now_utc.strftime('%Y%m%d')}-{uuid4().hex[:6].upper()}"

    listing_photos_dir = PHOTOS_DIR / listing_id
    listing_photos_dir.mkdir(parents=True, exist_ok=True)

    saved_photo_names = []
    saved_photo_details = []
    photo_quality_scores = []
    seen_photo_hashes = set()

    for idx, photo in enumerate(photos, start=1):
        content = photo.get("bytes")
        if not content:
            continue
        photo_hash = __import__("hashlib").sha256(content).hexdigest()
        if photo_hash in seen_photo_hashes:
            continue
        seen_photo_hashes.add(photo_hash)
        orig_name = photo.get("filename", f"photo_{idx}.jpg")
        ext = Path(orig_name).suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
            ext = ".jpg"
        save_name = f"property_photo_{idx:02d}{ext}"
        dest_path = listing_photos_dir / save_name
        dest_path.write_bytes(content)
        relative_photo_path = f"{listing_id}/{save_name}"
        saved_photo_names.append(relative_photo_path)
        saved_photo_details.append(
            {
                "path": relative_photo_path,
                "filename": str(orig_name),
                "tag": str(photo.get("tag") or ""),
                "is_primary": bool(photo.get("is_primary")),
            }
        )

        # Evaluate photo quality using vision module
        try:
            rating = assess_photo_quality(content)
            quality_score = float(rating["quality_score"])
            if np.isfinite(quality_score):
                photo_quality_scores.append(quality_score)
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            continue

    primary_photo_name = next(
        (
            photo["path"]
            for photo in saved_photo_details
            if photo["is_primary"]
        ),
        saved_photo_names[0] if saved_photo_names else None,
    )
    avg_quality = (
        float(np.mean(photo_quality_scores))
        if photo_quality_scores
        else None
    )
    stars = (
        max(1, min(5, int(round(avg_quality / 20.0))))
        if avg_quality is not None
        else None
    )

    record = {
        **metadata,
        "listing_id": listing_id,
        "photo_files": saved_photo_names,
        "photo_details": saved_photo_details,
        "primary_photo": primary_photo_name,
        "photo_quality_score": (
            round(avg_quality, 1) if avg_quality is not None else None
        ),
        "photo_stars": stars,
        "photo_quality_status": (
            "available"
            if len(photo_quality_scores) == len(saved_photo_names)
            else "partial"
            if photo_quality_scores
            else "unavailable"
        ),
        "status": PENDING_REVIEW_STATUS,
        "created_at": now_utc.isoformat(timespec="seconds"),
        "views_count": 0,
    }

    # Append to listings.json
    all_listings = get_all_broker_listings()
    all_listings.insert(0, record)
    LISTINGS_FILE.write_text(json.dumps(all_listings, indent=2, ensure_ascii=False), encoding="utf-8")
    return record


def delete_broker_listing(listing_id: str) -> bool:
    """Delete a broker listing and its uploaded photos from storage."""
    all_listings = get_all_broker_listings()
    filtered = [item for item in all_listings if item.get("listing_id") != listing_id]
    if len(filtered) == len(all_listings):
        return False

    LISTINGS_FILE.write_text(json.dumps(filtered, indent=2, ensure_ascii=False), encoding="utf-8")

    # Remove photos directory
    listing_photos_dir = PHOTOS_DIR / listing_id
    if listing_photos_dir.exists():
        shutil.rmtree(listing_photos_dir, ignore_errors=True)
    return True


def update_broker_listing_status(listing_id: str, new_status: str) -> bool:
    """Update a listing to one of the supported review or sales statuses."""
    if new_status not in LISTING_STATUSES:
        return False

    all_listings = get_all_broker_listings()
    updated = False
    for item in all_listings:
        if item.get("listing_id") == listing_id:
            item["status"] = new_status
            updated = True
            break
    if updated:
        LISTINGS_FILE.write_text(json.dumps(all_listings, indent=2, ensure_ascii=False), encoding="utf-8")
    return updated


def update_broker_listing_location(
    listing_id: str,
    latitude: float,
    longitude: float,
) -> bool:
    """Update a listing's GPS coordinates after validating their geographic range."""
    latitude = float(latitude)
    longitude = float(longitude)
    if (
        not np.isfinite(latitude)
        or not np.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        raise ValueError("Latitude or longitude is outside the valid geographic range.")

    all_listings = get_all_broker_listings()
    for item in all_listings:
        if item.get("listing_id") == listing_id:
            item["latitude"] = latitude
            item["longitude"] = longitude
            LISTINGS_FILE.write_text(
                json.dumps(all_listings, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            return True
    return False


def get_nearby_broker_listings(
    latitude: float,
    longitude: float,
    radius_km: float = 10.0,
    status: str = "Active",
) -> list[dict]:
    """Find active broker listings within a specified distance from target GPS coordinates."""
    listings = get_all_broker_listings(status=status)
    results = []
    target_point = (latitude, longitude)

    for item in listings:
        item_lat = item.get("latitude")
        item_lon = item.get("longitude")
        if item_lat is None or item_lon is None:
            continue
        try:
            dist = geodesic(target_point, (float(item_lat), float(item_lon))).kilometers
            if dist <= radius_km:
                item_copy = dict(item)
                item_copy["distance_km"] = round(dist, 2)
                results.append(item_copy)
        except (ValueError, TypeError):
            continue

    return sorted(results, key=lambda x: x["distance_km"])


def generate_smart_listing_copy(details: dict[str, Any]) -> dict[str, Any]:
    """
    Create listing text using only facts supplied in the listing details.
    """
    def present(label: str, value: Any) -> str | None:
        if value is None or str(value).strip().casefold() in {
            "",
            "not provided",
            "select property type",
            "select listing purpose",
        }:
            return None
        if label in {"Area (sq.ft)", "Asking price (INR)", "Monthly rent (INR)"}:
            try:
                if float(value) <= 0:
                    return None
            except (TypeError, ValueError, OverflowError):
                return None
        return f"{label}: {value}"

    listing_type = str(details.get("listing_type") or "").casefold()
    price_label = (
        "Monthly rent (INR)"
        if "rent" in listing_type or "lease" in listing_type
        else "Asking price (INR)"
    )
    facts = [
        present("Property type", details.get("property_type")),
        present(
            "Configuration",
            details.get("bhk_configuration") or details.get("bedrooms"),
        ),
        present("Bathrooms", details.get("bathrooms")),
        present("Area (sq.ft)", details.get("area_sqft")),
        present("Furnishing", details.get("furnishing")),
        present("Floor", details.get("floor")),
        present("Address", details.get("address")),
        present("City", details.get("city")),
        present(price_label, details.get("price_inr")),
    ]
    amenities = details.get("amenities", [])
    if isinstance(amenities, (list, tuple, set)) and amenities:
        facts.append(present("Amenities", ", ".join(map(str, amenities))))
    facts = [fact for fact in facts if fact]

    title = str(details.get("title") or "").strip()
    locality = str(details.get("address") or details.get("city") or "").strip()
    prop_type = str(details.get("property_type") or "").strip()
    headline = title or " - ".join(value for value in (prop_type, locality) if value)
    if not headline:
        headline = "Property listing"

    return {
        "headline": headline,
        "key_features": facts,
        "description": (
            "Broker-provided property details: " + "; ".join(facts)
            if facts
            else ""
        ),
    }


def reverse_geocode_coords(latitude: float, longitude: float) -> dict[str, str]:
    """Reverse geocode GPS coordinates to locality, city, state, and address string."""
    try:
        geolocator = Nominatim(user_agent="ai_estate_broker_portal", timeout=8)
        loc = geolocator.reverse((latitude, longitude), language="en")
        if not loc:
            return {"address": "", "city": "", "state": "", "pincode": ""}

        raw_addr = loc.raw.get("address", {})
        suburb = raw_addr.get("suburb") or raw_addr.get("neighbourhood") or raw_addr.get("residential") or ""
        city = raw_addr.get("city") or raw_addr.get("town") or raw_addr.get("county") or ""
        state = raw_addr.get("state") or ""
        pincode = raw_addr.get("postcode") or ""
        full_address = loc.address or ""

        return {
            "address": suburb or full_address.split(",")[0],
            "city": city,
            "state": state,
            "pincode": pincode,
            "full_address": full_address,
        }
    except (GeocoderServiceError, OSError, ValueError) as error:
        return {
            "address": "",
            "city": "",
            "state": "",
            "pincode": "",
            "full_address": "",
            "geocoding_error": str(error),
        }
