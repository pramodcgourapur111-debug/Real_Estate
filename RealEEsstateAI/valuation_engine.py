"""Indicative INR valuation engine for AI Estate (homes and land).

Method: locality price per sq.ft  x  property-fact adjustments  x  bounded
photo/condition adjustment.  When >=5 verified comparable sales exist for the
locality, their median rate is blended in and the range tightens.

IMPORTANT: the built-in rate tables are rough, rounded 2025-26 market
indications (INR per sq.ft of built-up area). They are NOT verified sales data.
Replace/extend them with real transaction data (see `comps` argument) before
relying on any figure.

Land rates are indicative only: the existing residential city/locality rate is
multiplied by a disclosed 0.70 land-rate factor. Cities absent from the table
are rejected rather than assigned a generic fabricated rate.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Iterable, Mapping

# ---------------------------------------------------------------- rate tables
# INR per sq.ft built-up, ready apartment, average condition.
LOCALITY_RATES = {
    "bengaluru": {
        "whitefield": 8500, "sarjapur road": 7500, "electronic city": 5500,
        "marathahalli": 8500, "hsr layout": 11500, "jp nagar": 9000,
        "banashankari": 8000, "yelahanka": 7000, "hebbal": 9500,
        "rajajinagar": 10000, "jayanagar": 12500, "koramangala": 14000,
        "indiranagar": 16000, "thanisandra": 6500, "bellandur": 9500,
        "kadubeesanahalli": 9000, "kengeri": 5000, "kr puram": 6500,
        "kanakapura road": 6000, "devanahalli": 5500,
    },
}
CITY_RATES = {
    "bengaluru": 8000, "mysuru": 5200, "mangaluru": 5500, "udupi": 5000,
    "hubballi": 4200, "dharwad": 4200, "belagavi": 4000, "davanagere": 3500,
    "shivamogga": 3600, "tumakuru": 3800, "kalaburagi": 3200, "ballari": 3000,
    "vijayapura": 3000, "hassan": 3500, "mandya": 3300,
    "mumbai": 25000, "delhi": 12000, "gurugram": 11000, "noida": 7000,
    "pune": 8000, "hyderabad": 8000, "chennai": 8500, "kolkata": 6500,
    "ahmedabad": 5500, "kochi": 6500, "coimbatore": 5500,
}
CITY_ALIASES = {
    "bangalore": "bengaluru", "davangere": "davanagere", "belgaum": "belagavi",
    "mysore": "mysuru", "mangalore": "mangaluru", "hubli": "hubballi",
    "shimoga": "shivamogga", "tumkur": "tumakuru", "gulbarga": "kalaburagi",
    "bellary": "ballari", "bijapur": "vijayapura", "new delhi": "delhi",
    "bombay": "mumbai", "madras": "chennai", "calcutta": "kolkata",
    "bengaluru urban": "bengaluru", "bangalore urban": "bengaluru",
}

TYPE_FACTOR = {  # applied to the apartment rate
    "apartment": 1.00, "independent house": 1.12, "villa": 1.35,
    "studio / single room": 0.95,
    "apartment / flat": 1.00,
    "builder floor": 1.00,
    "penthouse": 1.00,
    "commercial space": 1.00,
    "commercial building": 1.00,
    "shop / office": 1.00,
    "industrial property": 1.00,
}
CONDITION_FACTOR = {"poor": 0.88, "average": 1.00, "good": 1.06, "premium": 1.12}
FURNISHING_FACTOR = {"unfurnished": 1.0, "semi-furnished": 1.03, "furnished": 1.06}
ZONING_FACTOR = {
    "residential": 1.0, "commercial": 1.5, "mixed-use": 1.25,
    "industrial": 0.8, "agricultural": 0.3,
}


def _norm(text: Any) -> str:
    value = " ".join(str(text or "").split()).casefold()
    return CITY_ALIASES.get(value, value)


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _positive(name: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.") from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return number


def _validate_country(country: str | None) -> None:
    if country and _norm(country) not in {"india", "bharat", "republic of india"}:
        raise ValueError(
            "This valuation engine supports Indian property locations only."
        )


def base_rate(city: str, locality: str = "") -> tuple[float, str]:
    """Return (INR/sq.ft apartment rate, tier) for the most specific match."""
    city_key, loc_key = _norm(city), _norm(locality)
    local = LOCALITY_RATES.get(city_key, {}).get(loc_key)
    if local:
        return float(local), "locality"
    if city_key in CITY_RATES:
        return float(CITY_RATES[city_key]), "city"
    raise ValueError(
        f"No indicative land/property rate is available for {city or 'this city'}. "
        "Enter a supported Indian city or provide verified local comparable sales."
    )


def _comparable_rate(comps: Iterable[Mapping[str, Any]] | None) -> tuple[float | None, int]:
    rates = []
    for comp in comps or []:
        try:
            price, area = float(comp["price"]), float(comp["area_sqft"])
        except (KeyError, TypeError, ValueError):
            continue
        if price > 0 and area > 0 and math.isfinite(price / area):
            rates.append(price / area)
    return (statistics.median(rates), len(rates)) if len(rates) >= 5 else (None, len(rates))


def photo_adjustment(photo: Mapping[str, Any] | None) -> tuple[float, list[str]]:
    """Bounded +-4% nudge from vision_module output. Never exceeds the cap."""
    if not photo:
        return 1.0, []
    notes: list[str] = []
    quality = float(photo.get("quality_score") or 0) / 100.0
    finish = float((photo.get("features") or {}).get("image_finish_score", 3.0))
    if quality < 0.35:
        return 1.0, ["Photo is too dark/blurry to influence the estimate; ignored."]
    weight = 0.4 + 0.6 * quality
    adjustment = 1.0 + _clip(weight * 0.04 * (finish - 3.0) / 2.0, -0.04, 0.04)
    notes.append(
        "Photo applied as a small bounded adjustment (max +-4%); it measures "
        "lighting/sharpness and cannot verify real condition or size."
    )
    return adjustment, notes


def _interval_pct(tier: str, comp_count: int) -> float:
    if comp_count >= 5:
        return 0.12
    return {"locality": 0.18, "city": 0.28}[tier]


def estimate_home_value(
    *,
    city: str,
    country: str | None = None,
    locality: str = "",
    property_type: str = "Apartment",
    area_sqft: float,
    bedrooms: float = 0,
    bathrooms: float = 0,
    age_years: float = 0,
    floor_number: float | None = None,
    total_floors: float | None = None,
    furnishing: str = "Unfurnished",
    parking_spaces: float = 0,
    condition: str = "Average",
    location_score: float | None = None,
    photo: Mapping[str, Any] | None = None,
    comps: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    _validate_country(country)
    area = _positive("Built-up area", area_sqft)
    ptype = _norm(property_type)
    if area < 200 and ptype in {"apartment", "independent house", "villa"}:
        ptype = "studio / single room"
    if ptype not in TYPE_FACTOR:
        raise ValueError(f"Unsupported property type: {property_type!r}.")
    age = max(0.0, float(age_years or 0))
    warnings: list[str] = []

    rate, tier = base_rate(city, locality)
    comp_rate, comp_count = _comparable_rate(comps)
    if comp_rate is not None:
        rate = 0.7 * comp_rate + 0.3 * rate
        basis = f"{comp_count} verified comparable sales (70%) + rate table (30%)"
    else:
        basis = {
            "locality": "Indicative locality rate table",
            "city": "Indicative city-average rate (locality not in table)",
        }[tier]
        if tier != "locality":
            warnings.append(
                "Locality not found in the rate table; the city average is used. "
                "Add verified local sales for a tighter estimate."
            )

    factors: dict[str, float] = {}
    factors["Property type"] = TYPE_FACTOR[ptype]
    if ptype in {
        "builder floor",
        "penthouse",
        "commercial space",
        "commercial building",
        "shop / office",
        "industrial property",
    }:
        warnings.append(
            "No category-specific rate data is configured for this property type; "
            "the existing local apartment benchmark is used without an unverified "
            "category premium or discount."
        )
    # Smaller units sell at a higher rate per sq.ft, larger at a lower one.
    factors["Size effect"] = _clip((1000.0 / area) ** 0.08, 0.90, 1.15)
    depreciation_per_year = 0.010 if ptype in {"independent house", "villa"} else 0.012
    factors["Age"] = 1.0 - min(0.30, depreciation_per_year * age)
    if ptype == "apartment" and floor_number is not None and total_floors:
        floor = float(floor_number)
        factors["Floor"] = 0.97 if floor == 0 else 1.0 if floor <= 4 else 1.03 if floor <= 10 else 1.05
    factors["Furnishing"] = FURNISHING_FACTOR.get(_norm(furnishing), 1.0)
    factors["Parking"] = 1.0 + min(2.0, float(parking_spaces or 0)) * 0.015
    factors["Condition"] = CONDITION_FACTOR.get(_norm(condition), 1.0)
    if location_score is not None:
        factors["Micro-location"] = 1.0 + _clip((float(location_score) - 5.0) * 0.015, -0.06, 0.06)
    photo_factor, photo_notes = photo_adjustment(photo)
    if photo:
        factors["Photo"] = photo_factor
    warnings += photo_notes

    multiplier = _clip(math.prod(factors.values()), 0.55, 1.60)
    price_per_sqft = rate * multiplier
    value = price_per_sqft * area

    beds = float(bedrooms or 0)
    if beds > 0 and not 150 <= area / beds <= 1500:
        warnings.append(
            f"{area:,.0f} sq.ft for {beds:g} bedroom(s) looks unusual; "
            "please double-check area and bedroom count."
        )
    if photo and photo.get("room_type") == "Open land / landscape":
        warnings.append("The photo looks like open land; use the Land valuation instead.")

    pct = _interval_pct(tier, comp_count)
    return {
        "predicted_value": value,
        "lower_bound": value * (1 - pct),
        "upper_bound": value * (1 + pct),
        "price_per_sqft": price_per_sqft,
        "base_rate_per_sqft": rate,
        "basis": basis,
        "tier": tier,
        "uncertainty_pct": pct * 100,
        "factors": factors,
        "warnings": warnings,
        "currency": "INR",
    }


def estimate_land_value(
    *,
    city: str,
    country: str | None = None,
    locality: str = "",
    plot_area_sqft: float,
    zoning: str = "Residential",
    corner_plot: bool = False,
    road_width_ft: float = 20,
    access_road_type: str = "Tar Road",
    utilities: bool = True,
    topography: str = "Flat",
    distance_to_main_road_m: float = 0,
    fsi_far_ratio: float = 1.5,
    location_score: float | None = None,
    comps: Iterable[Mapping[str, Any]] | None = None,
    visual_analysis: Mapping[str, Any] | None = None,
    visual_adjustment_model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _validate_country(country)
    area = _positive("Plot area", plot_area_sqft)
    comp_rate, comp_count = _comparable_rate(comps)
    try:
        rate, tier = base_rate(city, locality)
    except ValueError:
        if comp_rate is None:
            raise
        rate, tier = comp_rate, "city"
        basis = f"{comp_count} verified land sales (100%)"
    else:
        rate *= 0.70  # residential site rate relative to ready apartment rate
        if comp_rate is not None:
            rate = 0.7 * comp_rate + 0.3 * rate
            basis = f"{comp_count} verified land sales (70%) + rate table (30%)"
        else:
            basis = (
                "Indicative land rate derived from the locality/city rate table "
                "(0.70 land factor)"
            )
    warnings = []
    if tier != "locality" and comp_rate is None:
        warnings.append("Locality not in the rate table; city-average land rate used.")

    road = float(road_width_ft or 0)
    access = _norm(access_road_type)
    factors = {
        "Zoning": ZONING_FACTOR.get(_norm(zoning), 1.0),
        "Size effect": _clip((2400.0 / area) ** 0.05, 0.90, 1.10),
        "Corner plot": 1.06 if corner_plot else 1.0,
        "Road width": 0.92 if road < 15 else 1.0 if road < 30 else 1.05 if road < 40 else 1.10,
        "Access road": 1.05 if "paved" in access or "highway" in access else 0.88 if "dirt" in access else 1.0,
        "Utilities": 1.0 if utilities else 0.90,
        "Topography": {"flat": 1.0, "sloped": 0.93, "irregular": 0.90}.get(_norm(topography), 1.0),
        "Distance to main road": 1.0 - min(0.15, float(distance_to_main_road_m or 0) / 100 * 0.01),
        "FSI/FAR": _clip(1.0 + 0.03 * (float(fsi_far_ratio or 1.5) - 1.5), 0.95, 1.08),
    }
    if location_score is not None:
        factors["Micro-location"] = 1.0 + _clip((float(location_score) - 5.0) * 0.015, -0.06, 0.06)
    multiplier = _clip(math.prod(factors.values()), 0.2, 1.8)
    base_price_per_sqft = rate * multiplier
    base_value = base_price_per_sqft * area
    pct = _interval_pct(tier, comp_count) + 0.05  # land is less standardised
    lower_bound = base_value * (1 - pct)
    upper_bound = base_value * (1 + pct)

    from land_visual_valuation import predict_visual_adjustment

    visual_result = predict_visual_adjustment(
        visual_adjustment_model,
        visual_analysis,
    )
    visual_factor = 1.0 + visual_result["adjustment_pct"]
    price_per_sqft = base_price_per_sqft * visual_factor
    value = base_value * visual_factor
    if visual_result["applied"]:
        lower_bound = max(
            0.0,
            lower_bound * (1.0 + visual_result["lower_adjustment_pct"]),
        )
        upper_bound = max(
            lower_bound,
            upper_bound * (1.0 + visual_result["upper_adjustment_pct"]),
        )

    return {
        "predicted_value": value,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "price_per_sqft": price_per_sqft,
        "base_value": base_value,
        "base_price_per_sqft": base_price_per_sqft,
        "base_rate_per_sqft": rate,
        "visual_adjustment_pct": visual_result["adjustment_pct"] * 100.0,
        "visual_adjustment_lower_pct": (
            visual_result["lower_adjustment_pct"] * 100.0
        ),
        "visual_adjustment_upper_pct": (
            visual_result["upper_adjustment_pct"] * 100.0
        ),
        "visual_adjustment_applied": visual_result["applied"],
        "visual_adjustment_reason": visual_result["reason"],
        "visual_features": visual_result["features"],
        "visual_contributions": visual_result["contributions"],
        "basis": basis,
        "tier": tier,
        "uncertainty_pct": pct * 100,
        "factors": factors,
        "warnings": warnings,
        "currency": "INR",
    }
