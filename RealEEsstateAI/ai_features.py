"""Optional AI listing generation and renovation planning helpers."""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def generate_property_listing(
    property_details: dict[str, Any],
    *,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Generate property-category-specific marketing copy from supplied facts."""
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "Set OPENAI_API_KEY in the app environment to use listing generation."
        )

    safe_details = {
        str(name): value
        for name, value in property_details.items()
        if _has_marketing_value(value)
    }
    if not safe_details:
        raise ValueError("Property details are required to generate listing copy.")

    category = _property_marketing_category(safe_details)
    safe_details["property_category"] = category

    request_body = {
        "model": model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "temperature": 0.7,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "Write professional real-estate marketing for the supplied "
                    "property category, whether residential, vacant plot, commercial, "
                    "agricultural, or industrial. Use only supplied facts. Never "
                    "invent dimensions, price, location, amenities, legal status, "
                    "condition, zoning, access, utilities, approvals, yields, views, "
                    "or guarantees. Omit unavailable details rather than guessing. "
                    "Use category-appropriate language and distinguish plot area "
                    "from built-up area. Return JSON with exactly these string keys: "
                    "title, headline, description, social_media_ad; and "
                    "key_features (array of 3-6 factual strings)."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(safe_details, ensure_ascii=False),
            },
        ],
    }
    request = Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=45) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(
            f"Listing generation API returned HTTP {error.code}: {detail}"
        ) from error
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not generate property listing: {error}") from error

    try:
        content = payload["choices"][0]["message"]["content"]
        result = json.loads(content)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "Listing generation returned an invalid response format."
        ) from error

    title = result.get("title")
    headline = result.get("headline")
    features = result.get("key_features")
    description = result.get("description")
    social_media_ad = result.get("social_media_ad")
    if (
        not isinstance(title, str)
        or not title.strip()
        or not isinstance(headline, str)
        or not headline.strip()
        or not isinstance(features, list)
        or not 3 <= len(features) <= 6
        or not all(isinstance(item, str) and item.strip() for item in features)
        or not isinstance(description, str)
        or not description.strip()
        or not isinstance(social_media_ad, str)
        or not social_media_ad.strip()
    ):
        raise RuntimeError("Listing generation returned incomplete listing content.")
    return {
        "title": title.strip(),
        "headline": headline.strip(),
        "key_features": [item.strip() for item in features],
        "description": description.strip(),
        "social_media_ad": social_media_ad.strip(),
        "property_category": category,
    }


def _property_marketing_category(details: dict[str, Any]) -> str:
    """Resolve an explicit category without inferring facts from missing fields."""
    value = str(
        details.get("property_category")
        or details.get("property_type")
        or details.get("asset_type")
        or ""
    ).strip()
    normalized = re.sub(r"[\s_-]+", " ", value).casefold()
    categories = {
        "independent house": "independent house",
        "house": "independent house",
        "apartment": "apartment / flat",
        "flat": "apartment / flat",
        "apartment / flat": "apartment / flat",
        "residential plot": "residential vacant plot",
        "residential vacant plot": "residential vacant plot",
        "commercial plot": "commercial plot",
        "commercial building": "commercial building",
        "agricultural land": "agricultural land",
        "farm land": "agricultural land",
        "shop": "shop / office",
        "office": "shop / office",
        "shop / office": "shop / office",
        "industrial property": "industrial property",
        "industrial": "industrial property",
        "home": "residential property",
        "land": "land",
        "residential": "residential property",
        "commercial": "commercial property",
    }
    return categories.get(normalized, value or "property (category not specified)")


def _has_marketing_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    if isinstance(value, str):
        return value.strip().casefold() not in {
            "",
            "none",
            "null",
            "nan",
            "nat",
            "<na>",
            "not available",
            "not provided",
            "unavailable",
        }
    return True


def renovation_cost_range(
    upgrade: str,
    living_area_sqft: float,
) -> tuple[float, float]:
    """Return an indicative India-market renovation cost range in INR."""
    if not math.isfinite(living_area_sqft) or living_area_sqft <= 0:
        raise ValueError("Living area must be a positive finite number.")
    fixed_costs = {
        "Add one bathroom": (250_000.0, 650_000.0),
        "Kitchen renovation": (350_000.0, 1_200_000.0),
        "Solar panels": (250_000.0, 700_000.0),
    }
    if upgrade == "Modern flooring":
        return living_area_sqft * 120.0, living_area_sqft * 350.0
    if upgrade not in fixed_costs:
        raise ValueError(f"Unsupported renovation option: {upgrade}")
    return fixed_costs[upgrade]
