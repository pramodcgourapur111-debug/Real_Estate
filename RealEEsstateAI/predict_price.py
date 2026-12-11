"""Predict a synthetic demonstration price from command-line property details."""

from __future__ import annotations

import argparse
import sys

from demo_price_model import (
    DemoModelError,
    load_demo_model,
    predict_demo_price,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Get a synthetic demonstration prediction, not a real market valuation."
        )
    )
    parser.add_argument("--city", required=True)
    parser.add_argument("--locality", required=True)
    parser.add_argument("--property-type", required=True)
    parser.add_argument("--area-sqft", required=True, type=float)
    parser.add_argument("--bedrooms", required=True, type=float)
    parser.add_argument("--bathrooms", required=True, type=float)
    parser.add_argument("--balconies", required=True, type=float)
    parser.add_argument("--floor-number", required=True, type=float)
    parser.add_argument("--total-floors", required=True, type=float)
    parser.add_argument("--property-age-years", required=True, type=float)
    parser.add_argument("--furnishing", required=True)
    parser.add_argument("--parking-spaces", required=True, type=float)
    args = parser.parse_args()

    details = {
        "city": args.city,
        "locality": args.locality,
        "property_type": args.property_type,
        "area_sqft": args.area_sqft,
        "bedrooms": args.bedrooms,
        "bathrooms": args.bathrooms,
        "balconies": args.balconies,
        "floor_number": args.floor_number,
        "total_floors": args.total_floors,
        "property_age_years": args.property_age_years,
        "furnishing": args.furnishing,
        "parking_spaces": args.parking_spaces,
    }

    try:
        bundle = load_demo_model()
        prediction = predict_demo_price(bundle, details)
    except (DemoModelError, FileNotFoundError, OSError, ValueError) as error:
        print(f"Demo prediction failed: {error}", file=sys.stderr)
        return 1

    print("SYNTHETIC DEMONSTRATION ONLY - NOT A MARKET VALUATION")
    print(f"Predicted demo price: INR {prediction:,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
