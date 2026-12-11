from io import BytesIO
import json
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from PIL import Image

import broker_valuation
import proptech_features
import vision_appraisal
import vision_module
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from india_finance import (
    calculate_acquisition_cost,
    carpet_to_super_built_up,
    circle_rate_comparison,
    super_built_up_to_carpet,
)
from pdf_generator import generate_client_appraisal_pdf
from valuation_evidence import comparable_sales, confidence_from_comps
from valuation_evidence import nearby_verified_sales
from proptech_features import (
    generate_valuation_pdf,
    generate_valuation_summary_pdf,
    geocode_property_address,
)
from ai_features import generate_property_listing
from price_model import _preprocessor, build_property_features
from valuation_engine import estimate_home_value, estimate_land_value
from land_visual_valuation import (
    analyze_land_photos,
    calibrate_visual_adjustment_model,
    predict_visual_adjustment,
    validate_land_visual_observations,
)
from xai_engine import create_waterfall_chart, explain_prediction


def _approved_sales(count=6):
    rows = []
    for index in range(count):
        rows.append(
            {
                "city": "Bengaluru",
                "state": "Karnataka",
                "district": "Bengaluru Urban",
                "taluk": "Bengaluru North",
                "locality": "Whitefield",
                "property_type": "Apartment",
                "carpet_area_sqft": 900 + index * 10,
                "built_up_area_sqft": 1100 + index * 10,
                "bedrooms": 2,
                "bathrooms": 2,
                "price_inr": 10_000_000 + index * 100_000,
                "sale_date": "2026-01-15",
                "property_age_years": 5,
                "latitude": 12.97 + index * 0.001,
                "longitude": 77.75,
            }
        )
    return pd.DataFrame(rows)


def test_comparables_prefer_same_locality_and_use_approved_sale_fields():
    sales = pd.concat(
        [
            _approved_sales(6),
            pd.DataFrame(
                [
                    {
                        **_approved_sales(1).iloc[0].to_dict(),
                        "locality": "Sarjapur",
                        "price_inr": 1,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    comps = comparable_sales(
        sales,
        {
            "city": "Bengaluru",
            "locality": "Whitefield",
            "carpet_area_sqft": 950,
            "bedrooms": 2,
        },
    )

    assert len(comps) == 5
    assert comps["Locality Match"].all()
    assert comps["Verified Price (INR)"].gt(0).all()


def test_comparables_exclude_other_districts_when_district_is_known():
    sales = _approved_sales(3)
    sales.loc[2, "district"] = "Mysuru"

    comps = comparable_sales(
        sales,
        {
            "city": "Bengaluru",
            "district": "Bengaluru Urban",
            "locality": "Whitefield",
            "carpet_area_sqft": 950,
            "bedrooms": 2,
        },
    )

    assert len(comps) == 2
    assert comps["District"].eq("Bengaluru Urban").all()


def test_local_confidence_uses_all_local_approved_records():
    sales = _approved_sales(10)
    comps = comparable_sales(
        sales,
        {
            "city": "Bengaluru",
            "locality": "Whitefield",
            "carpet_area_sqft": 950,
            "bedrooms": 2,
        },
    )
    confidence = confidence_from_comps(
        comps,
        locality="Whitefield",
        city="Bengaluru",
        approved_sales=sales,
    )

    assert confidence["local_records"] == 10
    assert 0 < confidence["score"] <= 100


def test_missing_locality_comps_produces_zero_evidence_not_fake_records():
    comps = comparable_sales(
        _approved_sales(5),
        {
            "city": "Bengaluru",
            "locality": "Unlisted Locality",
            "carpet_area_sqft": 900,
            "bedrooms": 2,
        },
    )
    confidence = confidence_from_comps(
        comps,
        locality="Unlisted Locality",
        city="Bengaluru",
        approved_sales=_approved_sales(5),
    )

    assert len(comps) == 5
    assert not comps["Locality Match"].any()
    assert confidence["score"] == 0
    assert confidence["local_records"] == 0


def test_shap_explanation_is_per_property_and_chart_is_diverging():
    rows = []
    targets = []
    for index in range(12):
        rows.append(
            build_property_features(
                {
                    "city": "Bengaluru",
                    "locality": f"Area {index % 3}",
                    "property_type": "Apartment",
                    "built_up_area_sqft": 900 + index * 30,
                    "carpet_area_sqft": 700 + index * 20,
                    "bedrooms": 2 + index % 2,
                    "bathrooms": 2,
                    "property_age_years": index,
                    "floor_number": 2,
                    "total_floors": 10,
                    "amenities": ["Parking"] if index % 2 else [],
                }
            ).iloc[0].to_dict()
        )
        targets.append(8_000_000 + index * 250_000)
    features = pd.DataFrame(rows)
    pipeline = Pipeline(
        [
            ("preprocessor", _preprocessor(list(features.columns))),
            ("regressor", RandomForestRegressor(n_estimators=20, random_state=4)),
        ]
    )
    pipeline.fit(features, targets)
    bundle = {
        "model": pipeline,
        "feature_columns": list(features.columns),
    }

    explanation = explain_prediction(
        bundle,
        {
            "city": "Bengaluru",
            "locality": "Area 1",
            "property_type": "Apartment",
            "built_up_area_sqft": 1200,
            "carpet_area_sqft": 900,
            "bedrooms": 3,
            "bathrooms": 2,
            "property_age_years": 4,
            "floor_number": 2,
            "total_floors": 10,
            "amenities": ["Parking"],
        },
        reference_baseline_inr=8_500_000,
    )
    chart = create_waterfall_chart(explanation)

    assert explanation["contributions"]
    assert explanation["prediction_inr"] > 0
    assert explanation["baseline_inr"] == 8_500_000
    assert any(
        item["feature"] == "Locality median baseline adjustment"
        for item in explanation["contributions"]
    )
    assert len(chart.data) == 1
    assert chart.data[0].orientation == "h"


def test_area_and_acquisition_cost_calculations_validate_assumptions():
    assert carpet_to_super_built_up(1000, 25) == 1250
    assert super_built_up_to_carpet(1250, 25) == 1000
    ready = calculate_acquisition_cost(
        10_000_000,
        stamp_duty_pct=5,
        registration_pct=1,
        construction_status="Ready-to-Move",
    )
    under_construction = calculate_acquisition_cost(
        10_000_000,
        stamp_duty_pct=5,
        registration_pct=1,
        construction_status="Under Construction",
    )
    assert ready.gst_inr == 0
    assert under_construction.gst_inr == 500_000
    assert ready.total_inr == 10_600_000
    assert circle_rate_comparison(12_000_000, 1000, 10_000) == pytest.approx(20)
    with pytest.raises(ValueError, match="[Ll]oading factor"):
        carpet_to_super_built_up(1000, 120)


def test_indian_city_alias_uses_local_inr_rate_and_foreign_locations_are_rejected():
    estimate = estimate_home_value(
        city="Bengaluru Urban",
        country="India",
        locality="Whitefield",
        area_sqft=1000,
    )

    assert estimate["base_rate_per_sqft"] == 8500
    assert estimate["currency"] == "INR"
    assert estimate["predicted_value"] > 8_000_000
    with pytest.raises(ValueError, match="Indian property locations only"):
        estimate_home_value(
            city="Seattle",
            country="United States",
            area_sqft=1000,
        )
    with pytest.raises(ValueError, match="Indian property locations only"):
        estimate_land_value(
            city="Seattle",
            country="United States",
            plot_area_sqft=1000,
        )


@pytest.mark.parametrize("plot_area", [None, 0])
def test_indicative_land_estimate_rejects_missing_or_zero_plot_area(plot_area):
    with pytest.raises(ValueError, match="Plot area must be"):
        estimate_land_value(
            city="Bengaluru",
            locality="Whitefield",
            plot_area_sqft=plot_area,
        )


def test_land_visual_observation_schema_rejects_unknown_values():
    observation = validate_land_visual_observations(
        {
            "source": "openai_vision",
            "model_id": "test-model",
            "observations": {
                "road_access": {
                    "value": "direct",
                    "evidence": "Paved road is visible along the frontage.",
                    "confidence": 0.91,
                    "observable": True,
                },
                "terrain_slope": {
                    "value": "not-a-real-category",
                    "evidence": "Unrecognized response.",
                    "confidence": 0.8,
                    "observable": True,
                },
                "visible_infrastructure": {
                    "value": ["paved_road", "power_lines", "invented_category"],
                    "evidence": "Road and overhead lines are visible.",
                    "confidence": 0.88,
                    "observable": True,
                },
            },
        }
    )

    assert observation["observations"]["road_access"]["observable"]
    assert not observation["observations"]["terrain_slope"]["observable"]
    assert observation["observations"]["visible_infrastructure"]["value"] == [
        "paved_road",
        "power_lines",
    ]
    assert "terrain_slope" in observation["unknown_fields"]


def test_uncalibrated_visual_observations_never_change_land_price():
    base = estimate_land_value(
        city="Bengaluru",
        locality="Whitefield",
        plot_area_sqft=2400,
    )
    analysis = validate_land_visual_observations(
        {
            "source": "openai_vision",
            "model_id": "test-model",
            "observations": {
                "road_access": {
                    "value": "direct",
                    "evidence": "A paved road is visible.",
                    "confidence": 0.9,
                    "observable": True,
                }
            },
        }
    )
    enhanced = estimate_land_value(
        city="Bengaluru",
        locality="Whitefield",
        plot_area_sqft=2400,
        visual_analysis=analysis,
        visual_adjustment_model=None,
    )

    assert enhanced["predicted_value"] == pytest.approx(base["predicted_value"])
    assert enhanced["base_value"] == pytest.approx(base["base_value"])
    assert enhanced["visual_adjustment_applied"] is False
    assert enhanced["visual_adjustment_pct"] == 0.0


def test_calibration_requires_admin_reviewed_photo_linked_sales():
    result = calibrate_visual_adjustment_model(
        pd.DataFrame(
            [
                {
                    "property_type": "Residential Plot",
                    "city": "Bengaluru",
                    "locality": "Whitefield",
                    "sale_date": "2026-01-01",
                    "price_inr": 10_000_000,
                    "land_area_sqft": 2400,
                    "verified_sale": True,
                    "verification_status": "verified",
                    "land_visual_reviewed_by_admin": False,
                    "land_visual_observations": {},
                }
            ]
        )
    )

    assert result["status"] == "insufficient_reviewed_data"
    assert "Need at least" in result["reason"]
    assert result["model"] is None


def test_image_model_uses_chronological_train_validation_and_unseen_test_splits():
    rows = []
    start = pd.Timestamp("2026-01-01")
    for index in range(100):
        direct_access = index % 2 == 0
        rows.append(
            {
                "transaction_id": f"verified-plot-{index}",
                "property_type": "Residential Plot",
                "city": "Bengaluru",
                "locality": "Whitefield",
                "sale_date": (start + pd.Timedelta(days=index)).date().isoformat(),
                "price_inr": 18_000_000 if direct_access else 6_000_000,
                "land_area_sqft": 2400,
                "zoning_category": "Residential",
                "road_width_ft": 20,
                "access_road_type": "Tar Road",
                "topography_type": "Flat",
                "verified_sale": True,
                "verification_status": "verified",
                "land_visual_reviewed_by_admin": True,
                "land_photo_association_status": "approved",
                "land_photo_ids": [f"photo-{index}"],
                "land_photo_sha256s": [f"sha256-{index}"],
                "land_visual_observations": {
                    "source": "openai_vision",
                    "model_id": "test-vision-v1",
                    "observations": {
                        "road_access": {
                            "value": "direct" if direct_access else "nearby",
                            "evidence": "Road visibility described in this fixture.",
                            "confidence": 0.9,
                            "observable": True,
                        }
                    },
                },
            }
        )

    calibration = calibrate_visual_adjustment_model(pd.DataFrame(rows))

    assert calibration["status"] == "validated", calibration["reason"]
    report = calibration["validation"]
    assert report["training_records"] == 60
    assert report["validation"]["records"] == 20
    assert report["test"]["records"] == 20
    assert report["train_end"] < report["validation_start"]
    assert report["validation_end"] < report["test_start"]
    assert report["validation"]["mae_improvement_pct"] >= 5
    assert report["test"]["mae_improvement_pct"] >= 5
    assert report["test"]["mae_improvement_ci_95_pct"][0] > 0
    assert calibration["model"]["approval_eligible"]
    assert calibration["model"]["validation"]["fit_records_exclude_validation_and_test"]


def test_predict_visual_adjustment_requires_model_version_and_quality():
    analysis = validate_land_visual_observations(
        {
            "source": "openai_vision",
            "model_id": "model-a",
            "observations": {
                "development_level": {
                    "value": "dense",
                    "evidence": "Many nearby buildings are visible.",
                    "confidence": 0.9,
                    "observable": True,
                }
            },
        }
    )
    analysis["quality_score"] = 70.0
    result = predict_visual_adjustment(
        {
            "validated": True,
            "feature_schema_version": 2,
            "model_id": "model-b",
            "feature_names": ["development_level=dense"],
            "intercept": 0.0,
            "coefficients": {"development_level=dense": 0.02},
            "target_adjustment_bounds": [-0.10, 0.10],
            "validation": {
                "holdout_error_p05": -0.01,
                "holdout_error_p95": 0.01,
            },
        },
        analysis,
    )

    assert result["applied"] is False
    assert "differs" in result["reason"]

def test_batch_valuation_withholds_rows_below_exact_locality_threshold(monkeypatch):
    approved = _approved_sales(50)
    monkeypatch.setattr(
        broker_valuation,
        "assess_valuation_readiness",
        lambda *_args, **_kwargs: {"available": True, "reason": ""},
    )
    uploaded = pd.DataFrame(
        [
            {
                "city": "Bengaluru",
                "state": "Karnataka",
                "district": "Bengaluru Urban",
                "locality": "Sarjapur",
                "property_type": "Apartment",
                "built_up_area_sqft": 1200,
                "bedrooms": 2,
                "bathrooms": 2,
                "property_age_years": 5,
            }
        ]
    )

    result = broker_valuation.value_batch(uploaded, approved, {"model": object()})

    assert result.loc[0, "approved_locality_records"] == 0
    assert result.loc[0, "valuation_status"] == (
        "Insufficient approved locality records: 0/50; valuation withheld."
    )
    assert pd.isna(result.loc[0, "predicted_value_inr"])


def test_batch_csv_requires_location_type_and_area():
    with pytest.raises(ValueError, match="city"):
        broker_valuation.validate_batch_csv(
            pd.DataFrame(
                [
                    {
                        "state": "Karnataka",
                        "district": "Bengaluru Urban",
                        "locality": "Whitefield",
                        "property_type": "Apartment",
                        "built_up_area_sqft": 1000,
                        "bedrooms": 2,
                        "bathrooms": 2,
                        "property_age_years": 5,
                    }
                ]
            )
        )


def test_batch_land_input_uses_plot_area_without_built_up_area():
    uploaded = pd.DataFrame(
        [
            {
                "state": "Karnataka",
                "district": "Bengaluru Urban",
                "city": "Bengaluru",
                "locality": "Whitefield",
                "property_type": "Vacant Land",
                "plot_area_sqft": 2400,
            }
        ]
    )

    normalized = broker_valuation.validate_batch_csv(uploaded)

    assert "built_up_area_sqft" not in normalized.columns
    assert broker_valuation._validate_property_row(normalized.iloc[0]) is None


@pytest.mark.parametrize("plot_area", [None, 0])
def test_batch_land_input_rejects_missing_or_zero_plot_area(plot_area):
    row = pd.Series(
        {
            "state": "Karnataka",
            "district": "Bengaluru Urban",
            "city": "Bengaluru",
            "locality": "Whitefield",
            "property_type": "Open Plot",
            "land_area_sqft": plot_area,
        }
    )

    assert broker_valuation._validate_property_row(row) == (
        "land_area_sqft must be a positive finite number."
    )


def test_batch_land_uses_land_rate_engine_only_after_readiness_gates(monkeypatch):
    approved_land_sales = pd.DataFrame(
        [
            {
                "city": "Bengaluru",
                "locality": "Whitefield",
                "property_type": "Residential Plot",
                "land_area_sqft": 2400 + index,
                "price_inr": 6_000_000 + index * 10_000,
            }
            for index in range(50)
        ]
    )
    monkeypatch.setattr(
        broker_valuation,
        "assess_valuation_readiness",
        lambda *_args, **_kwargs: {"available": True, "reason": ""},
    )
    uploaded = pd.DataFrame(
        [
            {
                "state": "Karnataka",
                "district": "Bengaluru Urban",
                "city": "Bengaluru",
                "locality": "Whitefield",
                "property_type": "Residential Plot",
                "plot_area_sqft": 2400,
            }
        ]
    )

    result = broker_valuation.value_batch(
        uploaded,
        approved_land_sales,
        {"model": object()},
    )

    assert result.loc[0, "valuation_status"] == (
        "Valuation ready (indicative land rate)"
    )
    assert result.loc[0, "predicted_value_inr"] > 0


def test_uploaded_land_photo_still_produces_inspection_cues(monkeypatch):
    photo = BytesIO()
    Image.new("RGB", (16, 16), (40, 120, 40)).save(photo, format="PNG")
    monkeypatch.setattr(
        vision_module,
        "analyze_images",
        lambda _images: {
            "features": {"image_quality": 70.0},
            "quality_score": 70.0,
            "key_visual_features": ["field"],
            "top_predictions": [],
        },
    )

    analysis = vision_module.analyze_land_images([photo.getvalue()])

    assert analysis["quality_score"] == 70.0
    assert analysis["land_visual_cues"]["vegetation_area_pct"] > 0


def test_manual_land_location_survives_osm_failure_and_still_values(monkeypatch):
    from streamlit.testing.v1 import AppTest

    def unavailable_osm(*_args, **_kwargs):
        raise RuntimeError("test read timeout")

    monkeypatch.setattr(
        proptech_features,
        "fetch_usd_inr_rate",
        lambda: (83.0, "test"),
    )
    monkeypatch.setattr(
        proptech_features,
        "fetch_nearby_amenities",
        unavailable_osm,
    )
    app = AppTest.from_file("app.py", default_timeout=60)
    app.session_state["authenticated"] = True
    app.session_state["auth_user"] = {
        "id": 9977,
        "username": "land-workflow-test",
        "email": "land-workflow@example.test",
        "last_login": "2026-12-10T00:00:00",
    }
    app.run()
    app.radio(key="asset_type").set_value("Land")
    app.run()
    for key, value in {
        "manual_location_city": "Bengaluru",
        "manual_location_locality": "Whitefield",
        "manual_location_state": "Karnataka",
        "manual_location_latitude": "12.9716",
        "manual_location_longitude": "77.5946",
    }.items():
        app.text_input(key=key).set_value(value)
    app.run()
    app.button(key="apply_manual_location").click().run()
    app.button(key="calculate_micro_location_score").click().run()

    assert not app.exception
    assert any(
        "Live nearby amenity information is unavailable" in item.value
        for item in app.warning
    )
    app.number_input(key="land_plot_area").set_value(2400)
    app.run()
    next(
        button
        for button in app.button
        if button.label.startswith("Estimate Land Value")
    ).click().run()

    assert not app.exception
    valued_plot = app.session_state["last_land_valuation"]
    assert valued_plot["city"] == "Bengaluru"
    assert valued_plot["locality"] == "Whitefield"
    assert valued_plot["total_price"] > 0
    assert valued_plot["micro_location_score"] is None
    assert any(
        location.get("latitude") == 12.9716
        and location.get("longitude") == 77.5946
        for location in app.session_state["property_location_records"].values()
    )

    app.text_input(key="manual_location_latitude").set_value("")
    app.text_input(key="manual_location_longitude").set_value("")
    app.run()
    app.button(key="apply_manual_location").click().run()
    assert not app.exception
    assert any(
        "land valuation can continue" in item.value
        for item in app.success
    )
    assert (
        "selected_lat" not in app.session_state
        or app.session_state["selected_lat"] is None
    )
    assert (
        "selected_lon" not in app.session_state
        or app.session_state["selected_lon"] is None
    )
    next(
        button
        for button in app.button
        if button.label.startswith("Estimate Land Value")
    ).click().run()
    assert not app.exception
    assert app.session_state["last_land_valuation"]["total_price"] > 0


def test_overpass_lookup_rejects_invalid_coordinates_before_network_call():
    with patch.object(proptech_features, "_post_overpass_query") as post:
        with pytest.raises(ValueError, match="valid range"):
            proptech_features.fetch_nearby_amenities(91, 77)
    post.assert_not_called()


def test_overpass_query_caches_repeat_coordinates_and_filters_outside_radius():
    proptech_features._amenity_cache.clear()
    payload = {
        "elements": [
            {
                "type": "node",
                "id": 1,
                "lat": 12.97,
                "lon": 77.59,
                "tags": {"amenity": "school"},
            },
            {
                "type": "node",
                "id": 2,
                "lat": 13.10,
                "lon": 77.59,
                "tags": {"amenity": "school"},
            },
        ]
    }
    with patch.object(
        proptech_features,
        "_post_overpass_query",
        return_value=(json.dumps(payload).encode(), 200, {}),
    ) as post:
        first = proptech_features.fetch_nearby_amenities(12.97, 77.59)
        repeated = proptech_features.fetch_nearby_amenities(12.970001, 77.590001)

    assert first == repeated
    assert first["Schools"]["count"] == 1
    post.assert_called_once()
    query = post.call_args.args[1]
    assert query.count("nwr(around:1500") == 7
    proptech_features._amenity_cache.clear()


def test_overpass_timeout_and_server_failure_retry_then_use_alternative(monkeypatch):
    proptech_features._amenity_cache.clear()
    monkeypatch.setattr(proptech_features, "sleep", lambda _seconds: None)
    response = (b'{"elements":[]}', 200, {})
    with patch.object(
        proptech_features,
        "_post_overpass_query",
        side_effect=[
            TimeoutError("read timed out"),
            (b"", 503, {}),
            response,
        ],
    ) as post:
        result = proptech_features.fetch_nearby_amenities(12.97, 77.59)

    assert all(item["count"] == 0 for item in result.values())
    assert [entry.args[0] for entry in post.call_args_list] == [
        proptech_features.OVERPASS_ENDPOINTS[0],
        proptech_features.OVERPASS_ENDPOINTS[0],
        proptech_features.OVERPASS_ENDPOINTS[1],
    ]
    proptech_features._amenity_cache.clear()


def test_overpass_rate_limit_honors_retry_after(monkeypatch):
    proptech_features._amenity_cache.clear()
    waited = []
    monkeypatch.setattr(proptech_features, "sleep", waited.append)
    with patch.object(
        proptech_features,
        "_post_overpass_query",
        side_effect=[
            (b"", 429, {"retry-after": "2"}),
            (b'{"elements":[]}', 200, {}),
        ],
    ) as post:
        result = proptech_features.fetch_nearby_amenities(12.96, 77.60)

    assert waited == [2.0]
    assert post.call_count == 2
    assert all(item["count"] == 0 for item in result.values())
    proptech_features._amenity_cache.clear()


def test_overpass_http_client_uses_separate_connect_and_read_timeouts():
    response = Mock()
    response.read.return_value = b'{"elements":[]}'
    response.status = 200
    response.getheaders.return_value = []
    connection = Mock()
    connection.sock = Mock()
    connection.getresponse.return_value = response
    with patch.object(proptech_features, "HTTPSConnection", return_value=connection) as https:
        result = proptech_features._post_overpass_query(
            proptech_features.OVERPASS_ENDPOINTS[0],
            "[out:json];out;",
        )

    assert result[1] == 200
    https.assert_called_once_with(
        "overpass-api.de",
        443,
        timeout=proptech_features.OVERPASS_CONNECT_TIMEOUT,
    )
    connection.sock.settimeout.assert_called_once_with(
        proptech_features.OVERPASS_READ_TIMEOUT
    )
    connection.close.assert_called_once()


def test_unknown_city_has_no_generic_fabricated_rate():
    with pytest.raises(ValueError, match="No indicative land/property rate"):
        estimate_land_value(
            city="Unlisted Indian Town",
            locality="Unknown Locality",
            plot_area_sqft=2000,
        )


def test_unknown_city_can_use_sufficient_verified_land_comparables():
    comparables = [
        {"price": 5_000_000 + index * 100_000, "area_sqft": 2000 + index * 10}
        for index in range(5)
    ]

    estimate = estimate_land_value(
        city="Unlisted Indian Town",
        locality="Known Village",
        plot_area_sqft=2000,
        comps=comparables,
    )

    assert estimate["base_rate_per_sqft"] > 0
    assert "5 verified land sales (100%)" in estimate["basis"]


def test_indicative_land_value_reports_rate_range_and_applied_factors():
    result = estimate_land_value(
        city="Bengaluru Urban",
        locality="Whitefield",
        plot_area_sqft=2400,
    )

    assert result["base_rate_per_sqft"] == 8500 * 0.70
    assert result["predicted_value"] == pytest.approx(
        2400 * result["price_per_sqft"]
    )
    assert result["lower_bound"] < result["predicted_value"] < result["upper_bound"]
    assert "Zoning" in result["factors"]
    assert "Micro-location" not in result["factors"]
    assert "Indicative" in result["basis"]


@pytest.mark.parametrize(
    "property_type,area_field,area_basis",
    [
        ("Residential Plot", "land_area_sqft", "land"),
        ("Commercial Plot", "land_area_sqft", "land"),
        ("Industrial Land", "land_area_sqft", "land"),
        ("Agricultural Land", "land_area_sqft", "land"),
        ("Independent House", "built_up_area_sqft", "built_up"),
        ("Apartment", "built_up_area_sqft", "built_up"),
        ("Commercial Building", "built_up_area_sqft", "built_up"),
        ("Shop / Office", "built_up_area_sqft", "built_up"),
    ],
)
def test_property_area_validation_routes_land_and_building_types(
    property_type,
    area_field,
    area_basis,
):
    features = build_property_features(
        {
            "property_type": property_type,
            "city": "Bengaluru",
            "locality": "Whitefield",
            area_field: 2400,
        }
    )

    assert features.iloc[0]["area_basis"] == area_basis
    assert features.iloc[0]["valuation_area_sqft"] == 2400
    if area_basis == "land":
        assert pd.isna(features.iloc[0]["built_up_area_sqft"])


@pytest.mark.parametrize(
    "property_type",
    [
        "Apartment",
        "Independent House",
        "Villa",
        "Commercial Space",
        "Commercial Building",
        "Shop / Office",
        "Builder Floor",
        "Penthouse",
        "Industrial Property",
    ],
)
def test_indicative_building_rates_cover_supported_categories(property_type):
    result = estimate_home_value(
        city="Bengaluru",
        locality="Whitefield",
        property_type=property_type,
        area_sqft=1200,
    )

    assert result["predicted_value"] > 0
    assert result["lower_bound"] < result["predicted_value"] < result["upper_bound"]
    if property_type in {
        "Commercial Space",
        "Commercial Building",
        "Shop / Office",
        "Builder Floor",
        "Penthouse",
        "Industrial Property",
    }:
        assert any("No category-specific rate data" in warning for warning in result["warnings"])


def test_batch_validates_row_values_even_when_locality_has_insufficient_data(
    monkeypatch,
):
    approved = pd.DataFrame()
    monkeypatch.setattr(
        broker_valuation,
        "assess_valuation_readiness",
        lambda *_args, **_kwargs: {"available": False, "reason": "Not ready."},
    )
    uploaded = pd.DataFrame(
        [
            {
                "state": "Karnataka",
                "district": "Bengaluru Urban",
                "city": "Bengaluru",
                "locality": "Whitefield",
                "property_type": "Apartment",
                "built_up_area_sqft": "unknown",
                "bedrooms": 2,
                "bathrooms": 2,
                "property_age_years": 5,
            }
        ]
    )

    result = broker_valuation.value_batch(uploaded, approved, None)

    assert result.loc[0, "valuation_status"] == (
        "Invalid property input: built_up_area_sqft must be a positive finite number."
    )


def test_locality_ready_batch_rows_still_require_a_compatible_global_model(monkeypatch):
    approved = _approved_sales(50)
    monkeypatch.setattr(
        broker_valuation,
        "assess_valuation_readiness",
        lambda *_args, **_kwargs: {
            "available": False,
            "reason": "No compatible verified INR valuation model is available.",
        },
    )
    uploaded = pd.DataFrame(
        [
            {
                "state": "Karnataka",
                "district": "Bengaluru Urban",
                "city": "Bengaluru",
                "locality": "Whitefield",
                "property_type": "Apartment",
                "built_up_area_sqft": 1200,
                "bedrooms": 2,
                "bathrooms": 2,
                "property_age_years": 5,
            }
        ]
    )

    result = broker_valuation.value_batch(uploaded, approved, None)

    assert result.loc[0, "approved_locality_records"] == 50
    assert result.loc[0, "valuation_status"] == (
        "No compatible verified INR valuation model is available."
    )
    assert pd.isna(result.loc[0, "predicted_value_inr"])


def test_generic_vision_pipeline_never_creates_appraisal_tags_or_modifier(monkeypatch):
    monkeypatch.setattr(
        vision_appraisal,
        "load_real_estate_vision_model",
        lambda: {"model_type": "generic_imagenet_resnet18"},
    )
    monkeypatch.setattr(
        "photo_analyzer.analyze_single_photo",
        lambda _content: {"primary_label": "kitchen", "quality_score": 90},
    )

    result = vision_appraisal.appraise_photo(b"image")

    assert result["real_estate_classifier_available"] is False
    assert result["condition_score"] is None
    assert result["amenity_tags"] == []
    assert result["defect_tags"] == []
    assert result["price_modifier_pct"] == 0


def test_client_pdf_contains_a_valid_pdf_header():
    pdf = generate_client_appraisal_pdf(
        property_details={"City": "Bengaluru"},
        lower_bound_inr=1_000_000,
        upper_bound_inr=1_200_000,
        confidence_pct=50,
        contributions=[{"feature": "area", "impact_inr": 100_000}],
        comps=[],
    )

    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 500


def test_primary_valuation_pdfs_render_complete_residential_data():
    attributes = {
        "Property type": "Independent House",
        "City": "Bengaluru",
        "Plot area (sq.ft)": 2400,
        "Built-up area (sq.ft)": 1800,
        "Price per sq.ft": 6666.67,
        "Model confidence": 0.82,
    }
    detailed = generate_valuation_pdf(
        property_name="Complete residential valuation",
        predicted_value=12_000_000,
        lower_bound=10_800_000,
        upper_bound=13_200_000,
        attributes=attributes,
        area_name="Whitefield, Bengaluru",
        latitude=12.9716,
        longitude=77.5946,
        feature_contributions=[("built-up area", 0.25), ("location", 0.12)],
        photos=[],
        exchange_rate=83.5,
        exchange_rate_updated_at="2026-12-10",
    )
    summary = generate_valuation_summary_pdf(
        property_name="Complete residential valuation",
        predicted_value=12_000_000,
        lower_bound=10_800_000,
        upper_bound=13_200_000,
        attributes=attributes,
        latitude=12.9716,
        longitude=77.5946,
        exchange_rate=83.5,
        inspection_timestamp="2026-12-10",
    )

    assert detailed.startswith(b"%PDF")
    assert summary.startswith(b"%PDF")


@pytest.mark.parametrize(
    "property_type,expected_category,area_field",
    [
        ("Residential vacant plot", "residential vacant plot", "plot_area_sqft"),
        ("Independent house", "independent house", "built_up_area_sqft"),
        ("Apartment / flat", "apartment / flat", "built_up_area_sqft"),
        ("Commercial plot", "commercial plot", "plot_area_sqft"),
        ("Commercial building", "commercial building", "built_up_area_sqft"),
        ("Agricultural land", "agricultural land", "plot_area_sqft"),
        ("Shop / office", "shop / office", "built_up_area_sqft"),
        ("Industrial property", "industrial property", "built_up_area_sqft"),
    ],
)
def test_ai_marketing_request_uses_category_and_only_provided_facts(
    property_type,
    expected_category,
    area_field,
):
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.read.return_value = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "title": "Bengaluru plot",
                                "headline": "Residential plot in Bengaluru",
                                "key_features": ["2,400 sq.ft plot", "Bengaluru location", "₹9,000,000 asking price"],
                                "description": "A plot with the supplied area and location.",
                                "social_media_ad": "Explore this 2,400 sq.ft Bengaluru plot.",
                            }
                        )
                    }
                }
            ]
        }
    ).encode()
    with patch("ai_features.urlopen", return_value=response) as urlopen:
        listing = generate_property_listing(
            {
                "property_type": property_type,
                area_field: 2400,
                "city": "Bengaluru",
                "price_inr": 9_000_000,
                "missing_fact": None,
            },
            api_key="test-key",
        )
    request_body = json.loads(urlopen.call_args.args[0].data)
    sent_details = json.loads(request_body["messages"][1]["content"])

    assert listing["property_category"] == expected_category
    assert listing["title"] == "Bengaluru plot"
    assert listing["social_media_ad"]
    assert sent_details[area_field] == 2400
    assert sent_details["property_category"] == expected_category
    assert "missing_fact" not in sent_details


def test_geocoder_returns_address_coordinates_and_uses_cache():
    result = Mock()
    result.latitude = 12.9716
    result.longitude = 77.5946
    result.address = "10 Example Road, Bengaluru"
    result.raw = {"address": {"road": "Example Road", "city": "Bengaluru"}}
    with patch("proptech_features.Nominatim") as geocoder:
        geocoder.return_value.geocode.return_value = result
        proptech_features._cached_geocode_property_address.cache_clear()
        first = geocode_property_address("10 Example Road, Bengaluru")
        second = geocode_property_address("10 Example Road, Bengaluru")

    assert first == second
    assert first[0:3] == (12.9716, 77.5946, "10 Example Road, Bengaluru")
    geocoder.return_value.geocode.assert_called_once()


def test_geocoder_retries_timeouts_and_returns_none_for_unmatched_address():
    from geopy.exc import GeocoderTimedOut

    result = Mock()
    result.latitude = 12.97
    result.longitude = 77.59
    result.address = "Example Street, Bengaluru"
    result.raw = {"address": {"road": "Example Street", "city": "Bengaluru"}}
    with (
        patch("proptech_features.Nominatim") as geocoder,
        patch("proptech_features.sleep"),
    ):
        geocoder.return_value.geocode.side_effect = [
            GeocoderTimedOut("request timed out"),
            result,
        ]
        proptech_features._cached_geocode_property_address.cache_clear()
        resolved = geocode_property_address("Example Street, Bengaluru")
        assert resolved[0:2] == (12.97, 77.59)
        geocoder.return_value.geocode.side_effect = [None]
        proptech_features._cached_geocode_property_address.cache_clear()
        assert geocode_property_address("Unlisted exact address") is None
        result.raw = None
        geocoder.return_value.geocode.side_effect = [result]
        proptech_features._cached_geocode_property_address.cache_clear()
        resolved_without_address_parts = geocode_property_address(
            "Example Street without response address fields"
        )
        assert resolved_without_address_parts[3] == {}


def test_nearby_sales_require_verified_records_type_area_and_real_location():
    sales = pd.DataFrame(
        [
            {
                "property_type": "Residential Plot",
                "locality": "Whitefield",
                "sale_date": "2026-01-02",
                "land_area_sqft": 2400,
                "built_up_area_sqft": None,
                "price_inr": 9_000_000,
                "latitude": 12.9717,
                "longitude": 77.5947,
            },
            {
                "property_type": "Agricultural Land",
                "locality": "Whitefield",
                "sale_date": "2026-02-02",
                "land_area_sqft": 2400,
                "built_up_area_sqft": None,
                "price_inr": 4_000_000,
                "latitude": 12.9717,
                "longitude": 77.5947,
            },
            {
                "property_type": "Residential Plot",
                "locality": "Far area",
                "sale_date": "2026-03-02",
                "land_area_sqft": 2400,
                "built_up_area_sqft": None,
                "price_inr": 8_000_000,
                "latitude": 13.1,
                "longitude": 77.8,
            },
        ]
    )
    comps = nearby_verified_sales(
        sales,
        latitude=12.9716,
        longitude=77.5946,
        property_type="Residential Plot",
        area_sqft=2400,
        radius_m=2000,
    )

    assert len(comps) == 1
    assert comps.iloc[0]["Property Type"] == "Residential Plot"
    assert comps.iloc[0]["Verified Price (INR)"] == 9_000_000
    assert comps.iloc[0]["Distance (m)"] < 2000
    assert nearby_verified_sales(
        sales,
        latitude=None,
        longitude=None,
        property_type="Residential Plot",
        area_sqft=2400,
    ).empty


@pytest.mark.parametrize(
    "property_type,details",
    [
        ("Residential vacant plot", {"Plot area (sq.ft)": "2400"}),
        ("Apartment", {"Built-up area (sq.ft)": "1200", "Bedrooms": "2"}),
        ("Commercial building", {"Built-up area (sq.ft)": "5000"}),
    ],
)
def test_valuation_pdfs_accept_missing_optional_values_and_property_categories(
    property_type,
    details,
):
    attributes = {
        "Property type": property_type,
        **details,
        "Dimensions": None,
        "Plot value": None,
    }
    summary = generate_valuation_summary_pdf(
        property_name=property_type,
        predicted_value=None,
        lower_bound=None,
        upper_bound=None,
        attributes=attributes,
        latitude=None,
        longitude=None,
        exchange_rate=None,
        inspection_timestamp=None,
    )
    detailed = generate_valuation_pdf(
        property_name=property_type,
        predicted_value=None,
        lower_bound=None,
        upper_bound=None,
        attributes=attributes,
        area_name=None,
        latitude=None,
        longitude=None,
        feature_contributions=[],
        photos=[],
    )

    assert summary.startswith(b"%PDF")
    assert detailed.startswith(b"%PDF")


def test_client_pdf_handles_missing_confidence_comparable_dates_and_plot_area():
    pdf = generate_client_appraisal_pdf(
        property_details={
            "Property type": "Residential vacant plot",
            "Plot area (sq.ft)": 2400,
            "Built-up area (sq.ft)": None,
            "Price per sq.ft": None,
        },
        lower_bound_inr=None,
        upper_bound_inr=None,
        confidence_pct=None,
        contributions=[{"feature": "plot area", "impact_inr": None}],
        comps=[
            {
                "Locality": "Whitefield",
                "BHK": None,
                "Carpet Area (sq.ft.)": None,
                "Area Basis": "Land",
                "Sale Date": None,
                "Verified Price (INR)": None,
                "Rate (₹/sq.ft.)": None,
            }
        ],
        acquisition={"state": None, "total_inr": None},
    )

    assert pdf.startswith(b"%PDF")
