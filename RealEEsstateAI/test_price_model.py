"""Focused tests for verified valuation data and structured model inputs."""
from pathlib import Path

import pandas as pd
import pytest
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

import price_model
import property_dataset
from price_model import (
    TrainingDataError,
    _deduplicate_transaction_records,
    _prepare_training_data,
    assess_valuation_readiness,
    build_property_features,
    is_verified_recent_inr_sale,
    inspect_prediction_inputs,
    load_or_train_model,
    normalize_sale_columns,
    prepare_verified_comparable_records,
    predict_property_value,
    summarize_sale_dataset,
)


def _verified_sale_records(count):
    base_date = pd.Timestamp.now(tz="UTC")
    districts = [
        ("Bengaluru Urban", "Bengaluru"),
        ("Mysuru", "Mysuru"),
        ("Udupi", "Udupi"),
        ("Dharwad", "Dharwad"),
    ]
    return pd.DataFrame(
        [
            {
                "listing_id": f"txn-{index}",
                "price_inr": 8000000 + index * 10000,
                "currency": "INR",
                "property_type": "Apartment",
                "bhk_configuration": "2 BHK",
                "address": f"Property {index}, Test Road",
                "city": districts[index % len(districts)][1],
                "locality": f"Area {index % 4}",
                "state": "Karnataka",
                "district": districts[index % len(districts)][0],
                "taluk": f"Taluk {index % 4}",
                "pincode": f"560{index % 1000:03d}",
                "built_up_area_sqft": 900 + index,
                "carpet_area_sqft": 700 + index,
                "land_area_sqft": None,
                "bedrooms": 2,
                "bathrooms": 2,
                "property_age_years": 5,
                "floor_number": 2,
                "total_floors": 10,
                "latitude": 12.90 + index / 10000,
                "longitude": 77.50 + index / 10000,
                "sale_date": (
                    base_date - pd.Timedelta(days=60 + (index * 17 % 40))
                ).date(),
                "source": "verified registry",
                "verification_reference": f"registry-{index}",
                "verified_sale": True,
            }
            for index in range(count)
        ]
    )


def _mixed_property_category_sales(count):
    data = _verified_sale_records(count)
    for index in range(0, count, 5):
        data.loc[index, "property_type"] = "Residential Plot"
        data.loc[index, "built_up_area_sqft"] = 0
        data.loc[index, "carpet_area_sqft"] = 0
        data.loc[index, "land_area_sqft"] = 3000 + index * 10
        data.loc[index, "bedrooms"] = 0
        data.loc[index, "bathrooms"] = 0
        data.loc[index, "bhk_configuration"] = None
    return data


def test_empty_training_csv_never_falls_back_to_a_shipped_model():
    data = pd.DataFrame(columns=property_dataset.CSV_COLUMNS)

    with pytest.raises(TrainingDataError, match="No verified property sale records"):
        load_or_train_model(data)


def test_currency_is_not_guessed_from_a_legacy_price_column():
    data = pd.DataFrame(
        {
            "listing_id": ["txn-1"],
            "price": [12000000],
            "sale_date": ["2026-01-01"],
            "source": ["registry"],
            "verification_reference": ["redacted-registry-ref-1"],
            "verified_sale": [True],
            "built_up_area_sqft": [1200],
            "city": ["Bengaluru"],
            "property_type": ["Apartment"],
        }
    )

    with pytest.raises(TrainingDataError, match="Currency is never inferred"):
        _prepare_training_data(data)


def test_non_inr_records_are_rejected():
    data = pd.DataFrame(
        {
            "listing_id": ["txn-1"],
            "price": [250000],
            "currency": ["USD"],
            "sale_date": ["2026-01-01"],
            "source": ["unverified listing"],
            "verification_reference": ["ref-1"],
            "verified_sale": [False],
            "built_up_area_sqft": [1200],
            "city": ["Bengaluru"],
            "property_type": ["Apartment"],
        }
    )

    with pytest.raises(TrainingDataError, match="Only 0 valid INR property records"):
        _prepare_training_data(data)


def test_sale_normalization_converts_square_meters_and_canonicalizes_categories():
    source = pd.DataFrame(
        [
            {
                "listing_id": "txn-sqm",
                "property_type": " flat ",
                "address": "  10   Registry Road ",
                "locality": " Whitefield  ",
                "city": "Bangalore",
                "state": " Karnataka ",
                "pincode": "560001",
                "built_up_area_sqft": "100",
                "carpet_area_sqft": "75",
                "area_unit": "sqm",
                "price_inr": "10000000",
                "currency": "INR",
                "sale_date": "2026-01-01",
                "source": "registry",
                "verification_reference": "registry-1",
                "verified_sale": True,
            }
        ]
    )

    normalized = normalize_sale_columns(source)

    assert normalized.loc[0, "built_up_area_sqft"] == pytest.approx(
        1076.39104167
    )
    assert normalized.loc[0, "carpet_area_sqft"] == pytest.approx(
        807.293280, rel=1e-6
    )
    assert normalized.loc[0, "area_unit"] == "sqft"
    assert normalized.loc[0, "property_type"] == "Apartment"
    assert normalized.loc[0, "city"] == "Bengaluru"
    assert normalized.loc[0, "address"] == "10 Registry Road"


def test_location_and_property_aliases_are_canonicalized():
    normalized = normalize_sale_columns(
        pd.DataFrame(
            [
                {
                    "District Name": "Bangalore Urban",
                    "Taluka": "Anekal",
                    "Plot Area Sqft": "2400",
                    "Property Condition": "Renovated",
                    "Furnishing Status": "Semi-furnished",
                    "Car Parking": "2",
                }
            ]
        )
    )

    assert normalized.loc[0, "district"] == "Bengaluru Urban"
    assert normalized.loc[0, "taluk"] == "Anekal"
    assert normalized.loc[0, "land_area_sqft"] == 2400
    assert normalized.loc[0, "condition"] == "Renovated"
    assert normalized.loc[0, "furnishing"] == "Semi-furnished"
    assert normalized.loc[0, "parking_spaces"] == 2
    assert len(price_model.KARNATAKA_DISTRICT_NAMES) == 31


def test_land_sales_use_land_area_without_inventing_building_area():
    record = _verified_sale_records(1).iloc[0].to_dict()
    record.update(
        {
            "property_type": "Agricultural Land",
            "built_up_area_sqft": None,
            "carpet_area_sqft": None,
            "land_area_sqft": 2400,
            "bedrooms": None,
            "bhk_configuration": None,
        }
    )

    validated = price_model.validate_sale_records(pd.DataFrame([record]))
    features, _, _ = _prepare_training_data(
        pd.DataFrame([record]),
        enforce_minimum=False,
    )

    assert validated.loc[0, "_validation_status"] == "valid"
    assert features.loc[0, "land_area_sqft"] == 2400
    assert features.loc[0, "valuation_area_sqft"] == 2400
    assert features.loc[0, "area_basis"] == "land"


@pytest.mark.parametrize(
    "property_type",
    [
        "Vacant Land",
        "Open Plot",
        "Undeveloped Plot",
        "Residential Plot",
        "Agricultural Land",
    ],
)
def test_vacant_land_feature_input_needs_plot_area_not_built_up_area(property_type):
    features = build_property_features(
        {
            "property_type": property_type,
            "built_up_area_sqft": None,
            "land_area_sqft": 2400,
            "city": "Bengaluru",
            "locality": "Whitefield",
        }
    )

    assert pd.isna(features.loc[0, "built_up_area_sqft"])
    assert features.loc[0, "valuation_area_sqft"] == 2400
    assert features.loc[0, "area_basis"] == "land"


@pytest.mark.parametrize("plot_area", [None, 0])
def test_vacant_land_rejects_missing_or_zero_plot_area(plot_area):
    with pytest.raises(ValueError, match="Land area must be a positive number"):
        build_property_features(
            {
                "property_type": "Open Plot",
                "built_up_area_sqft": None,
                "land_area_sqft": plot_area,
                "city": "Bengaluru",
                "locality": "Whitefield",
            }
        )


@pytest.mark.parametrize(
    ("property_type", "built_up_area", "land_area"),
    [
        ("Independent House", 1800, 3600),
        ("Apartment", 1200, None),
    ],
)
def test_building_feature_input_uses_built_up_area(
    property_type, built_up_area, land_area
):
    features = build_property_features(
        {
            "property_type": property_type,
            "built_up_area_sqft": built_up_area,
            "land_area_sqft": land_area,
            "city": "Bengaluru",
            "locality": "Whitefield",
        }
    )

    assert features.loc[0, "valuation_area_sqft"] == built_up_area
    assert features.loc[0, "area_basis"] == "built_up"


@pytest.mark.parametrize("property_type", ["Vacant Land", "Open Plot", "Agricultural Land"])
def test_land_sale_validation_accepts_plot_area_without_built_up_area(property_type):
    record = _verified_sale_records(1).iloc[0].to_dict()
    record.update(
        {
            "property_type": property_type,
            "built_up_area_sqft": None,
            "carpet_area_sqft": None,
            "land_area_sqft": 2400,
            "bedrooms": None,
            "bhk_configuration": None,
        }
    )

    validated = price_model.validate_sale_records(pd.DataFrame([record]))

    assert validated.loc[0, "_validation_status"] == "valid"


def test_building_sale_validation_accepts_plot_area_with_built_up_area():
    record = _verified_sale_records(1).iloc[0].to_dict()
    record["built_up_area_sqft"] = 1800
    record["land_area_sqft"] = 3600

    validated = price_model.validate_sale_records(pd.DataFrame([record]))

    assert validated.loc[0, "_validation_status"] == "valid"


def test_unsupported_area_unit_is_invalid_not_guessed():
    data = _verified_sale_records(1)
    data["area_unit"] = "kanal"

    validated = price_model.validate_sale_records(data)

    assert validated.loc[0, "_validation_status"] == "invalid"
    assert "Unsupported area unit" in validated.loc[0, "_rejection_reason"]


def test_sale_price_per_square_foot_mismatch_is_flagged_for_manual_review():
    data = _verified_sale_records(1)
    data["price_per_sqft"] = 100

    validated = price_model.validate_sale_records(data)

    assert validated.loc[0, "_validation_status"] == "valid"
    assert "differs from sale price" in validated.loc[0, "_review_flags"]


def test_unverified_sales_are_not_used_as_training_labels():
    data = pd.DataFrame(
        {
            "listing_id": ["txn-1"],
            "price_inr": [250000],
            "sale_date": ["2026-01-01"],
            "source": ["unverified listing"],
            "verification_reference": ["ref-1"],
            "verified_sale": [False],
            "built_up_area_sqft": [1200],
            "city": ["Bengaluru"],
            "property_type": ["Apartment"],
        }
    )

    with pytest.raises(TrainingDataError, match="Only 0 valid INR property records"):
        _prepare_training_data(data)


def test_sale_provenance_gate_excludes_the_demo_land_dataset():
    demo_row = pd.read_csv(
        Path(__file__).with_name("sample_land_schema.csv")
    ).iloc[0].to_dict()
    demo_home_row = pd.read_csv(
        Path(__file__).with_name("sample_properties.csv")
    ).iloc[0].to_dict()
    now = pd.Timestamp("2026-07-14", tz="UTC")

    assert not is_verified_recent_inr_sale(demo_row, now=now)
    assert not is_verified_recent_inr_sale(demo_home_row, now=now)
    assert is_verified_recent_inr_sale(
        {
            "price": 12000000,
            "currency": "INR",
            "sale_date": "2025-01-01",
            "source": "verified registry",
            "verification_reference": "redacted-registry-ref-1",
            "verified_sale": True,
        },
        now=now,
    )


def test_csv_schema_preserves_property_fields_and_requires_traceable_evidence():
    columns = property_dataset.CSV_COLUMNS

    assert {
        "listing_id",
        "price_inr",
        "currency",
        "property_type",
        "city",
        "locality",
        "built_up_area_sqft",
        "carpet_area_sqft",
        "bedrooms",
        "bathrooms",
        "property_age_years",
        "floor_number",
        "total_floors",
        "latitude",
        "longitude",
        "amenities",
        "visual_quality",
        "sale_date",
        "source",
        "verified_sale",
        "verification_reference",
    }.issubset(columns)


def test_duplicate_ids_are_removed_but_exact_repeats_keep_one_copy():
    records = pd.DataFrame(
        [
            {"listing_id": "txn-exact", "price_inr": 1},
            {"listing_id": "txn-exact", "price_inr": 1},
            {"listing_id": "txn-conflict", "price_inr": 2},
            {"listing_id": "txn-conflict", "price_inr": 3},
            {"listing_id": "", "price_inr": 4},
        ]
    )

    clean, excluded_count = _deduplicate_transaction_records(records)

    assert clean["listing_id"].tolist() == ["txn-exact"]
    assert excluded_count == 4


def test_verification_reference_is_required_for_sale_provenance():
    assert not is_verified_recent_inr_sale(
        {
            "price_inr": 12000000,
            "sale_date": "2025-01-01",
            "source": "registry",
            "verified_sale": True,
        },
        now=pd.Timestamp("2026-07-14", tz="UTC"),
    )


def test_dataset_readiness_counts_empty_under_minimum_exact_and_over_minimum():
    empty = summarize_sale_dataset(pd.DataFrame(columns=["listing_id"]))
    ten = summarize_sale_dataset(_verified_sale_records(10))
    below = summarize_sale_dataset(_verified_sale_records(49))
    exact = summarize_sale_dataset(_verified_sale_records(50))
    above = summarize_sale_dataset(_verified_sale_records(100))

    assert (empty["total_records"], empty["valid_records"], empty["invalid_records"]) == (
        0,
        0,
        0,
    )
    assert not empty["ready"]
    assert ten["valid_records"] == 10
    assert ten["invalid_records"] == 0
    assert not ten["ready"]
    assert below["valid_records"] == 49
    assert below["invalid_records"] == 0
    assert not below["ready"]
    assert exact["valid_records"] == 50
    assert exact["ready"]
    assert above["valid_records"] == 100
    assert above["ready"]


def test_duplicate_and_invalid_records_do_not_count_toward_minimum():
    valid_records = _verified_sale_records(49)
    duplicate = valid_records.iloc[[0]]
    invalid = valid_records.iloc[[1]].copy()
    invalid.loc[:, "verified_sale"] = False
    invalid.loc[:, "listing_id"] = "txn-unverified"
    records = pd.concat([valid_records, duplicate, invalid], ignore_index=True)

    summary = summarize_sale_dataset(records)

    assert summary["total_records"] == 51
    assert summary["valid_records"] == 49
    assert summary["invalid_records"] == 0
    assert summary["duplicate_records"] == 1
    assert summary["unverified_records"] == 1
    assert not summary["ready"]


def test_exactly_50_valid_records_can_train_and_persist_model(tmp_path):
    data = _mixed_property_category_sales(50)
    model_path = tmp_path / "verified-model.joblib"

    assert not model_path.exists()
    bundle = load_or_train_model(
        data,
        model_path=model_path,
    )

    assert bundle["training_rows"] == 50
    assert bundle["currency"] == "INR"
    assert bundle["model_version"] == "production-v5"
    assert bundle["time_validation"]["method"] == "latest_transaction_dates_holdout"
    assert bundle["time_validation"]["holdout_records"] == 10
    assert bundle["geographic_validation"]["method"] == "district_grouped"
    assert bundle["mape_pct"] >= 0
    assert bundle["district_metrics"]
    assert bundle["property_type_metrics"]
    assert {"Apartment", "Residential Plot"}.issubset(
        bundle["property_type_metrics"]
    )
    assert model_path.is_file()
    readiness = assess_valuation_readiness(data, bundle)
    assert readiness["available"]
    assert readiness["valid_records"] == 50
    property_details = {
            "property_type": "Apartment",
            "state": "Karnataka",
            "district": "Bengaluru Urban",
            "taluk": "Taluk 1",
            "pincode": "560001",
            "city": "Bengaluru",
            "locality": "Area 1",
            "built_up_area_sqft": 1200,
            "carpet_area_sqft": 900,
            "bedrooms": 2,
            "bathrooms": 2,
            "property_age_years": 5,
            "floor_number": 2,
            "total_floors": 10,
            "latitude": 12.97,
            "longitude": 77.59,
            "amenities": ["Parking"],
        }
    estimate = predict_property_value(
        bundle,
        property_details,
        verified_sales=data,
    )
    assert estimate["predicted_value"] > 0
    assert estimate["lower_bound"] <= estimate["predicted_value"]
    assert estimate["upper_bound"] >= estimate["predicted_value"]
    changed_details = {**property_details, "built_up_area_sqft": 1500}
    original_input = inspect_prediction_inputs(bundle, property_details)
    changed_input = inspect_prediction_inputs(bundle, changed_details)
    assert (
        original_input["model_input"]["built_up_area_sqft"].iloc[0]
        != changed_input["model_input"]["built_up_area_sqft"].iloc[0]
    )
    assert not (
        original_input["transformed_values"] == changed_input["transformed_values"]
    ).all()
    with pytest.raises(ValueError, match="49 approved, valid"):
        predict_property_value(
            bundle,
            {
                "property_type": "Apartment",
                "city": "Bengaluru",
                "locality": "Area 1",
                "built_up_area_sqft": 1200,
            },
            verified_sales=_verified_sale_records(49),
        )


def test_compatible_model_is_loaded_without_retraining(tmp_path, monkeypatch):
    data = _verified_sale_records(50)
    model_path = tmp_path / "verified-model.joblib"
    first = load_or_train_model(data, model_path=model_path)

    def fail_if_retrained(*args, **kwargs):
        raise AssertionError("A compatible model should be reused.")

    monkeypatch.setattr(price_model, "train_model", fail_if_retrained)
    loaded = load_or_train_model(data, model_path=model_path)
    loaded_without_training = load_or_train_model(
        data,
        model_path=model_path,
        allow_training=False,
    )

    assert loaded["dataset_fingerprint"] == first["dataset_fingerprint"]
    assert loaded["model"] is not None
    assert loaded_without_training["dataset_fingerprint"] == first["dataset_fingerprint"]


def test_missing_model_is_not_trained_when_training_is_disabled(tmp_path, monkeypatch):
    model_path = tmp_path / "not-trained.joblib"

    def fail_if_trained(*args, **kwargs):
        raise AssertionError("Training must require explicit permission.")

    monkeypatch.setattr(price_model, "train_model", fail_if_trained)

    with pytest.raises(TrainingDataError, match="Train a model explicitly"):
        load_or_train_model(
            _verified_sale_records(50),
            model_path=model_path,
            allow_training=False,
        )

    assert not model_path.exists()


def test_incompatible_sklearn_model_is_retrained_from_approved_data(
    tmp_path,
    monkeypatch,
):
    data = _verified_sale_records(50)
    model_path = tmp_path / "old-version-model.joblib"
    model_path.touch()

    def incompatible_load(_path):
        raise InconsistentVersionWarning(
            estimator_name="Pipeline",
            current_sklearn_version=sklearn.__version__,
            original_sklearn_version="99.0",
        )

    monkeypatch.setattr(price_model.joblib, "load", incompatible_load)
    monkeypatch.setattr(
        price_model,
        "train_model",
        lambda source, model_path: {"retrained": True, "training_rows": len(source)},
    )

    bundle = load_or_train_model(data, model_path=model_path)

    assert bundle["retrained"]
    assert bundle["training_rows"] == 50


def test_readiness_blocks_pending_unapproved_and_demo_records():
    pending = _verified_sale_records(50)
    pending["verified_sale"] = False
    pending_readiness = assess_valuation_readiness(
        pending,
        pending_records=50,
    )
    assert not pending_readiness["available"]
    assert "50 transaction(s) await administrator review" in pending_readiness["reason"]

    approved = _verified_sale_records(50)
    demo_bundle = {
        "currency": "INR",
        "dataset_kind": "synthetic_demonstration_only",
        "training_rows": 60,
        "feature_columns": list(approved.columns),
        "feature_schema_version": price_model.MODEL_FEATURE_SCHEMA_VERSION,
        "dataset_fingerprint": "0" * 64,
        "model": None,
    }
    demo_readiness = assess_valuation_readiness(approved, demo_bundle)
    assert not demo_readiness["available"]
    assert "Synthetic demonstration models" in demo_readiness["reason"]


def test_readiness_reports_missing_model_and_pending_records():
    data = _verified_sale_records(49)

    readiness = assess_valuation_readiness(
        data,
        model_error="model file missing",
        pending_records=1,
    )

    assert not readiness["available"]
    assert not readiness["model_ready"]
    assert readiness["valid_records"] == 49
    assert "49 approved, valid recent INR sale records" in readiness["reason"]
    assert "1 transaction(s) await administrator review" in readiness["reason"]


def test_comma_formatted_inr_and_areas_are_parsed_consistently():
    records = _verified_sale_records(50)
    records["price_inr"] = records["price_inr"].map(lambda value: f"₹{value:,}")
    records["built_up_area_sqft"] = records["built_up_area_sqft"].map(
        lambda value: f"{value:,}"
    )
    records["carpet_area_sqft"] = records["carpet_area_sqft"].map(
        lambda value: f"{value:,}"
    )

    summary = summarize_sale_dataset(records)
    features, target, _ = _prepare_training_data(records)

    assert summary["valid_records"] == 50
    assert len(features) == len(target) == 50


def test_qualitative_visual_quality_is_ignored_as_an_optional_model_feature():
    records = _verified_sale_records(1)
    records["visual_quality"] = "High"

    validated = price_model.validate_sale_records(records)
    features, _, _ = _prepare_training_data(records, enforce_minimum=False)

    assert validated.loc[0, "_validation_status"] == "valid"
    assert "visual_quality" not in features


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("carpet_area_sqft", 1300, "Carpet area cannot exceed built-up area"),
        ("floor_number", 11, "Floor number cannot exceed total floors"),
        ("property_age_years", -1, "Property age is outside the valid range"),
    ],
)
def test_estimator_rejects_inconsistent_or_invalid_property_inputs(
    field,
    value,
    message,
):
    details = {
        "property_type": "Apartment",
        "city": "Bengaluru",
        "locality": "Whitefield",
        "built_up_area_sqft": 1200,
        "carpet_area_sqft": 900,
        "bedrooms": 2,
        "bathrooms": 2,
        "property_age_years": 5,
        "floor_number": 2,
        "total_floors": 10,
        "state": "Karnataka",
        "district": "Bengaluru Urban",
        "taluk": "Taluk 1",
        "pincode": "560001",
        "latitude": 12.97,
        "longitude": 77.59,
    }
    details[field] = value

    with pytest.raises(ValueError, match=message):
        build_property_features(details)


def test_estimator_rejects_non_numeric_optional_values_instead_of_ignoring_them():
    with pytest.raises(ValueError, match="Property age must be a finite number"):
        build_property_features(
            {
                "property_type": "Apartment",
                "city": "Bengaluru",
                "built_up_area_sqft": 1200,
                "property_age_years": "unknown",
            }
        )


def test_estimator_requires_explicit_complete_location_for_valuation():
    with pytest.raises(ValueError, match="state, district"):
        build_property_features(
            {
                "property_type": "Apartment",
                "city": "Bengaluru",
                "locality": "Whitefield",
                "built_up_area_sqft": 1200,
                "bedrooms": 2,
                "bathrooms": 2,
                "property_age_years": 5,
            },
            require_complete_location=True,
        )


def test_training_failure_does_not_save_a_model_or_claim_readiness(
    tmp_path,
    monkeypatch,
):
    model_path = tmp_path / "failed-model.joblib"

    def fail_training(*args, **kwargs):
        raise RuntimeError("controlled training failure")

    monkeypatch.setattr(price_model, "train_model", fail_training)

    with pytest.raises(RuntimeError, match="controlled training failure"):
        load_or_train_model(
            _verified_sale_records(50),
            model_path=model_path,
            force_retrain=True,
        )

    assert not model_path.exists()


def test_outdated_and_non_inr_records_are_excluded_from_valid_count():
    records = _verified_sale_records(50)
    records.loc[0, "sale_date"] = "2010-01-01"
    records.loc[1, "currency"] = "USD"

    summary = summarize_sale_dataset(records)

    assert summary["valid_records"] == 48
    assert summary["invalid_records"] == 1
    assert summary["outdated_records"] == 1
    assert not summary["ready"]


def test_incomplete_records_are_not_counted_as_valid():
    records = _verified_sale_records(50)
    records.loc[0, "property_type"] = ""
    records.loc[1, "built_up_area_sqft"] = 0
    records.loc[2, "verification_reference"] = ""

    summary = summarize_sale_dataset(records)

    assert summary["valid_records"] == 47
    assert summary["invalid_records"] == 3
    assert not summary["ready"]


def test_invalid_rows_report_specific_data_quality_reasons():
    records = _verified_sale_records(1)
    records.loc[0, "pincode"] = "1234"
    records.loc[0, "built_up_area_sqft"] = 0
    records.loc[0, "verification_reference"] = ""

    validated = price_model.validate_sale_records(records)

    assert validated.loc[0, "_validation_status"] == "invalid"
    reason = validated.loc[0, "_rejection_reason"]
    assert "PIN code must contain exactly six digits" in reason
    assert "Built-up area must be a positive numeric value" in reason
    assert "Missing verification evidence/reference" in reason


def test_comparables_only_include_verified_recent_inr_sales_with_valid_features():
    data = pd.DataFrame(
        [
            {
                "listing_id": "sale-1",
                "price_inr": 12000000,
                "currency": "INR",
                "sale_date": "2025-01-01",
                "source": "verified registry",
                "verification_reference": "registry-ref-1",
                "verified_sale": True,
                "property_type": "Apartment",
                "built_up_area_sqft": 1200,
                "bedrooms": 2,
                "bathrooms": 2,
                "property_age_years": 5,
                "latitude": 12.97,
                "longitude": 77.59,
                "locality": "Central",
            },
            {
                "listing_id": "sale-2",
                "price": 250000,
                "currency": "USD",
                "sale_date": "2025-01-01",
                "source": "legacy data",
                "verification_reference": "legacy-ref",
                "verified_sale": True,
                "built_up_area_sqft": 1200,
                "bedrooms": 2,
                "bathrooms": 2,
                "property_age_years": 5,
                "latitude": 12.97,
                "longitude": 77.59,
            },
        ]
    )

    comparables = prepare_verified_comparable_records(data)

    assert comparables["id"].tolist() == ["sale-1"]
    assert comparables.loc[0, "price"] == 12000000
    assert comparables.loc[0, "property_type"] == "Apartment"
    assert comparables.loc[0, "area_name"] == "Central"
    assert comparables.loc[0, "year"] == 2025


def test_comparables_exclude_records_without_complete_location_features():
    data = pd.DataFrame(
        [
            {
                "listing_id": "sale-no-coordinates",
                "price_inr": 12000000,
                "sale_date": "2025-01-01",
                "source": "verified registry",
                "verification_reference": "registry-ref-2",
                "verified_sale": True,
                "built_up_area_sqft": 1200,
                "bedrooms": 2,
                "bathrooms": 2,
                "property_age_years": 5,
            }
        ]
    )

    assert prepare_verified_comparable_records(data).empty


def test_image_features_supplement_but_do_not_replace_property_facts():
    facts = {
        "property_type": "Apartment",
        "city": "Bengaluru",
        "locality": "Whitefield",
        "built_up_area_sqft": 1500,
        "carpet_area_sqft": 1100,
        "bedrooms": 3,
        "bathrooms": 2,
        "property_age_years": 8,
        "floor_number": 4,
        "total_floors": 12,
        "latitude": 12.97,
        "longitude": 77.75,
        "amenities": ["Parking", "Lift"],
    }

    features = build_property_features(
        facts,
        visual_analysis={
            "quality_score": 63.0,
            "features": {"image_quality": 63.0},
        },
    )

    assert features.loc[0, "built_up_area_sqft"] == 1500
    assert features.loc[0, "carpet_area_sqft"] == 1100
    assert features.loc[0, "city"] == "Bengaluru"
    assert features.loc[0, "locality"] == "Whitefield"
    assert features.loc[0, "amenity_parking"] == 1
    assert features.loc[0, "amenity_lift"] == 1
    assert features.loc[0, "visual_quality"] == 63
    assert facts["built_up_area_sqft"] == 1500
    assert facts["property_type"] == "Apartment"


def test_visual_quality_is_sent_to_a_model_trained_with_that_feature(monkeypatch):
    class Preprocessor:
        def transform(self, model_input):
            return model_input.to_numpy()

    class Model:
        named_steps = {"preprocessor": Preprocessor()}

        def predict(self, model_input):
            self.received_input = model_input.copy()
            return [12_000_000]

    model = Model()
    monkeypatch.setattr(
        price_model,
        "inspect_prediction_inputs",
        lambda *_args, **_kwargs: {
            "support": {"property_type": "Apartment"},
            "warnings": [],
            "transformed_feature_names": ["built_up_area_sqft"],
        },
    )
    bundle = {
        "model": model,
        "feature_columns": ["built_up_area_sqft", "visual_quality"],
        "interval_error": 1_000_000,
        "training_rows": 50,
    }

    estimate = predict_property_value(
        bundle,
        {
            "property_type": "Apartment",
            "city": "Bengaluru",
            "locality": "Whitefield",
            "built_up_area_sqft": 1200,
        },
        visual_analysis={
            "quality_score": 78,
            "features": {"image_quality": 78},
        },
    )

    assert model.received_input.loc[0, "built_up_area_sqft"] == 1200
    assert model.received_input.loc[0, "visual_quality"] == 78
    assert estimate["predicted_value"] == 12_000_000
    assert estimate["transformed_feature_count"] == 2


@pytest.mark.parametrize(
    ("property_type", "city", "locality", "bedrooms"),
    [
        ("Apartment", "Bengaluru", "Whitefield", 3),
        ("Independent house", "Mysuru", "Vijayanagar", 4),
    ],
)
def test_distinct_structured_properties_keep_their_own_location_and_type(
    property_type,
    city,
    locality,
    bedrooms,
):
    features = build_property_features(
        {
            "property_type": property_type,
            "city": city,
            "locality": locality,
            "built_up_area_sqft": 1800,
            "bedrooms": bedrooms,
        }
    )

    expected_type = "Independent House" if property_type == "Independent house" else property_type
    assert features.loc[0, "property_type"] == expected_type
    assert features.loc[0, "city"] == city
    assert features.loc[0, "locality"] == locality
    assert features.loc[0, "bedrooms"] == bedrooms
