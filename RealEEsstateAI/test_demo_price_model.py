import pandas as pd
import pytest
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import OneHotEncoder

import demo_price_model
from demo_price_model import (
    DEMO_RECORD_TYPE,
    DemoModelError,
    load_demo_model,
    predict_demo_price,
    prepare_demo_dataset,
    train_demo_model,
)


def _synthetic_demo_rows(count=60):
    rows = []
    for index in range(count):
        area = 700 + index * 35
        rows.append(
            {
                "city": "Bengaluru",
                "locality": f"Area {index % 6}",
                "property_type": (
                    "Apartment" if index % 2 == 0 else "Independent House"
                ),
                "area_sqft": area,
                "bedrooms": 1 + index % 4,
                "bathrooms": 1 + index % 3,
                "balconies": index % 3,
                "floor_number": index % 5,
                "total_floors": 5,
                "property_age_years": index % 20,
                "furnishing": ["Unfurnished", "Semi-Furnished", "Furnished"][
                    index % 3
                ],
                "parking_spaces": index % 3,
                "sale_price_inr": 4_000_000 + area * 10_000 + index * 25_000,
                "currency": "INR",
                "record_type": DEMO_RECORD_TYPE,
                "is_verified": False,
            }
        )
    return pd.DataFrame(rows)


def test_training_saves_a_preprocessing_pipeline_and_predicts_demo_only(tmp_path):
    data = _synthetic_demo_rows()
    model_path = tmp_path / "property_model.pkl"
    original_flags = data["is_verified"].copy()

    bundle = train_demo_model(data, model_path)
    loaded = load_demo_model(model_path)
    prediction = predict_demo_price(
        loaded,
        {
            "city": "Bengaluru",
            "locality": "Area 1",
            "property_type": "Apartment",
            "area_sqft": 1200,
            "bedrooms": 2,
            "bathrooms": 2,
            "balconies": 1,
            "floor_number": 2,
            "total_floors": 10,
            "property_age_years": 5,
            "furnishing": "Semi-Furnished",
            "parking_spaces": 1,
        },
    )

    assert model_path.is_file()
    assert bundle["dataset_kind"] == "synthetic_demonstration_only"
    assert bundle["training_rows"] == 48
    assert bundle["test_rows"] == 12
    assert bundle["mae"] >= 0
    assert bundle["rmse"] >= 0
    assert isinstance(
        loaded["model"].named_steps["regressor"],
        RandomForestRegressor,
    )
    encoder = loaded["model"].named_steps["preprocessor"].named_transformers_[
        "categorical"
    ].named_steps["encoder"]
    assert isinstance(encoder, OneHotEncoder)
    assert prediction > 0
    pd.testing.assert_series_equal(data["is_verified"], original_flags)


def test_demo_training_requires_explicit_synthetic_data_marker():
    data = _synthetic_demo_rows(5)
    data["record_type"] = "SALE"

    with pytest.raises(DemoModelError, match="only rows explicitly marked"):
        prepare_demo_dataset(data)


def test_demo_training_accepts_synthetic_not_verified_marker():
    data = _synthetic_demo_rows(5)
    data["record_type"] = "SYNTHETIC_NOT_VERIFIED"

    features, target = prepare_demo_dataset(data)

    assert len(features) == len(target) == 5


def test_demo_pipeline_parses_inr_and_thousands_separators():
    data = _synthetic_demo_rows(5)
    data["sale_price_inr"] = data["sale_price_inr"].map(
        lambda value: f"₹{value:,}"
    )
    data["area_sqft"] = data["area_sqft"].map(lambda value: f"{value:,}")

    features, target = prepare_demo_dataset(data)

    assert features.iloc[0]["area_sqft"] == 700
    assert target.iloc[0] == 11_000_000


def test_demo_preprocessing_imputes_missing_numeric_and_categorical_values(tmp_path):
    data = _synthetic_demo_rows()
    data.loc[0, "property_age_years"] = None
    data.loc[1, "furnishing"] = None

    bundle = train_demo_model(data, tmp_path / "demo.pkl")

    assert bundle["training_rows"] == 48
    assert bundle["mae"] >= 0


def test_demo_training_rejects_missing_feature_and_invalid_currency():
    missing_feature = _synthetic_demo_rows(5).drop(columns=["parking_spaces"])
    with pytest.raises(DemoModelError, match="parking_spaces"):
        prepare_demo_dataset(missing_feature)

    invalid_currency = _synthetic_demo_rows(5)
    invalid_currency.loc[0, "currency"] = "USD"
    with pytest.raises(DemoModelError, match="currency=INR"):
        prepare_demo_dataset(invalid_currency)


def test_demo_prediction_validates_floor_and_required_inputs():
    bundle = {
        "dataset_kind": "synthetic_demonstration_only",
        "model": None,
    }
    details = {
        "city": "Bengaluru",
        "locality": "Area 1",
        "property_type": "Apartment",
        "area_sqft": 1200,
        "bedrooms": 2,
        "bathrooms": 2,
        "balconies": 1,
        "floor_number": 8,
        "total_floors": 5,
        "property_age_years": 5,
        "furnishing": "Furnished",
        "parking_spaces": 1,
    }

    with pytest.raises(DemoModelError, match="cannot exceed total_floors"):
        predict_demo_price(bundle, details)

    details.pop("locality")
    with pytest.raises(DemoModelError, match="locality"):
        predict_demo_price(bundle, details)


def test_demo_loader_rejects_artifacts_from_another_sklearn_version(
    tmp_path,
    monkeypatch,
):
    model_path = tmp_path / "incompatible.pkl"
    model_path.touch()

    def incompatible_load(_path):
        raise InconsistentVersionWarning(
            estimator_name="Pipeline",
            current_sklearn_version=sklearn.__version__,
            original_sklearn_version="99.0",
        )

    monkeypatch.setattr(demo_price_model.joblib, "load", incompatible_load)

    with pytest.raises(DemoModelError, match="incompatible scikit-learn version"):
        load_demo_model(model_path)
