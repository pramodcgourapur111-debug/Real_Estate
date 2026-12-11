import joblib
import pandas as pd
import pytest
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import train_model
from demo_price_model import DEMO_RECORD_TYPE


def _synthetic_rows(count=60):
    rows = []
    for index in range(count):
        area = 700 + index * 35
        rows.append(
            {
                "property_id": f"SYN-{index:04d}",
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
                "sale_date": "2026-10-01",
                "sale_price_inr": 4_000_000 + area * 10_000 + index * 25_000,
                "currency": "INR",
                "source": "synthetic_demo_generated_not_a_real_sale",
                "is_verified": False,
                "record_type": DEMO_RECORD_TYPE,
            }
        )
    return pd.DataFrame(rows)


def test_training_uses_all_synthetic_rows_and_saves_demo_pipeline(tmp_path):
    data = _synthetic_rows()
    original_flags = data["is_verified"].copy()
    output = tmp_path / "models" / "property_model.pkl"

    bundle = train_model.train_model(data, output)
    loaded = joblib.load(output)

    assert bundle["dataset_kind"] == "synthetic_demonstration_only"
    assert bundle["training_rows"] == 48
    assert bundle["test_rows"] == 12
    assert bundle["training_rows"] + bundle["test_rows"] == len(data)
    assert bundle["target_column"] == "sale_price_inr"
    assert len(bundle["feature_columns"]) == 12
    assert bundle["mae"] >= 0
    assert bundle["rmse"] >= 0
    assert isinstance(
        loaded["model"].named_steps["preprocessor"].named_transformers_[
            "numeric"
        ].named_steps["scaler"],
        StandardScaler,
    )
    assert isinstance(
        loaded["model"].named_steps["preprocessor"].named_transformers_[
            "categorical"
        ].named_steps["encoder"],
        OneHotEncoder,
    )
    pd.testing.assert_series_equal(data["is_verified"], original_flags)


def test_validation_rejects_missing_columns_without_dropping_data():
    data = _synthetic_rows()
    data = data.drop(columns=["record_type"])

    with pytest.raises(train_model.DemoModelError, match="record_type"):
        train_model.validate_dataset(data)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("record_type", None, "explicitly tagged"),
        ("currency", None, "currency=INR"),
        ("is_verified", True, "is_verified values to remain false"),
        ("sale_date", "not-a-date", "valid date"),
        ("sale_price_inr", "not-a-price", "non-numeric"),
    ],
)
def test_validation_rejects_invalid_demo_provenance_and_targets(
    column,
    value,
    message,
):
    data = _synthetic_rows(10)
    data[column] = data[column].astype(object)
    data.loc[0, column] = value

    with pytest.raises(train_model.DemoModelError, match=message):
        train_model.validate_dataset(data)


def test_validation_accepts_missing_optional_numbers_for_imputation():
    data = _synthetic_rows(10)
    data.loc[0, "property_age_years"] = None

    features, target = train_model.validate_dataset(data)

    assert len(features) == len(target) == 10
    assert pd.isna(features.loc[0, "property_age_years"])


def test_validation_accepts_synthetic_not_verified_import_marker():
    data = _synthetic_rows(10)
    data["record_type"] = "SYNTHETIC_NOT_VERIFIED"

    features, target = train_model.validate_dataset(data)

    assert len(features) == len(target) == 10


def test_cli_trains_from_explicit_csv_path_and_prints_demo_warning(
    tmp_path,
    monkeypatch,
    capsys,
):
    source = tmp_path / "properties.csv"
    output = tmp_path / "models" / "property_model.pkl"
    _synthetic_rows().to_csv(source, index=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "train_model.py",
            "--data",
            str(source),
            "--model-output",
            str(output),
        ],
    )

    assert train_model.main() == 0
    output_text = capsys.readouterr().out
    assert "DEMO ONLY" in output_text
    assert "Validated 60 synthetic rows and all 19 columns." in output_text
    assert "MAE:" in output_text
    assert "RMSE:" in output_text
    assert "R2:" in output_text
    assert output.is_file()
