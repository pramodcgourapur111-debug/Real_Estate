"""Isolated price-prediction pipeline for explicitly synthetic demonstrations."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, Mapping
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "property_model.pkl"
DEMO_RECORD_TYPE = "SYNTHETIC_DEMO_NOT_FOR_REAL_VALUATION"
DEMO_RECORD_TYPES = {
    DEMO_RECORD_TYPE,
    "SYNTHETIC_NOT_VERIFIED",
}
TARGET_COLUMN = "sale_price_inr"
CATEGORICAL_FEATURES = [
    "city",
    "locality",
    "property_type",
    "furnishing",
]
NUMERIC_FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "balconies",
    "floor_number",
    "total_floors",
    "property_age_years",
    "parking_spaces",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


class DemoModelError(ValueError):
    """Raised when demo data or a demo model does not meet its contract."""


def _numeric_series(
    series: pd.Series,
    column: str,
    *,
    allow_missing: bool,
) -> pd.Series:
    text = (
        series.astype("string")
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    present = text.notna() & text.ne("")
    values = pd.to_numeric(text.mask(~present), errors="coerce")
    invalid = present & values.isna()
    if invalid.any() or (
        not allow_missing and values.isna().any()
    ):
        raise DemoModelError(f"{column} must contain finite numeric values.")
    finite_values = values.dropna().to_numpy(dtype=float)
    if not np.isfinite(finite_values).all():
        raise DemoModelError(f"{column} must contain finite numeric values.")
    return values.astype(float)


def _prepare_features(data: pd.DataFrame, *, allow_missing: bool) -> pd.DataFrame:
    missing = sorted(set(FEATURE_COLUMNS).difference(data.columns))
    if missing:
        raise DemoModelError(
            "Prediction data is missing required features: "
            + ", ".join(missing)
            + "."
        )
    features = data[FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_FEATURES:
        values = features[column].astype("string").str.strip()
        values = values.mask(values.eq(""))
        if not allow_missing and values.isna().any():
            raise DemoModelError(f"{column} must be provided.")
        features[column] = values.astype(object).where(values.notna(), np.nan)

    for column in NUMERIC_FEATURES:
        features[column] = _numeric_series(
            features[column],
            column,
            allow_missing=allow_missing,
        )
    for column in (
        "bedrooms",
        "bathrooms",
        "balconies",
        "floor_number",
        "total_floors",
        "property_age_years",
        "parking_spaces",
    ):
        if features[column].dropna().lt(0).any():
            raise DemoModelError(f"{column} cannot be negative.")
    area = features["area_sqft"].dropna()
    if area.le(0).any():
        raise DemoModelError("area_sqft must be greater than zero.")
    floors = features["total_floors"]
    if floors.dropna().lt(1).any():
        raise DemoModelError("total_floors must be at least one.")
    has_floor_pair = features["floor_number"].notna() & floors.notna()
    if (
        features.loc[has_floor_pair, "floor_number"]
        .gt(floors.loc[has_floor_pair])
        .any()
    ):
        raise DemoModelError("floor_number cannot exceed total_floors.")
    return features


def prepare_demo_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate an explicitly synthetic CSV without using verification flags."""
    if data.empty:
        raise DemoModelError("The demonstration CSV contains no property rows.")

    normalized = data.copy()
    normalized.columns = [
        str(column).strip().lower() for column in normalized.columns
    ]
    required = {*FEATURE_COLUMNS, TARGET_COLUMN, "currency", "record_type"}
    missing = sorted(required.difference(normalized.columns))
    if missing:
        raise DemoModelError(
            "The demonstration CSV is missing required columns: "
            + ", ".join(missing)
            + "."
        )

    record_types = normalized["record_type"].astype(str).str.strip().str.upper()
    if not record_types.isin(DEMO_RECORD_TYPES).all():
        raise DemoModelError(
            "Demo training accepts only rows explicitly marked as synthetic "
            "and unverified."
        )
    currencies = normalized["currency"].astype(str).str.strip().str.upper()
    if not currencies.eq("INR").all():
        raise DemoModelError(
            "Every demonstration target must explicitly use currency=INR."
        )

    features = _prepare_features(normalized, allow_missing=True)
    target = _numeric_series(
        normalized[TARGET_COLUMN],
        TARGET_COLUMN,
        allow_missing=False,
    )
    if target.le(0).any():
        raise DemoModelError("sale_price_inr must be greater than zero.")

    return features, target.astype(float)


def _build_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_demo_model(
    data: pd.DataFrame,
    model_path: str | os.PathLike[str] = MODEL_PATH,
) -> dict[str, Any]:
    """Fit and atomically save a synthetic-only Random Forest pipeline."""
    features, target = prepare_demo_dataset(data)
    if len(features) < 5:
        raise DemoModelError("At least five synthetic rows are required to split and train.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )
    pipeline = _build_pipeline()
    pipeline.fit(x_train, y_train)
    predictions = np.asarray(pipeline.predict(x_test), dtype=float)
    if not np.isfinite(predictions).all():
        raise RuntimeError("The demo model produced non-finite predictions.")

    bundle = {
        "model": pipeline,
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "currency": "INR",
        "dataset_kind": "synthetic_demonstration_only",
        "scikit_learn_version": sklearn.__version__,
        "training_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "random_state": 42,
    }

    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        joblib.dump(bundle, temporary_path)
        os.replace(temporary_path, destination)
    except OSError as error:
        raise OSError(f"Could not save the demo model to {destination}: {error}") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return bundle


def load_demo_model(
    model_path: str | os.PathLike[str] = MODEL_PATH,
) -> dict[str, Any]:
    """Load only an artifact tagged as a synthetic demonstration model."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Demo model not found at {path}. Run train_model.py first."
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            bundle = joblib.load(path)
    except InconsistentVersionWarning as error:
        raise DemoModelError(
            "The demo artifact was saved with an incompatible scikit-learn "
            "version. Retrain it with `python train_model.py` before using the demo."
        ) from error
    if (
        not isinstance(bundle, dict)
        or bundle.get("dataset_kind") != "synthetic_demonstration_only"
        or bundle.get("currency") != "INR"
        or bundle.get("feature_columns") != list(FEATURE_COLUMNS)
        or not isinstance(bundle.get("model"), Pipeline)
        or (
            bundle.get("scikit_learn_version") is not None
            and bundle.get("scikit_learn_version") != sklearn.__version__
        )
    ):
        raise DemoModelError(
            "The saved model is not a compatible synthetic demonstration model."
        )
    return bundle


def predict_demo_price(
    bundle: Mapping[str, Any],
    property_details: Mapping[str, Any],
) -> float:
    """Predict an INR price for display only as a synthetic-data demo."""
    if bundle.get("dataset_kind") != "synthetic_demonstration_only":
        raise DemoModelError("A synthetic demonstration model is required.")
    row = pd.DataFrame([dict(property_details)])
    missing = sorted(set(FEATURE_COLUMNS).difference(row.columns))
    if missing:
        raise DemoModelError(
            "Prediction input is missing: " + ", ".join(missing) + "."
        )
    features = _prepare_features(row, allow_missing=False)
    prediction = float(bundle["model"].predict(features)[0])
    if not np.isfinite(prediction) or prediction <= 0:
        raise DemoModelError("The demo model returned an invalid INR price.")
    return prediction
