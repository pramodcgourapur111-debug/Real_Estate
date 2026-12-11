"""Train the synthetic-only property-price demo model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_price_model import (
    DEMO_RECORD_TYPES,
    FEATURE_COLUMNS,
    DemoModelError,
)


PROJECT_DIR = Path(__file__).resolve().parent
CSV_PATH = PROJECT_DIR / "properties.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "property_model.pkl"
TARGET = "sale_price_inr"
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
EXPECTED_COLUMNS = {
    "property_id",
    *FEATURE_COLUMNS,
    "sale_date",
    TARGET,
    "currency",
    "source",
    "is_verified",
    "record_type",
}


def _numeric_values(
    values: pd.Series,
    column: str,
    *,
    allow_missing: bool,
) -> pd.Series:
    text = (
        values.astype("string")
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    present = text.notna() & text.ne("")
    numbers = pd.to_numeric(text.mask(~present), errors="coerce")
    invalid = present & numbers.isna()
    if invalid.any() or (not allow_missing and numbers.isna().any()):
        raise DemoModelError(f"{column} contains missing or non-numeric values.")
    if not np.isfinite(numbers.dropna().to_numpy(dtype=float)).all():
        raise DemoModelError(f"{column} must contain finite values.")
    return numbers.astype(float)


def validate_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate all CSV columns and return demo features and INR targets."""
    if data.empty:
        raise DemoModelError("properties.csv contains no records.")

    frame = data.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if frame.columns.duplicated().any():
        raise DemoModelError("CSV contains duplicate column names.")

    missing_columns = sorted(EXPECTED_COLUMNS.difference(frame.columns))
    if missing_columns:
        raise DemoModelError(
            "CSV is missing required columns: " + ", ".join(missing_columns)
        )
    extra_columns = sorted(set(frame.columns).difference(EXPECTED_COLUMNS))
    if extra_columns:
        raise DemoModelError(
            "CSV must contain the expected 19 columns only; unexpected columns: "
            + ", ".join(extra_columns)
        )

    record_types = frame["record_type"].astype("string").str.strip().str.upper()
    if record_types.isna().any() or not record_types.isin(DEMO_RECORD_TYPES).all():
        raise DemoModelError(
            "All rows must be explicitly tagged as synthetic and unverified; "
            "no records were filtered or relabeled."
        )
    verified_values = frame["is_verified"].astype("string").str.strip().str.casefold()
    if not verified_values.isin({"false", "0", "no"}).all():
        raise DemoModelError(
            "This demo script requires the supplied is_verified values to remain false."
        )
    sources = frame["source"].astype("string").str.strip().str.casefold()
    if (
        sources.isna().any()
        or sources.eq("").any()
        or not sources.str.contains("synthetic_demo", regex=False).all()
    ):
        raise DemoModelError("Every source must identify a synthetic demo record.")
    if frame["property_id"].isna().any() or frame["property_id"].astype(str).str.strip().eq("").any():
        raise DemoModelError("property_id must be provided for every row.")
    if frame["property_id"].astype(str).str.strip().duplicated().any():
        raise DemoModelError("property_id values must be unique.")

    currencies = frame["currency"].astype("string").str.strip().str.upper()
    if currencies.isna().any() or not currencies.eq("INR").all():
        raise DemoModelError("Every sale_price_inr target must use currency=INR.")
    dates = pd.to_datetime(
        frame["sale_date"],
        format="%Y-%m-%d",
        errors="coerce",
        utc=True,
    )
    if dates.isna().any():
        raise DemoModelError("sale_date must contain a valid date for every row.")

    features = frame[FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_FEATURES:
        values = features[column].astype("string").str.strip()
        values = values.mask(values.eq(""))
        features[column] = values.astype(object).where(values.notna(), np.nan)

    for column in NUMERIC_FEATURES:
        features[column] = _numeric_values(
            features[column],
            column,
            allow_missing=True,
        )
    target = _numeric_values(frame[TARGET], TARGET, allow_missing=False)

    if features["area_sqft"].isna().any() or features["area_sqft"].le(0).any():
        raise DemoModelError("area_sqft must be present and greater than zero.")
    if target.le(0).any():
        raise DemoModelError("sale_price_inr must be greater than zero.")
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
    if features["total_floors"].dropna().lt(1).any():
        raise DemoModelError("total_floors must be at least one.")
    floor_pair = features["floor_number"].notna() & features["total_floors"].notna()
    if (
        features.loc[floor_pair, "floor_number"]
        .gt(features.loc[floor_pair, "total_floors"])
        .any()
    ):
        raise DemoModelError("floor_number cannot exceed total_floors.")

    return features, target.astype(float)


def train_model(
    data: pd.DataFrame,
    model_path: str | os.PathLike[str] = MODEL_PATH,
) -> dict[str, Any]:
    """Train and save the complete preprocessing and prediction pipeline."""
    features, target = validate_dataset(data)
    if len(features) < 10:
        raise DemoModelError(
            f"At least 10 synthetic records are required; found {len(features)}."
        )

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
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
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    print(f"Validated {len(data)} synthetic rows and all 19 columns.")
    print(
        f"Training RandomForestRegressor on {len(x_train)} rows; "
        f"holding out {len(x_test)} rows..."
    )
    pipeline.fit(x_train, y_train)
    predictions = np.asarray(pipeline.predict(x_test), dtype=float)
    if not np.isfinite(predictions).all():
        raise RuntimeError("The demo model produced non-finite predictions.")

    bundle = {
        "model": pipeline,
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET,
        "currency": "INR",
        "dataset_kind": "synthetic_demonstration_only",
        "training_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "random_state": 42,
        "warning": "DEMO ONLY. Not a verified market valuation.",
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
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train the synthetic-only AI Estate property price demo."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=CSV_PATH,
        help=f"CSV path (default: {CSV_PATH})",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=MODEL_PATH,
        help=f"Model path (default: {MODEL_PATH})",
    )
    args = parser.parse_args()

    print("DEMO ONLY - synthetic data; not a verified market valuation.")
    print(f"Loading dataset: {args.data}")
    if not args.data.is_file():
        print(
            f"Training failed: CSV not found at {args.data}. "
            "Place the 19-column synthetic properties.csv beside train_model.py "
            "or pass its path with --data.",
            file=sys.stderr,
        )
        return 1

    try:
        data = pd.read_csv(args.data)
        print(f"Loaded {len(data)} rows and {len(data.columns)} columns.")
        print("CSV columns:", ", ".join(str(column) for column in data.columns))
        bundle = train_model(data, args.model_output)
    except (
        DemoModelError,
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
        TypeError,
        RuntimeError,
    ) as error:
        print(f"Training failed: {error}", file=sys.stderr)
        return 1

    print("\nDEMO ONLY - holdout metrics, not real-world valuation accuracy")
    print(f"MAE: INR {bundle['mae']:,.2f}")
    print(f"RMSE: INR {bundle['rmse']:,.2f}")
    print(f"R2: {bundle['r2']:.3f}")
    print(f"Saved complete pipeline to: {args.model_output.resolve()}")
    print("Run python predict_price.py --help for prediction input options.")
    print("Do not present demo predictions as verified market valuations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
