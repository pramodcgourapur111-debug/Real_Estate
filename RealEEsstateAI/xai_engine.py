"""Per-property SHAP explanation and confidence-band helpers."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from price_model import build_property_features
from valuation_evidence import comparable_sales, confidence_from_comps


def explain_prediction(
    model_bundle: Mapping[str, Any],
    property_details: Mapping[str, Any],
    *,
    reference_baseline_inr: float | None = None,
) -> dict[str, Any]:
    """Explain one model output with TreeSHAP, aggregating one-hot features."""
    import shap

    pipeline = model_bundle["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    row = build_property_features(property_details).reindex(
        columns=model_bundle["feature_columns"]
    )
    transformed = preprocessor.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)
    names = preprocessor.get_feature_names_out().astype(str)
    explanation = shap.TreeExplainer(regressor)(transformed)
    values = np.asarray(explanation.values, dtype=float)
    if values.ndim == 3:
        values = values[0, :, 0]
    else:
        values = values.reshape(-1)
    base_values = np.asarray(explanation.base_values, dtype=float).reshape(-1)
    baseline = float(base_values[0])
    grouped: dict[str, float] = {}
    for name, value in zip(names, values):
        raw_name = name.split("__", 1)[-1]
        feature = raw_name.split("_", 1)[0] if raw_name.startswith(
            ("city_", "locality_", "property_type_")
        ) else raw_name
        grouped[feature] = grouped.get(feature, 0.0) + float(value)
    prediction = float(pipeline.predict(row)[0])
    reported_baseline = baseline
    if reference_baseline_inr is not None and np.isfinite(reference_baseline_inr):
        reported_baseline = float(reference_baseline_inr)
        grouped["Locality median baseline adjustment"] = baseline - reported_baseline
    difference = prediction - reported_baseline - sum(grouped.values())
    if abs(difference) > max(1.0, abs(prediction) * 1e-6):
        grouped["Unattributed model residual"] = difference
    contributions = [
        {"feature": feature, "impact_inr": impact}
        for feature, impact in sorted(
            grouped.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
    ]
    return {
        "baseline_inr": reported_baseline,
        "prediction_inr": prediction,
        "contributions": contributions,
    }


def create_waterfall_chart(explanation: Mapping[str, Any]) -> go.Figure:
    impacts = list(explanation.get("contributions", []))[:12]
    impacts.reverse()
    labels = [str(item["feature"]).replace("_", " ").title() for item in impacts]
    values = [float(item["impact_inr"]) for item in impacts]
    colors = ["#10B981" if value >= 0 else "#F87171" for value in values]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            customdata=[abs(value) for value in values],
            hovertemplate="%{y}: %{x:+,.0f} INR<extra></extra>",
        )
    )
    figure.update_layout(
        title="Property-specific SHAP impact vs. model baseline",
        xaxis_title="Impact (INR)",
        yaxis_title="",
        template="plotly_dark",
        margin=dict(l=12, r=20, t=55, b=35),
        height=max(300, len(labels) * 34),
        showlegend=False,
    )
    figure.add_vline(x=0, line_color="#94A3B8", line_width=1)
    return figure


def build_local_evidence(
    approved_sales: pd.DataFrame,
    property_details: Mapping[str, Any],
) -> dict[str, Any]:
    comps = comparable_sales(approved_sales, property_details)
    confidence = confidence_from_comps(
        comps,
        locality=str(property_details.get("locality") or ""),
        city=str(property_details.get("city") or ""),
        approved_sales=approved_sales,
    )
    area = pd.to_numeric(
        pd.Series(
            [
                property_details.get("carpet_area_sqft")
                or property_details.get("built_up_area_sqft")
                or 0
            ]
        ),
        errors="coerce",
    ).iloc[0]
    locality_baseline = (
        float(confidence["median_rate_inr_sqft"]) * float(area)
        if confidence["local_records"]
        and pd.notna(area)
        and area > 0
        and pd.notna(confidence["median_rate_inr_sqft"])
        else None
    )
    return {
        "comps": comps,
        "confidence": confidence,
        "locality_baseline_inr": locality_baseline,
    }

