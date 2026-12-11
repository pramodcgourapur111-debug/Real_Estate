"""Reusable production valuation evidence components."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd
import streamlit as st

import property_dataset
from india_finance import render_acquisition_calculator
from pdf_generator import generate_client_appraisal_pdf
from proptech_features import format_indian_rupees
from valuation_evidence import render_comps_map
from xai_engine import build_local_evidence, create_waterfall_chart, explain_prediction


@st.cache_data(ttl=60, show_spinner=False)
def _approved_sales_snapshot() -> pd.DataFrame:
    return property_dataset.get_verified_sales_dataframe()


def render_valuation_evidence(
    *,
    model_bundle: Mapping[str, Any],
    property_details: Mapping[str, Any],
    valuation: Mapping[str, Any],
    property_attributes: Mapping[str, Any],
    photos: list[Mapping[str, Any]],
) -> None:
    """Render explainability, approved comps, acquisition costs, and report PDF."""
    try:
        approved_sales = _approved_sales_snapshot()
        evidence = build_local_evidence(approved_sales, property_details)
        explanation = explain_prediction(
            model_bundle,
            property_details,
            reference_baseline_inr=evidence["locality_baseline_inr"],
        )
    except (ImportError, OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
        st.warning(f"Explainability/comparable evidence is unavailable: {error}")
        return

    confidence = evidence["confidence"]
    st.markdown("#### Explainable valuation & evidence")
    confidence_col, band_col = st.columns(2)
    confidence_col.metric(
        "Local comparable evidence score",
        f"{confidence['score']:.1f}%",
        f"{confidence['local_records']} approved sales in this locality",
    )
    band_col.metric(
        "Estimated INR range",
        f"{format_indian_rupees(float(valuation['lower_bound']))} – "
        f"{format_indian_rupees(float(valuation['upper_bound']))}",
    )
    st.caption(
        "Confidence combines exact-locality comparable density and price-per-sq.ft. "
        "dispersion. This evidence score is a heuristic, not a calibrated probability. "
        "The interval is based on held-out model residuals; neither is a guarantee "
        "or certified appraisal."
    )
    st.caption(str(confidence["label"]))
    st.plotly_chart(
        create_waterfall_chart(explanation),
        use_container_width=True,
        key="valuation_xai_waterfall",
    )
    st.caption(
        f"Feature impacts are shown relative to the estimated locality median baseline "
        f"({format_indian_rupees(explanation['baseline_inr'])}); they are model attributions, not causal effects."
        if evidence["locality_baseline_inr"] is not None
        else "No exact-locality median is available; feature impacts use the model baseline."
    )

    comps = evidence["comps"]
    st.markdown("#### Approved comparable sales")
    if comps.empty:
        st.info("No approved comparable sales match this city. No sales have been fabricated.")
    else:
        visible = comps[
            [
                "Locality",
                "BHK",
                "Carpet Area (sq.ft.)",
                "Area Basis",
                "Sale Date",
                "Verified Price (INR)",
                "Rate (₹/sq.ft.)",
            ]
        ].copy()
        visible["Verified Price (INR)"] = visible["Verified Price (INR)"].map(format_indian_rupees)
        visible["Rate (₹/sq.ft.)"] = visible["Rate (₹/sq.ft.)"].map(format_indian_rupees)
        st.dataframe(visible, hide_index=True, use_container_width=True)
        render_comps_map(
            comps,
            target_latitude=property_details.get("latitude"),
            target_longitude=property_details.get("longitude"),
        )

    acquisition = render_acquisition_calculator(
        float(valuation["predicted_value"]),
        float(property_details.get("built_up_area_sqft") or 0),
        carpet_area_sqft=(
            float(property_details["carpet_area_sqft"])
            if property_details.get("carpet_area_sqft")
            else None
        ),
        context_id=":".join(
            str(property_details.get(key) or "")
            for key in (
                "city",
                "locality",
                "property_type",
                "built_up_area_sqft",
                "carpet_area_sqft",
            )
        ),
    )
    property_summary = {
        key: str(value)
        for key, value in property_attributes.items()
        if key not in {"Latitude", "Longitude", "Inspection timestamp"}
    }
    try:
        report_bytes = generate_client_appraisal_pdf(
            property_details=property_summary,
            lower_bound_inr=float(valuation["lower_bound"]),
            upper_bound_inr=float(valuation["upper_bound"]),
            confidence_pct=float(confidence["score"]),
            contributions=explanation["contributions"],
            comps=comps.to_dict(orient="records"),
            acquisition=acquisition,
            photos=list(photos),
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        st.error(f"Could not generate the client appraisal PDF: {error}")
    else:
        st.download_button(
            "Generate Client Appraisal PDF",
            data=report_bytes,
            file_name="ai-estate-client-appraisal.pdf",
            mime="application/pdf",
            key="client_appraisal_pdf",
        )
