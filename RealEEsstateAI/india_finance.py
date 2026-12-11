"""Indian area conversion and buyer-configured acquisition-cost calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import math
import streamlit as st

SQFT_PER_SQM = 10.7639104167
GST_UNDER_CONSTRUCTION = 0.05


def _sync_area_mode() -> None:
    state = st.session_state
    old_mode = state.get("_finance_previous_area_mode", "Carpet Area")
    new_mode = state.get("finance_area_mode", "Carpet Area")
    loading = float(state.get("finance_loading_factor", 25))
    if old_mode == new_mode:
        return
    if old_mode == "Carpet Area":
        state["finance_super_area"] = carpet_to_super_built_up(
            float(state["finance_carpet_area"]), loading
        )
    else:
        state["finance_carpet_area"] = super_built_up_to_carpet(
            float(state["finance_super_area"]), loading
        )
    state["_finance_previous_area_mode"] = new_mode


def _sync_area_loading() -> None:
    state = st.session_state
    loading = float(state.get("finance_loading_factor", 25))
    if state.get("finance_area_mode", "Carpet Area") == "Carpet Area":
        state["finance_super_area"] = carpet_to_super_built_up(
            float(state["finance_carpet_area"]), loading
        )
    else:
        state["finance_carpet_area"] = super_built_up_to_carpet(
            float(state["finance_super_area"]), loading
        )


def _sync_from_carpet_area() -> None:
    state = st.session_state
    state["finance_super_area"] = carpet_to_super_built_up(
        float(state["finance_carpet_area"]),
        float(state.get("finance_loading_factor", 25)),
    )


def _sync_from_super_area() -> None:
    state = st.session_state
    state["finance_carpet_area"] = super_built_up_to_carpet(
        float(state["finance_super_area"]),
        float(state.get("finance_loading_factor", 25)),
    )


@dataclass(frozen=True)
class AcquisitionCost:
    base_price_inr: float
    stamp_duty_rate: float
    stamp_duty_inr: float
    registration_rate: float
    registration_inr: float
    gst_rate: float
    gst_inr: float
    total_inr: float


def carpet_to_super_built_up(carpet_area_sqft: float, loading_pct: float) -> float:
    if not math.isfinite(carpet_area_sqft) or carpet_area_sqft <= 0:
        raise ValueError("Carpet area must be a positive finite number.")
    if not math.isfinite(loading_pct) or not 0 <= loading_pct <= 100:
        raise ValueError("Loading factor must be between 0% and 100%.")
    return carpet_area_sqft * (1 + loading_pct / 100)


def super_built_up_to_carpet(super_area_sqft: float, loading_pct: float) -> float:
    if not math.isfinite(super_area_sqft) or super_area_sqft <= 0:
        raise ValueError("Super built-up area must be a positive finite number.")
    if not math.isfinite(loading_pct) or not 0 <= loading_pct <= 100:
        raise ValueError("Loading factor must be between 0% and 100%.")
    return super_area_sqft / (1 + loading_pct / 100)


def calculate_acquisition_cost(
    base_price_inr: float,
    *,
    stamp_duty_pct: float,
    registration_pct: float,
    construction_status: str,
) -> AcquisitionCost:
    rates = (base_price_inr, stamp_duty_pct, registration_pct)
    if not all(math.isfinite(value) for value in rates):
        raise ValueError("Price and fee rates must be finite numbers.")
    if base_price_inr <= 0 or not 0 <= stamp_duty_pct <= 25 or not 0 <= registration_pct <= 10:
        raise ValueError("Price or fee rates are outside supported limits.")
    if construction_status not in {"Ready-to-Move", "Under Construction"}:
        raise ValueError("Select a supported construction status.")
    gst_rate = GST_UNDER_CONSTRUCTION if construction_status == "Under Construction" else 0.0
    stamp = base_price_inr * stamp_duty_pct / 100
    registration = base_price_inr * registration_pct / 100
    gst = base_price_inr * gst_rate
    return AcquisitionCost(
        base_price_inr=base_price_inr,
        stamp_duty_rate=stamp_duty_pct,
        stamp_duty_inr=stamp,
        registration_rate=registration_pct,
        registration_inr=registration,
        gst_rate=gst_rate,
        gst_inr=gst,
        total_inr=base_price_inr + stamp + registration + gst,
    )


def circle_rate_comparison(estimate_inr: float, area_sqft: float, circle_rate_per_sqft: float) -> float:
    if min(estimate_inr, area_sqft, circle_rate_per_sqft) <= 0:
        raise ValueError("Estimate, area, and circle rate must all be positive.")
    implied_rate = estimate_inr / area_sqft
    return (implied_rate / circle_rate_per_sqft - 1) * 100


def render_acquisition_calculator(
    base_price_inr: float,
    area_sqft: float,
    *,
    carpet_area_sqft: float | None = None,
    context_id: str | None = None,
) -> dict[str, Any] | None:
    """Render an estimate calculator; users must confirm locally applicable rates."""
    from proptech_features import format_indian_rupees

    with st.expander("Total Acquisition Cost & Area Converter", expanded=False):
        area_context = context_id or f"{base_price_inr}:{area_sqft}:{carpet_area_sqft}"
        if st.session_state.get("_finance_area_context") != area_context:
            if carpet_area_sqft is not None and carpet_area_sqft > 0:
                initial_carpet = float(carpet_area_sqft)
                initial_super = carpet_to_super_built_up(initial_carpet, 25)
            else:
                initial_super = float(max(1, area_sqft))
                initial_carpet = super_built_up_to_carpet(initial_super, 25)
            st.session_state["finance_carpet_area"] = initial_carpet
            st.session_state["finance_super_area"] = initial_super
            st.session_state["_finance_previous_area_mode"] = "Carpet Area"
            st.session_state["finance_area_mode"] = "Carpet Area"
            st.session_state["_finance_area_context"] = area_context
        st.caption(
            "Fee schedules vary by state, property value, buyer category, and policy date. "
            "Enter and confirm rates against current official guidance; this is not legal advice."
        )
        if "_finance_previous_area_mode" not in st.session_state:
            st.session_state["_finance_previous_area_mode"] = "Carpet Area"
        area_mode = st.radio(
            "Area to convert",
            ["Carpet Area", "Super Built-up Area"],
            horizontal=True,
            key="finance_area_mode",
            on_change=_sync_area_mode,
        )
        st.slider(
            "Loading factor (%)",
            min_value=0,
            max_value=60,
            value=25,
            key="finance_loading_factor",
            on_change=_sync_area_loading,
        )
        if area_mode == "Carpet Area":
            st.number_input(
                "Carpet area (sq.ft.)",
                min_value=1.0,
                key="finance_carpet_area",
                on_change=_sync_from_carpet_area,
            )
            st.metric(
                "Super built-up area (synced)",
                f"{st.session_state['finance_super_area']:,.1f} sq.ft.",
            )
        else:
            st.number_input(
                "Super built-up area (sq.ft.)",
                min_value=1.0,
                key="finance_super_area",
                on_change=_sync_from_super_area,
            )
            st.metric(
                "Carpet area (synced)",
                f"{st.session_state['finance_carpet_area']:,.1f} sq.ft.",
            )

        state = st.selectbox(
            "State / region",
            ["Karnataka", "Maharashtra", "Delhi NCR", "Tamil Nadu", "Telangana"],
            key="finance_state",
        )
        status = st.selectbox(
            "Property status",
            ["Ready-to-Move", "Under Construction"],
            key="finance_construction_status",
        )
        fee_col, reg_col = st.columns(2)
        with fee_col:
            stamp_rate = st.number_input(
                "Stamp duty rate (%)",
                min_value=0.0,
                max_value=25.0,
                value=0.0,
                step=0.1,
                key="finance_stamp_duty_rate",
            )
        with reg_col:
            registration_rate = st.number_input(
                "Registration fee rate (%)",
                min_value=0.0,
                max_value=10.0,
                value=0.0,
                step=0.1,
                key="finance_registration_rate",
            )
        rates_confirmed = st.checkbox(
            f"I confirmed the {state} rates against current official sources",
            key="finance_rates_confirmed",
        )
        circle_rate = st.number_input(
            "Optional guidance / circle rate (₹/sq.ft.; 0 if unknown)",
            min_value=0.0,
            value=0.0,
            key="finance_circle_rate",
        )
        if not rates_confirmed:
            st.info("Enter the applicable fee rates and confirm them to calculate a landing cost.")
            return None
        cost = calculate_acquisition_cost(
            base_price_inr,
            stamp_duty_pct=stamp_rate,
            registration_pct=registration_rate,
            construction_status=status,
        )
        rows = [
            ("Base property estimate", cost.base_price_inr),
            (f"Stamp duty ({stamp_rate:.2f}%)", cost.stamp_duty_inr),
            (f"Registration ({registration_rate:.2f}%)", cost.registration_inr),
            (f"GST ({cost.gst_rate:.0%})", cost.gst_inr),
            ("All-inclusive landing cost", cost.total_inr),
        ]
        st.dataframe(
            [{"Cost item": label, "Amount (INR)": format_indian_rupees(amount)} for label, amount in rows],
            hide_index=True,
            use_container_width=True,
        )
        if circle_rate > 0:
            premium = circle_rate_comparison(base_price_inr, area_sqft, circle_rate)
            st.metric(
                "Estimate vs guidance value",
                f"{base_price_inr / area_sqft:,.0f} ₹/sq.ft.",
                f"{premium:+.1f}% vs ₹{circle_rate:,.0f}/sq.ft.",
            )
        return {"state": state, "status": status, **cost.__dict__}
