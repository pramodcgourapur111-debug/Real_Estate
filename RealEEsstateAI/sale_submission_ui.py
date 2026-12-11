"""Authenticated UI for submitting completed sale transactions for review."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import streamlit as st

import property_dataset


PROPERTY_TYPES = (
    "Select property type",
    "Apartment / Flat",
    "Independent House",
    "Villa",
    "Residential Plot",
    "Agricultural Land",
    "Commercial Space",
    "Other",
)


def render_sale_submission_ui(user: dict[str, Any] | None) -> None:
    if not user:
        st.error("Sign in to submit a completed property sale for administrator review.")
        return

    actor = str(user.get("username") or user.get("email") or "").strip()
    if not actor:
        st.error("Your authenticated account has no submission identity.")
        return

    st.subheader("Contribute a completed property sale")
    try:
        dashboard = property_dataset.get_dataset_dashboard()
    except property_dataset.DatasetPersistenceError as error:
        st.error(f"Could not load dataset readiness: {error}")
        return

    if dashboard["ready"]:
        st.success(
            "The 50-sale data threshold is met. New submissions still require "
            "evidence review and will not be auto-approved."
        )
    else:
        st.info(
            f"{dashboard['valid_records']}/{dashboard['required_records']} "
            "approved valid sales. "
            f"{dashboard['remaining_records']} more are required; submissions "
            "remain pending until an administrator verifies them."
        )
    st.caption(
        "Submit only a genuine completed transaction. Attach at least one sale "
        "deed, registry extract, or other supporting PDF/JPEG/PNG document. "
        "Documents are stored privately in the transaction database and reviewed "
        "by an administrator."
    )

    with st.form("sale_transaction_submission_form", clear_on_submit=False):
        id_col, type_col = st.columns(2)
        with id_col:
            transaction_id = st.text_input(
                "Transaction reference / registry ID",
                help="Use a unique non-personal transaction reference.",
            )
            property_type = st.selectbox("Property type", PROPERTY_TYPES)
            sale_price = st.number_input(
                "Completed sale price (INR)",
                min_value=0,
                value=0,
                step=100_000,
                format="%d",
            )
        with type_col:
            sale_date = st.date_input(
                "Transaction date",
                value=None,
                max_value=date.today(),
                help="The transaction must be within the last five years.",
            )
            bedrooms = st.selectbox(
                "Bedrooms (leave not provided for land/commercial)",
                ["Not provided", 0, 1, 2, 3, 4, 5, 6, 7],
            )
            source = st.selectbox(
                "Transaction source",
                [
                    "Select a source",
                    "Sale deed",
                    "Land registry extract",
                    "Government record",
                    "Other verifiable source",
                ],
            )

        st.markdown("**Property location**")
        address = st.text_input("Street address / property location")
        locality_col, city_col = st.columns(2)
        with locality_col:
            locality = st.text_input("Locality")
        with city_col:
            city = st.text_input("City")
        state_col, district_col = st.columns(2)
        with state_col:
            state = st.text_input("State")
        with district_col:
            district = st.text_input(
                "District",
                help="Use the official district name; Karnataka aliases are standardized.",
            )
        taluk_col, pincode_col = st.columns(2)
        with taluk_col:
            taluk = st.text_input("Taluk / sub-district (if known)")
        with pincode_col:
            pincode = st.text_input("Six-digit PIN code", max_chars=6)

        st.markdown("**Property details (area in square feet)**")
        st.caption(
            "Built-up area is required for buildings. Plot area is required for "
            "residential plots and agricultural land; built-up area may be left blank."
        )
        area_col, carpet_col, land_col = st.columns(3)
        with area_col:
            built_up_area = st.number_input(
                "Built-up area (sq.ft.)",
                min_value=0.0,
                value=None,
                step=50.0,
                key="sale_built_up_area",
            )
        with land_col:
            land_area = st.number_input(
                "Land / plot area (sq.ft.)",
                min_value=0.0,
                value=None,
                step=50.0,
                key="sale_land_area",
                help="Required for residential plots and agricultural land.",
            )
        details_col1, details_col2, details_col3 = st.columns(3)
        with details_col1:
            construction_quality = st.selectbox(
                "Construction quality",
                ["Not provided", "Basic", "Standard", "Premium", "Luxury"],
            )
        with details_col2:
            condition = st.selectbox(
                "Property condition",
                ["Not provided", "Needs repair", "Standard", "Renovated", "New"],
            )
        with details_col3:
            furnishing = st.selectbox(
                "Furnishing",
                ["Not provided", "Unfurnished", "Semi-furnished", "Furnished"],
            )
        parking_spaces = st.number_input(
            "Parking spaces",
            min_value=0,
            value=0,
            step=1,
        )
        with carpet_col:
            carpet_area = st.number_input(
                "Carpet area (sq.ft.)",
                min_value=0.0,
                value=None,
                step=50.0,
                key="sale_carpet_area",
            )
        reference = st.text_input(
            "Document / evidence reference",
            help="A case, registry, deed, or other reference that can be checked.",
        )
        evidence_files = st.file_uploader(
            "Supporting documents (required)",
            type=["pdf", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )
        submitted = st.form_submit_button(
            "Submit for administrator verification",
            type="primary",
        )

    if submitted:
        record = {
            "listing_id": transaction_id,
            "property_type": (
                ""
                if property_type == "Select property type"
                else property_type
            ),
            "address": address,
            "locality": locality,
            "city": city,
            "state": state,
            "district": district,
            "taluk": taluk,
            "pincode": pincode,
            "built_up_area_sqft": built_up_area,
            "carpet_area_sqft": carpet_area,
            "land_area_sqft": land_area,
            "construction_quality": (
                "" if construction_quality == "Not provided" else construction_quality
            ),
            "condition": "" if condition == "Not provided" else condition,
            "furnishing": "" if furnishing == "Not provided" else furnishing,
            "parking_spaces": parking_spaces,
            "bedrooms": (
                None if bedrooms == "Not provided" else int(bedrooms)
            ),
            "bhk_configuration": (
                None
                if bedrooms == "Not provided"
                else f"{bedrooms} BHK"
            ),
            "price_inr": sale_price,
            "currency": "INR",
            "sale_date": sale_date.isoformat() if sale_date else "",
            "source": "" if source == "Select a source" else source,
            "verification_reference": reference,
            "verified_sale": False,
            "verification_status": "pending",
        }
        try:
            result = property_dataset.submit_sale_record(
                record,
                evidence_files or [],
                actor=actor,
            )
        except (ValueError, property_dataset.DatasetPersistenceError) as error:
            st.error(f"Submission was not saved: {error}")
        else:
            if result["status"] == "pending_verification":
                st.success(
                    "Sale submitted to the administrator review queue. "
                    "It is not approved and does not count toward valuation readiness yet."
                )
            elif result["status"] == "duplicate":
                st.warning(f"Submission was recorded as a duplicate: {result['reason']}")
            else:
                st.error(f"Submission was flagged and does not count: {result['reason']}")

    st.markdown("#### Your submitted transactions")
    try:
        submissions = property_dataset.get_dataset_records(submitted_by=actor)
    except property_dataset.DatasetPersistenceError as error:
        st.error(f"Could not load your submission history: {error}")
        return
    if submissions.empty:
        st.info("You have not submitted any sale records.")
        return

    status_labels = {
        "pending_verification": "Pending administrator review",
        "verified": "Approved",
        "rejected": "Rejected",
        "duplicate": "Duplicate",
    }
    submissions["review_status"] = submissions["status"].map(status_labels).fillna(
        submissions["status"]
    )
    visible_columns = [
        column
        for column in (
            "transaction_id",
            "property_type",
            "locality",
            "city",
            "price_inr",
            "currency",
            "sale_date",
            "review_status",
            "rejection_reason",
            "imported_at",
            "verified_at",
            "rejected_at",
        )
        if column in submissions.columns
    ]
    st.dataframe(
        submissions[visible_columns],
        use_container_width=True,
        hide_index=True,
    )
