"""Administrator dashboard for account oversight and broker listing moderation."""

from __future__ import annotations

import hashlib
import json
from uuid import uuid4
import pandas as pd
import streamlit as st

import auth_manager
import broker_auth_manager
import broker_manager
import price_model
import property_dataset
from proptech_features import format_indian_rupees


def _render_model_input_diagnostics(
    model_bundle: dict,
    approved_sales: pd.DataFrame,
) -> None:
    st.markdown("#### Estimator input diagnostics")
    st.caption(
        "Admin-only diagnostic run. Inputs are explicit; this does not change or "
        "approve transaction records."
    )
    with st.form("admin_estimator_diagnostics"):
        first, second = st.columns(2)
        with first:
            property_type = st.selectbox(
                "Property type",
                ["Apartment", "Independent House", "Villa", "Commercial Space"],
                key="admin_diagnostic_property_type",
            )
            state = st.text_input("State", key="admin_diagnostic_state")
            district = st.text_input("District", key="admin_diagnostic_district")
            city = st.text_input("City", key="admin_diagnostic_city")
            locality = st.text_input("Locality", key="admin_diagnostic_locality")
            built_area = st.number_input(
                "Built-up area (sq.ft.)",
                min_value=0,
                value=None,
                key="admin_diagnostic_area",
            )
        with second:
            bedrooms = st.number_input(
                "Bedrooms", min_value=0, value=None, key="admin_diagnostic_bedrooms"
            )
            bathrooms = st.number_input(
                "Bathrooms",
                min_value=0.0,
                value=None,
                key="admin_diagnostic_bathrooms",
            )
            age = st.number_input(
                "Property age (years)",
                min_value=0,
                value=None,
                key="admin_diagnostic_age",
            )
            taluk = st.text_input("Taluk (optional)", key="admin_diagnostic_taluk")
            pincode = st.text_input(
                "PIN code (optional)", key="admin_diagnostic_pincode"
            )
        submitted = st.form_submit_button("Inspect estimator inputs")

    if not submitted:
        return
    details = {
        "property_type": property_type,
        "state": state,
        "district": district,
        "city": city,
        "locality": locality,
        "built_up_area_sqft": built_area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "property_age_years": age,
        "taluk": taluk,
        "pincode": pincode,
    }
    try:
        diagnosis = price_model.inspect_prediction_inputs(model_bundle, details)
        estimate = price_model.predict_property_value(
            model_bundle,
            details,
            verified_sales=approved_sales,
        )
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        st.error(f"Estimator diagnostic failed: {error}")
        return

    st.caption(
        f"Model {estimate['model_version']} · trained on "
        f"{estimate['training_rows']} approved sales · "
        f"{estimate['transformed_feature_count']} transformed inputs"
    )
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Prediction", format_indian_rupees(estimate["predicted_value"]))
    metric_b.metric("Price per sq.ft.", format_indian_rupees(estimate["price_per_sqft"]))
    metric_c.metric(
        "Comparable district support",
        str(diagnosis["support"].get("district_records", 0)),
    )
    st.markdown("**Original model features**")
    st.dataframe(diagnosis["model_input"], use_container_width=True, hide_index=True)
    st.markdown("**Transformed feature vector**")
    st.dataframe(
        pd.DataFrame(
            {
                "Feature": diagnosis["transformed_feature_names"],
                "Value": diagnosis["transformed_values"],
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    for warning in estimate["warnings"]:
        st.warning(warning)


def _render_dataset_management_tab(admin: dict) -> None:
    actor = str(admin.get("username") or admin.get("email") or "administrator")
    st.subheader("Verified property-sale dataset")
    st.caption(
        "Imports are stored in the application database. Uploaded verification "
        "claims remain pending until an administrator reviews evidence and approves "
        "each transaction. Required data includes a unique transaction ID, property "
        "type, state/city/locality, six-digit PIN, INR price, a recent transaction "
        "date, source and attached evidence. Built properties need built-up area; "
        "plots and agricultural land need land area. Carpet area and building details "
        "are retained when available. District and taluk are strongly recommended "
        "for geographic coverage; missing district is flagged for review."
    )

    try:
        dashboard = property_dataset.get_dataset_dashboard()
    except property_dataset.DatasetPersistenceError as error:
        st.error(f"Could not load the transaction dataset: {error}")
        return

    first_metrics = st.columns(4)
    first_metrics[0].metric("Submitted", dashboard["submitted_records"])
    first_metrics[1].metric("Approved", dashboard["approved_records"])
    first_metrics[2].metric("Pending review", dashboard["pending_records"])
    first_metrics[3].metric("Rejected", dashboard["rejected_records"])
    second_metrics = st.columns(5)
    second_metrics[0].metric("Valid approved sales", dashboard["valid_records"])
    second_metrics[1].metric("Duplicates", dashboard["duplicate_records"])
    second_metrics[2].metric("Outdated", dashboard["outdated_records"])
    second_metrics[3].metric(
        "Approved sales still needed",
        dashboard["remaining_records"],
    )
    second_metrics[4].metric(
        "Karnataka districts covered",
        f"{dashboard['karnataka_districts_covered']}/31",
    )

    progress = min(
        dashboard["valid_records"] / dashboard["required_records"],
        1.0,
    )
    st.progress(
        progress,
        text=(
            f"Dataset readiness: {dashboard['valid_records']}/"
            f"{dashboard['required_records']} valid, verified sales"
        ),
    )
    if dashboard["ready"]:
        st.success(
            "The approved dataset meets the 50-sale minimum. Checking production "
            "model compatibility and holdout performance."
        )
    else:
        st.info(
            f"{dashboard['required_records'] - dashboard['valid_records']} more "
            "valid, recent, verified INR sale records are required. Pending, "
            "rejected, duplicate, or outdated rows do not count."
        )

    model_bundle = None
    model_error = None
    diagnostic_sales = None
    diagnostics_enabled = False
    if dashboard["ready"]:
        try:
            diagnostic_sales = property_dataset.get_verified_sales_dataframe()
            model_bundle = price_model.load_or_train_model(
                diagnostic_sales,
                model_path=price_model.MODEL_PATH,
                allow_training=False,
            )
        except price_model.TrainingDataError as error:
            model_error = str(error)
            st.info(
                "No trained valuation model is available. Training will remain "
                "off until an administrator explicitly starts it."
            )
        except (
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            EOFError,
            ImportError,
        ) as error:
            model_error = str(error)
            st.warning(
                "The dataset meets the record minimum, but valuation remains "
                f"disabled because model training/loading failed: {model_error}"
            )
        else:
            readiness = price_model.assess_valuation_readiness(
                diagnostic_sales,
                model_bundle,
            )
            if readiness["available"]:
                diagnostics_enabled = True
                st.success(
                    f"Valuation activation: ACTIVE · {model_bundle['model_name']} "
                    f"trained on {model_bundle['training_rows']} approved transactions."
                )
                metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                metric_col1.metric(
                    "Latest-date holdout MAE",
                    format_indian_rupees(model_bundle["mae"]),
                )
                metric_col2.metric(
                    "Latest-date holdout RMSE",
                    format_indian_rupees(model_bundle["rmse"]),
                )
                metric_col3.metric(
                    "Holdout MAPE",
                    f"{model_bundle['mape_pct']:.1f}%",
                )
                r2 = model_bundle.get("r2")
                metric_col4.metric(
                    "Holdout R²",
                    f"{r2:.3f}" if isinstance(r2, (int, float)) else "N/A",
                )
                st.caption(
                    f"Model {model_bundle.get('model_version', 'unknown')} · "
                    f"{model_bundle['model_name']} · "
                    f"trained {model_bundle.get('trained_at', 'timestamp unavailable')} · "
                    f"geographic evaluation: "
                    f"{model_bundle.get('geographic_validation', {}).get('method', 'unavailable')} · "
                    f"time holdout cutoff: "
                    f"{model_bundle.get('time_validation', {}).get('cutoff_date', 'unavailable')}."
                )
                comparisons = model_bundle.get("comparisons", {})
                if comparisons:
                    st.markdown(
                        "##### Candidate model comparison "
                        f"({model_bundle.get('geographic_validation', {}).get('method', 'validation')} CV)"
                    )
                    st.dataframe(
                        pd.DataFrame.from_dict(comparisons, orient="index")
                        .rename_axis("Model")
                        .reset_index(),
                        use_container_width=True,
                        hide_index=True,
                    )
                district_metrics = model_bundle.get("district_metrics", {})
                category_metrics = model_bundle.get("property_type_metrics", {})
                if district_metrics:
                    st.markdown("##### Latest-date holdout by district")
                    st.dataframe(
                        pd.DataFrame.from_dict(district_metrics, orient="index")
                        .rename_axis("District")
                        .reset_index(),
                        use_container_width=True,
                        hide_index=True,
                    )
                if category_metrics:
                    st.markdown("##### Latest-date holdout by property category")
                    st.dataframe(
                        pd.DataFrame.from_dict(category_metrics, orient="index")
                        .rename_axis("Property type")
                        .reset_index(),
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.warning(
                    "Valuation activation: INACTIVE · "
                    f"{readiness['reason']}"
                )
    else:
        st.info(
            "Valuation activation: INACTIVE · approved, valid recent INR sales "
            f"needed: {dashboard['remaining_records']}."
        )

    if diagnostics_enabled and model_bundle is not None and diagnostic_sales is not None:
        _render_model_input_diagnostics(model_bundle, diagnostic_sales)
    else:
        st.info(
            "Estimator input diagnostics are unavailable until the verified dataset "
            "and compatible production model both pass readiness checks."
        )

    status_metrics = st.columns(5)
    status_metrics[0].metric(
        "Model Status",
        "Trained" if diagnostics_enabled else "Not Trained",
    )
    status_metrics[1].metric(
        "Dataset Status",
        "Selected" if dashboard["ready"] else "No Dataset Selected",
    )
    status_metrics[2].metric(
        "Training Status",
        "Complete" if diagnostics_enabled else "Waiting",
    )
    status_metrics[3].metric("Model Accuracy", "N/A")
    status_metrics[4].metric(
        "Prediction Status",
        "Available" if diagnostics_enabled else "Model Not Available",
    )

    st.markdown("#### Approved-record district coverage")
    district_coverage = dashboard["district_coverage"]
    if district_coverage or dashboard["karnataka_district_coverage"]:
        coverage = pd.DataFrame(
            [
                {"District": district, "Approved valid sales": count}
                for district, count in dashboard["karnataka_district_coverage"].items()
            ]
            + [
                {"District": district, "Approved valid sales": count}
                for district, count in sorted(district_coverage.items())
                if district not in dashboard["karnataka_district_coverage"]
            ]
        )
        st.dataframe(coverage, use_container_width=True, hide_index=True)
    else:
        st.info("No approved valid sales are available for district coverage yet.")

    st.markdown("#### Dataset field completeness")
    missing_counts = dashboard["missing_field_counts"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Field": field.replace("_", " ").title(),
                    "Missing across submitted records": count,
                }
                for field, count in missing_counts.items()
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("#### Upload and validate CSV transactions")
    uploaded_files = st.file_uploader(
        "Upload properties.csv or additional transaction CSV files",
        type=["csv"],
        accept_multiple_files=True,
        key="dataset_upload_files",
        help=(
            "Records should include district/taluk, property category and the matching "
            "built-up or land area, INR price, recent sale date, source, and evidence."
        ),
    )
    current_fingerprint = tuple(
        (
            file.name,
            hashlib.sha256(file.getvalue()).hexdigest(),
        )
        for file in uploaded_files
    )
    if st.session_state.get("dataset_preview_fingerprint") != current_fingerprint:
        st.session_state.pop("dataset_import_preview", None)
        st.session_state.pop("dataset_import_preview_nonce", None)
        st.session_state["dataset_preview_fingerprint"] = current_fingerprint

    if st.button(
        "Preview uploaded records",
        disabled=not uploaded_files,
        key="dataset_preview_button",
    ):
        try:
            st.session_state["dataset_import_preview"] = (
                property_dataset.preview_csv_uploads(uploaded_files)
            )
            st.session_state["dataset_import_preview_nonce"] = uuid4().hex
        except (ValueError, property_dataset.DatasetPersistenceError) as error:
            st.error(f"Could not preview the uploaded data: {error}")

    preview_result = st.session_state.get("dataset_import_preview")
    if preview_result is not None:
        preview_summary = preview_result["summary"]
        st.markdown("##### Import preview")
        preview_metrics = st.columns(4)
        preview_metrics[0].metric("Uploaded rows", preview_summary["total_records"])
        preview_metrics[1].metric("Pending review", preview_summary["pending_records"])
        preview_metrics[2].metric("Rejected", preview_summary["rejected_records"])
        preview_metrics[3].metric("Duplicates", preview_summary["duplicate_records"])
        for file_error in preview_summary["file_errors"]:
            st.warning(file_error)
        if not preview_result["records"].empty:
            visible_columns = [
                column
                for column in (
                    "_source_filename",
                    "_source_row",
                    "listing_id",
                    "property_type",
                    "bhk_configuration",
                    "locality",
                    "city",
                    "state",
                    "district",
                    "taluk",
                    "pincode",
                    "built_up_area_sqft",
                    "carpet_area_sqft",
                    "land_area_sqft",
                    "construction_quality",
                    "condition",
                    "furnishing",
                    "parking_spaces",
                    "price_inr",
                    "currency",
                    "sale_date",
                    "source",
                    "verification_reference",
                    "_review_flags",
                    "_import_status",
                    "_import_reason",
                )
                if column in preview_result["records"].columns
            ]
            st.dataframe(
                preview_result["records"][visible_columns],
                use_container_width=True,
                hide_index=True,
            )
        st.caption(
            "A CSV's `verified_sale` value is treated only as a claim. Even rows "
            "marked verified in the file are imported into the pending queue."
        )
        preview_nonce = st.session_state.get("dataset_import_preview_nonce")
        import_confirmed = st.checkbox(
            "I reviewed this preview and confirm permanent import to the admin review queue.",
            key=f"dataset_import_confirmation_{preview_nonce}",
        )
        if st.button(
            "Confirm and save import",
            type="primary",
            disabled=not import_confirmed or not uploaded_files,
            key="dataset_import_confirm_button",
        ):
            try:
                result = property_dataset.import_csv_uploads(
                    uploaded_files,
                    actor=actor,
                )
                st.session_state.pop("dataset_import_preview", None)
                st.session_state.pop("dataset_import_preview_nonce", None)
                st.success(
                    f"Import {result['import_id']} saved: "
                    f"{result['pending_records']} pending, "
                    f"{result['rejected_records']} rejected, "
                    f"{result['duplicate_records']} duplicate."
                )
                st.rerun()
            except (
                ValueError,
                property_dataset.DatasetPersistenceError,
            ) as error:
                st.error(f"Import was not completed: {error}")

    st.markdown("#### Pending verification")
    pending = property_dataset.get_dataset_records("pending_verification")
    if pending.empty:
        st.info("There are no transactions waiting for verification.")
    else:
        pending_options = {
            (
                f"{row.get('transaction_id') or 'Missing ID'} · "
                f"{row.get('locality') or row.get('city') or 'Location not provided'} · "
                f"{row.get('source_filename')} row {row.get('source_row')} · "
                f"{row.get('record_id')[:8]}"
            ): row
            for _, row in pending.iterrows()
        }
        selected_label = st.selectbox(
            "Select a transaction to review",
            list(pending_options),
            key="dataset_pending_selection",
        )
        selected = pending_options[selected_label]
        evidence = {
            key: selected.get(key)
            for key in (
                "transaction_id",
                "property_type",
                "bhk_configuration",
                "locality",
                "city",
                "state",
                "district",
                "taluk",
                "pincode",
                "address",
                "built_up_area_sqft",
                "carpet_area_sqft",
                "land_area_sqft",
                "construction_quality",
                "condition",
                "furnishing",
                "parking_spaces",
                "price_inr",
                "currency",
                "sale_date",
                "source",
                "verification_reference",
                "land_visual_observations",
                "land_visual_reviewed_by_admin",
                "claimed_verified_sale",
                "claimed_verification_status",
                "source_filename",
                "source_row",
                "imported_by",
                "review_flags",
            )
            if selected.get(key) not in (None, "")
        }
        st.json(evidence)
        try:
            evidence_documents = property_dataset.get_evidence_documents(
                str(selected["record_id"])
            )
        except property_dataset.DatasetPersistenceError as error:
            st.error(f"Could not load supporting documents: {error}")
            evidence_documents = pd.DataFrame()
        if not evidence_documents.empty:
            st.markdown("##### Supporting documents")
            for _, document in evidence_documents.iterrows():
                try:
                    metadata, content = property_dataset.read_evidence_document(
                        str(document["document_id"])
                    )
                except (
                    ValueError,
                    property_dataset.DatasetPersistenceError,
                ) as error:
                    st.error(
                        f"Could not retrieve {document['filename']}: {error}"
                    )
                    continue
                st.download_button(
                    f"Review {metadata['filename']}",
                    data=content,
                    file_name=metadata["filename"],
                    mime=metadata["content_type"],
                    key=f"dataset_evidence_download_{metadata['document_id']}",
                )
                st.caption(
                    f"Uploaded by {metadata['uploaded_by']} · "
                    f"{metadata['uploaded_at']} · SHA-256 {metadata['sha256']}"
                )
        else:
            st.warning(
                "No supporting file is attached yet. A reference number alone "
                "is not sufficient for approval."
            )
        evidence_uploads = st.file_uploader(
            "Attach supporting PDF or image evidence",
            type=["pdf", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key=f"dataset_evidence_upload_{selected['record_id']}",
        )
        if st.button(
            "Save supporting evidence",
            disabled=not evidence_uploads,
            key=f"dataset_evidence_save_{selected['record_id']}",
        ):
            try:
                stored = property_dataset.attach_evidence_documents(
                    str(selected["record_id"]),
                    evidence_uploads,
                    actor=actor,
                )
                st.success(f"Saved {stored} supporting document(s).")
                st.rerun()
            except (ValueError, property_dataset.DatasetPersistenceError) as error:
                st.error(f"Could not save supporting evidence: {error}")
        st.markdown("##### Transaction-linked plot photographs")
        st.caption(
            "Photographs are stored separately from transaction documents. Each "
            "image must be reviewed as the actual property before AI analysis or "
            "image-model training can use it."
        )
        try:
            linked_photos = property_dataset.get_land_transaction_photos(
                str(selected["record_id"])
            )
        except property_dataset.DatasetPersistenceError as error:
            st.error(f"Could not load linked plot photos: {error}")
            linked_photos = pd.DataFrame()
        photo_uploads = st.file_uploader(
            "Upload original plot photographs (JPEG/PNG; max 5)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key=f"land_transaction_photos_{selected['record_id']}",
        )
        if st.button(
            "Save transaction-linked plot photographs",
            disabled=not photo_uploads,
            key=f"land_transaction_photos_save_{selected['record_id']}",
        ):
            try:
                count = property_dataset.attach_land_transaction_photos(
                    str(selected["record_id"]),
                    photo_uploads,
                    actor=actor,
                )
                st.success(f"Stored {count} original plot photograph(s).")
                st.rerun()
            except (ValueError, property_dataset.DatasetPersistenceError) as error:
                st.error(f"Could not store plot photographs: {error}")

        photos_ready_for_sale = True
        if not linked_photos.empty:
            for _, photo in linked_photos.iterrows():
                photo_id = str(photo["photo_id"])
                try:
                    metadata, photo_bytes = property_dataset.read_land_transaction_photo(
                        photo_id
                    )
                except (ValueError, property_dataset.DatasetPersistenceError) as error:
                    st.error(f"Could not read {photo['filename']}: {error}")
                    photos_ready_for_sale = False
                    continue
                st.image(
                    photo_bytes,
                    caption=(
                        f"{metadata['filename']} · SHA-256 {metadata['sha256']} · "
                        f"association: {metadata['association_status']}"
                    ),
                    width="stretch",
                )
                status = str(photo["association_status"])
                if status == "pending_review":
                    photos_ready_for_sale = False
                    match_confirmed = st.checkbox(
                        "I confirmed this original photograph depicts this exact "
                        "transaction/property.",
                        key=f"land_photo_match_confirmed_{photo_id}",
                    )
                    match_reason = st.text_input(
                        "Photo-to-transaction match evidence",
                        key=f"land_photo_match_reason_{photo_id}",
                        help="Record the source or identifying evidence used to verify this match.",
                    )
                    photo_approve_col, photo_reject_col = st.columns(2)
                    with photo_approve_col:
                        if st.button(
                            "Approve photo match",
                            disabled=not match_confirmed or not match_reason.strip(),
                            key=f"land_photo_match_approve_{photo_id}",
                        ):
                            try:
                                property_dataset.review_land_photo_association(
                                    photo_id,
                                    actor=actor,
                                    approve=True,
                                    reason=match_reason,
                                )
                                st.success("Photo association approved and audit-recorded.")
                                st.rerun()
                            except (ValueError, property_dataset.DatasetPersistenceError) as error:
                                st.error(f"Could not approve photo association: {error}")
                    with photo_reject_col:
                        rejection_reason = st.text_input(
                            "Reason to reject photo link",
                            key=f"land_photo_rejection_reason_{photo_id}",
                        )
                        if st.button(
                            "Reject photo match",
                            disabled=not rejection_reason.strip(),
                            key=f"land_photo_match_reject_{photo_id}",
                        ):
                            try:
                                property_dataset.review_land_photo_association(
                                    photo_id,
                                    actor=actor,
                                    approve=False,
                                    reason=rejection_reason,
                                )
                                st.success("Photo association rejected and audit-recorded.")
                                st.rerun()
                            except (ValueError, property_dataset.DatasetPersistenceError) as error:
                                st.error(f"Could not reject photo association: {error}")
                elif status == "approved":
                    if photo["analysis_ready"]:
                        analysis = photo["analysis"]
                        st.success(
                            f"Structured AI analysis stored · "
                            f"{analysis.get('model_id') or 'model ID unavailable'}"
                        )
                        st.json(analysis)
                    else:
                        photos_ready_for_sale = False
                        allow_vision_upload = st.checkbox(
                            "I authorize sending this transaction photograph to the "
                            "configured vision API for structured analysis.",
                            key=f"land_photo_vision_consent_{photo_id}",
                        )
                        if st.button(
                            "Run and store AI image analysis",
                            disabled=not allow_vision_upload,
                            key=f"land_photo_analyze_{photo_id}",
                        ):
                            try:
                                property_dataset.analyze_linked_land_photo(
                                    photo_id,
                                    actor=actor,
                                )
                                st.success("Structured image analysis was stored.")
                                st.rerun()
                            except (ValueError, property_dataset.DatasetPersistenceError) as error:
                                st.error(f"Image analysis did not complete: {error}")
                        if photo["analysis_error"]:
                            st.warning(str(photo["analysis_error"]))
        if selected.get("rejection_reason"):
            st.info(f"Review status: {selected['rejection_reason']}")
        reviewed = st.checkbox(
            "I reviewed the transaction evidence and confirm it supports a completed sale.",
            key=f"dataset_evidence_reviewed_{selected['record_id']}",
        )
        approve_col, reject_col = st.columns(2)
        with approve_col:
            if st.button(
                "Approve verified transaction",
                type="primary",
                disabled=(
                    not reviewed
                    or evidence_documents.empty
                    or not photos_ready_for_sale
                ),
                key=f"dataset_approve_{selected['record_id']}",
            ):
                try:
                    property_dataset.approve_transaction(
                        str(selected["record_id"]),
                        actor=actor,
                    )
                    st.success(
                        "Transaction approved, audit-stamped, and included in "
                        "the readiness calculation."
                    )
                    st.rerun()
                except (ValueError, property_dataset.DatasetPersistenceError) as error:
                    st.error(f"Approval update reported: {error}")
        with reject_col:
            rejection_reason = st.text_input(
                "Rejection reason",
                key=f"dataset_rejection_reason_{selected['record_id']}",
            )
            if st.button(
                "Reject transaction",
                key=f"dataset_reject_{selected['record_id']}",
            ):
                try:
                    property_dataset.reject_transaction(
                        str(selected["record_id"]),
                        actor=actor,
                        reason=rejection_reason,
                    )
                    st.success("Transaction rejected and recorded in the audit log.")
                    st.rerun()
                except (ValueError, property_dataset.DatasetPersistenceError) as error:
                    st.error(f"Transaction was not rejected: {error}")

    st.markdown("#### Valid verified records")
    verified = property_dataset.get_dataset_records("verified")
    if verified.empty:
        st.info("No administrator-verified property sales are available yet.")
    else:
        verified_columns = [
            column
            for column in (
                "transaction_id",
                "property_type",
                "locality",
                "city",
                "state",
                "built_up_area_sqft",
                "carpet_area_sqft",
                "price_inr",
                "currency",
                "sale_date",
                "source",
                "verification_reference",
                "verified_by",
                "verified_at",
            )
            if column in verified.columns
        ]
        st.dataframe(
            verified[verified_columns],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### Rejected and outdated records")
    rejected = property_dataset.get_dataset_records("rejected")
    if rejected.empty:
        st.info("There are no rejected transactions.")
    else:
        rejected_columns = [
            column
            for column in (
                "transaction_id",
                "locality",
                "city",
                "price_inr",
                "currency",
                "sale_date",
                "source_filename",
                "source_row",
                "rejected_by",
                "rejected_at",
                "rejection_reason",
            )
            if column in rejected.columns
        ]
        st.dataframe(
            rejected[rejected_columns],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Corrected rows can be re-submitted in a CSV. Rejected originals remain "
            "in the audit trail and do not enter model training."
        )

    st.markdown("#### Duplicate records")
    duplicates = property_dataset.get_dataset_records("duplicate")
    if duplicates.empty:
        st.info("No duplicate records are waiting for cleanup.")
    else:
        duplicate_columns = [
            column
            for column in (
                "transaction_id",
                "locality",
                "city",
                "price_inr",
                "source_filename",
                "source_row",
                "rejection_reason",
            )
            if column in duplicates.columns
        ]
        st.dataframe(
            duplicates[duplicate_columns],
            use_container_width=True,
            hide_index=True,
        )
        duplicate_options = {
            (
                f"{row.get('transaction_id') or 'Missing ID'} · "
                f"{row.get('source_filename')} row {row.get('source_row')} · "
                f"{row.get('record_id')[:8]}"
            ): str(row["record_id"])
            for _, row in duplicates.iterrows()
        }
        duplicate_label = st.selectbox(
            "Select a duplicate to remove",
            list(duplicate_options),
            key="dataset_duplicate_selection",
        )
        if st.button(
            "Remove selected duplicate",
            key="dataset_remove_duplicate",
        ):
            try:
                removed = property_dataset.remove_duplicate_records(
                    [duplicate_options[duplicate_label]],
                    actor=actor,
                )
                st.success(f"Removed {removed} duplicate record(s).")
                st.rerun()
            except property_dataset.DatasetPersistenceError as error:
                st.error(f"Duplicate record was not removed: {error}")

    st.markdown("#### Import history and audit log")
    history = property_dataset.get_import_history()
    if history.empty:
        st.info("No transaction imports have been recorded.")
    else:
        history_columns = [
            column
            for column in (
                "created_at",
                "filenames",
                "total_rows",
                "pending_rows",
                "rejected_rows",
                "duplicate_rows",
                "imported_by",
                "import_errors",
            )
            if column in history.columns
        ]
        st.dataframe(history[history_columns], use_container_width=True, hide_index=True)
    audit = property_dataset.get_audit_history(limit=200)
    if not audit.empty:
        st.dataframe(
            audit[
                [
                    column
                    for column in (
                        "created_at",
                        "actor",
                        "action",
                        "transaction_id",
                        "record_id",
                        "details",
                    )
                    if column in audit.columns
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### Dataset downloads, training, and recovery")
    download_col, export_col, backup_col = st.columns(3)
    with download_col:
        st.download_button(
            "Download approved properties.csv",
            data=property_dataset.export_verified_csv(),
            file_name="properties.csv",
            mime="text/csv",
            key="dataset_download_csv",
        )
    with export_col:
        st.download_button(
            "Export cleaned verified CSV",
            data=property_dataset.export_verified_csv(),
            file_name="verified_properties_cleaned.csv",
            mime="text/csv",
            key="dataset_export_cleaned_csv",
        )
    with backup_col:
        try:
            backup = property_dataset.latest_dataset_backup()
        except property_dataset.DatasetPersistenceError as error:
            backup = None
            st.error(f"Could not locate dataset backup: {error}")
        st.download_button(
            "Download latest database backup",
            data=backup.read_bytes() if backup else b"",
            file_name=backup.name if backup else "property-sales-backup.sqlite3",
            mime="application/vnd.sqlite3",
            disabled=backup is None,
            key="dataset_download_backup",
        )
    if st.button(
        "Create recovery backup now",
        key="dataset_create_backup",
    ):
        try:
            saved_backup = property_dataset.create_dataset_backup()
            st.success(f"Database backup created: {saved_backup.name}")
            st.rerun()
        except property_dataset.DatasetPersistenceError as error:
            st.error(f"Could not create database backup: {error}")

    recovery_file = st.file_uploader(
        "Restore from a property dataset SQLite backup",
        type=["sqlite3", "db"],
        key="dataset_restore_upload",
    )
    restore_confirmed = st.checkbox(
        "I understand restoring replaces the current transaction database.",
        key="dataset_restore_confirmation",
    )
    if st.button(
        "Restore selected backup",
        disabled=recovery_file is None or not restore_confirmed,
        key="dataset_restore_button",
    ):
        try:
            property_dataset.restore_dataset_backup(
                recovery_file.getvalue(),
                actor=actor,
            )
            st.success("Dataset backup restored and properties.csv refreshed.")
            st.rerun()
        except (ValueError, property_dataset.DatasetPersistenceError) as error:
            st.error(f"Backup restore failed or is incomplete: {error}")

    st.divider()
    if dashboard["ready"]:
        if st.button(
            "Train / retrain valuation model",
            type="primary",
            key="dataset_train_model",
        ):
            try:
                bundle = price_model.load_or_train_model(
                    property_dataset.get_verified_sales_dataframe(),
                    model_path=price_model.MODEL_PATH,
                    force_retrain=True,
                )
                st.success(
                    f"{bundle['model_name']} trained on {bundle['training_rows']} "
                    "approved transactions. Holdout metrics are from this dataset."
                )
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                metric_col1.metric(
                    "Holdout MAE",
                    format_indian_rupees(bundle["mae"]),
                )
                metric_col2.metric(
                    "Holdout RMSE",
                    format_indian_rupees(bundle["rmse"]),
                )
                metric_col3.metric("Holdout R²", f"{bundle['r2']:.3f}")
                st.rerun()
            except (ValueError, OSError, RuntimeError, TypeError) as error:
                st.error(
                    "Model training failed. Valuation remains disabled until a "
                    f"successful validated model is available: {error}"
                )
    else:
        st.button(
            "Train / retrain valuation model",
            type="primary",
            disabled=True,
            key="dataset_train_model_disabled",
        )
        st.caption("Model training is disabled until 50 valid verified transactions exist.")

    st.divider()
    st.markdown("#### Image-linked land valuation model")
    st.caption(
        "Only administrator-approved land sales with a separately stored original "
        "photograph, approved photo-to-sale match, and successful structured vision "
        "analysis enter this dataset. Synthetic/demo rows are not used."
    )
    try:
        image_linked_sales = property_dataset.get_verified_sales_dataframe()
        image_linked_sales = image_linked_sales.loc[
            image_linked_sales.get(
                "land_photo_association_status",
                pd.Series(index=image_linked_sales.index, dtype=str),
            ).eq("approved")
            & image_linked_sales.get(
                "land_visual_reviewed_by_admin",
                pd.Series(index=image_linked_sales.index, dtype=bool),
            ).fillna(False).astype(bool)
        ]
        photo_count = int(
            image_linked_sales.get(
                "land_photo_ids",
                pd.Series(index=image_linked_sales.index, dtype=object),
            ).map(
                lambda value: len(json.loads(value))
                if isinstance(value, str) and value.startswith("[")
                else len(value)
                if isinstance(value, list)
                else 0
            ).sum()
        )
        current_models = property_dataset.get_visual_land_models()
    except property_dataset.DatasetPersistenceError as error:
        st.error(f"Could not load the image-linked dataset or model registry: {error}")
        image_linked_sales = pd.DataFrame()
        photo_count = 0
        current_models = pd.DataFrame()

    image_metrics = st.columns(3)
    image_metrics[0].metric("Eligible verified land transactions", len(image_linked_sales))
    image_metrics[1].metric("Reviewed linked photographs", photo_count)
    active_model_rows = (
        current_models.loc[current_models["status"].eq("approved")]
        if not current_models.empty
        else pd.DataFrame()
    )
    image_metrics[2].metric(
        "Production image model",
        "Approved" if not active_model_rows.empty else "Not activated",
    )
    if active_model_rows.empty:
        st.info(
            "Image-price adjustment remains 0% until chronological training and "
            "unseen-test criteria pass and an administrator approves a candidate."
        )
    else:
        active = active_model_rows.iloc[0]
        st.success(
            f"Production model {active['model_id']} approved by "
            f"{active['reviewed_by']} on {active['reviewed_at']}."
        )

    from land_visual_valuation import (
        MIN_CALIBRATION_RECORDS,
        calibrate_visual_adjustment_model,
    )

    if st.button(
        "Train and chronologically validate image model",
        type="primary",
        disabled=len(image_linked_sales) < MIN_CALIBRATION_RECORDS,
        key="train_visual_land_model",
    ):
        try:
            training_result = calibrate_visual_adjustment_model(image_linked_sales)
            st.session_state["visual_land_training_result"] = training_result
            if training_result.get("status") == "validated":
                model_record_id = property_dataset.save_visual_land_model_candidate(
                    training_result["model"],
                    actor=actor,
                )
                training_result["model_record_id"] = model_record_id
                st.session_state["visual_land_training_result"] = training_result
                st.success(
                    "Chronological validation passed. The candidate is pending "
                    "administrator approval; production adjustment is unchanged."
                )
                st.rerun()
            else:
                st.warning(training_result.get("reason", "Validation did not pass."))
        except (
            ValueError,
            property_dataset.DatasetPersistenceError,
            OSError,
        ) as error:
            st.error(f"Image-model training/validation failed: {error}")
    elif len(image_linked_sales) < MIN_CALIBRATION_RECORDS:
        st.caption(
            f"Training is disabled until at least {MIN_CALIBRATION_RECORDS} eligible "
            "image-linked transactions are available."
        )

    training_result = st.session_state.get("visual_land_training_result")
    if training_result:
        st.markdown("##### Latest chronological validation")
        st.caption(str(training_result.get("reason") or "No result details."))
        if training_result.get("validation"):
            st.json(training_result["validation"])

    pending_models = (
        current_models.loc[current_models["status"].eq("pending_approval")]
        if not current_models.empty
        else pd.DataFrame()
    )
    if not pending_models.empty:
        st.markdown("##### Review validated model candidates")
        candidate_options = {
            (
                f"{row['model_record_id'][:10]} · vision {row['model_id']} · "
                f"{row['test_mae_improvement_pct']:.1f}% test MAE improvement"
            ): row
            for _, row in pending_models.iterrows()
        }
        selected_candidate = st.selectbox(
            "Candidate awaiting review",
            list(candidate_options),
            key="visual_land_model_candidate",
        )
        candidate = candidate_options[selected_candidate]
        st.json(candidate["validation"])
        approval_reviewed = st.checkbox(
            "I reviewed the chronological split dates, MAE/RMSE/MAPE/bias, "
            "locality/category results, and image-data provenance.",
            key=f"visual_land_model_reviewed_{candidate['model_record_id']}",
        )
        approval_reason = st.text_input(
            "Model approval rationale",
            key=f"visual_land_model_reason_{candidate['model_record_id']}",
        )
        approve_model_col, reject_model_col = st.columns(2)
        with approve_model_col:
            if st.button(
                "Approve image model for production",
                type="primary",
                disabled=not approval_reviewed or not approval_reason.strip(),
                key=f"visual_land_model_approve_{candidate['model_record_id']}",
            ):
                try:
                    property_dataset.approve_visual_land_model(
                        str(candidate["model_record_id"]),
                        actor=actor,
                        reason=approval_reason,
                    )
                    st.success(
                        "Image model approved. It can contribute only when the "
                        "estimate has compatible, sufficiently clear vision analysis."
                    )
                    st.rerun()
                except (ValueError, property_dataset.DatasetPersistenceError) as error:
                    st.error(f"Model approval was not saved: {error}")
        with reject_model_col:
            reject_reason = st.text_input(
                "Rejection rationale",
                key=f"visual_land_model_rejection_{candidate['model_record_id']}",
            )
            if st.button(
                "Reject candidate",
                disabled=not reject_reason.strip(),
                key=f"visual_land_model_reject_{candidate['model_record_id']}",
            ):
                try:
                    property_dataset.reject_visual_land_model(
                        str(candidate["model_record_id"]),
                        actor=actor,
                        reason=reject_reason,
                    )
                    st.success("Image model candidate rejected and audit-recorded.")
                    st.rerun()
                except (ValueError, property_dataset.DatasetPersistenceError) as error:
                    st.error(f"Model rejection was not saved: {error}")


def _render_listing_details(listing: dict) -> None:
    """Show broker-submitted property, broker, photo, and AI quality details."""
    is_rental = "rent" in str(listing.get("listing_type") or "").casefold()
    price_source = (
        listing.get("monthly_rent_inr")
        if is_rental and listing.get("monthly_rent_inr") is not None
        else listing.get("price_inr")
    )
    price = pd.to_numeric(
        price_source,
        errors="coerce",
    )
    area = pd.to_numeric(listing.get("area_sqft"), errors="coerce")
    photo_quality = pd.to_numeric(
        listing.get("photo_quality_score"),
        errors="coerce",
    )
    price_per_sqft = (
        price / area
        if pd.notna(price) and pd.notna(area) and price > 0 and area > 0
        else None
    )

    price_col, area_col, rate_col, quality_col = st.columns(4)
    price_col.metric(
        "Monthly rent" if is_rental else "Asking price",
        format_indian_rupees(price) if pd.notna(price) else "Not provided",
    )
    area_col.metric(
        "Area",
        f"{area:,.0f} sq.ft." if pd.notna(area) and area > 0 else "Not provided",
    )
    rate_col.metric(
        "Price per sq.ft.",
        format_indian_rupees(price_per_sqft)
        if price_per_sqft is not None
        else "Not provided",
    )
    quality_col.metric(
        "Photo quality",
        f"{photo_quality:.1f}/100" if pd.notna(photo_quality) else "Unavailable",
    )

    amenities = listing.get("amenities", [])
    if isinstance(amenities, (list, tuple, set)):
        amenities_text = ", ".join(str(item) for item in amenities) or "Not provided"
    else:
        amenities_text = str(amenities or "Not provided")

    property_details = [
        ("Listing ID", listing.get("listing_id", "Not provided")),
        ("Title", listing.get("title", "Not provided")),
        ("Headline", listing.get("headline", "Not provided")),
        ("Property type", listing.get("property_type", "Not provided")),
        ("Purpose", listing.get("listing_type", "Not provided")),
        ("Bedrooms / bathrooms", f"{listing.get('bedrooms', 'N/A')} / {listing.get('bathrooms', 'N/A')}"),
        ("Balconies", listing.get("balconies", "Not provided")),
        ("Furnishing", listing.get("furnishing", "Not provided")),
        ("Floor", f"{listing.get('floor', 'N/A')} of {listing.get('total_floors', 'N/A')}"),
        ("Property age", listing.get("property_age", "Not provided")),
        ("Total price (INR)", listing.get("price_inr")),
        ("Monthly rent (INR)", listing.get("monthly_rent_inr")),
        ("Carpet area (sq.ft)", listing.get("carpet_area_sqft")),
        ("Built-up area (sq.ft)", listing.get("built_up_area_sqft")),
        ("Super built-up area (sq.ft)", listing.get("super_built_up_area_sqft")),
        ("Plot area (sq.ft)", listing.get("plot_area_sqft")),
        ("Facing", listing.get("facing")),
        ("Parking availability", listing.get("parking_availability")),
        ("Security deposit (INR)", listing.get("security_deposit_inr")),
        ("Maintenance charges (INR/month)", listing.get("maintenance_charges_inr")),
        ("Negotiability", listing.get("negotiability")),
        ("Amenities", amenities_text),
        ("Address", listing.get("address", "Not provided")),
        ("Locality", listing.get("locality")),
        ("Area", listing.get("area_name")),
        ("City / state / pincode", " / ".join(
            str(listing.get(field) or "Not provided")
            for field in ("city", "state", "pincode")
        )),
        ("Nearby landmarks", listing.get("nearby_landmarks")),
        ("Approval details", listing.get("approval_details")),
        ("Ownership type", listing.get("ownership_type")),
        ("Property documents status", listing.get("property_documents_status")),
        ("Additional information", listing.get("additional_information")),
        ("GPS coordinates", f"{listing.get('latitude', 'N/A')}, {listing.get('longitude', 'N/A')}"),
        ("Submitted", listing.get("created_at", "Not provided")),
    ]
    st.markdown("#### Submitted property details")
    st.dataframe(
        pd.DataFrame(
            [
                (label, str(value) if value not in (None, "") else "Not provided")
                for label, value in property_details
            ],
            columns=["Field", "Submitted value"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Broker and RERA details")
    broker_details = [
        ("Broker name", listing.get("broker_name", "Not provided")),
        ("Agency", listing.get("broker_agency", "Not provided")),
        ("Broker ID", listing.get("broker_id", "Not provided")),
        ("Phone", listing.get("broker_phone", "Not provided")),
        ("Email", listing.get("broker_email", "Not provided")),
        ("RERA ID", listing.get("rera_id", "Not provided")),
    ]
    st.dataframe(
        pd.DataFrame(
            [
                (label, str(value) if value not in (None, "") else "Not provided")
                for label, value in broker_details
            ],
            columns=["Field", "Submitted value"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Broker-submitted description")
    st.text(str(listing.get("description") or "No description provided."))

    photo_paths = listing.get("photo_files", [])
    if not isinstance(photo_paths, (list, tuple)):
        photo_paths = []
    photo_paths = [str(path) for path in photo_paths if str(path).strip()]
    primary_photo = listing.get("primary_photo")
    if primary_photo and str(primary_photo) not in photo_paths:
        photo_paths.insert(0, str(primary_photo))

    st.markdown("#### Uploaded property photos")
    if not photo_paths:
        st.info("No property photos were uploaded.")
        return

    for offset in range(0, len(photo_paths), 2):
        photo_columns = st.columns(2)
        for index, (column, photo_path) in enumerate(
            zip(photo_columns, photo_paths[offset:offset + 2]),
            start=offset,
        ):
            with column:
                photo_bytes = broker_manager.get_broker_listing_photo_bytes(
                    photo_path,
                    listing.get("listing_id", ""),
                )
                if photo_bytes:
                    st.image(
                        photo_bytes,
                        caption=f"Uploaded photo {index + 1}",
                        width="stretch",
                    )
                else:
                    st.warning(f"Uploaded photo {index + 1} could not be loaded.")


def render_admin_portal() -> None:
    """Render the authenticated admin interface."""
    from ui_styles import inject_button_visibility_css

    inject_button_visibility_css()
    admin = auth_manager.get_current_user() or {}
    if admin.get("role") != "admin":
        st.error("Administrator access is required to view this page.")
        return

    st.title("AI Estate Admin")
    st.caption(f"Signed in as {admin.get('username')} · Platform administration")

    users = auth_manager.list_registered_users()
    brokers = broker_auth_manager.list_registered_brokers()
    listings = broker_manager.get_all_broker_listings()
    pending_count = sum(
        item.get("status", "Active") == broker_manager.PENDING_REVIEW_STATUS
        for item in listings
    )

    metric_user, metric_broker, metric_listing, metric_pending = st.columns(4)
    metric_user.metric("Registered accounts", len(users))
    metric_broker.metric("Broker partners", len(brokers))
    metric_listing.metric("Property listings", len(listings))
    metric_pending.metric("Awaiting approval", pending_count)

    users_tab, brokers_tab, listings_tab, dataset_tab = st.tabs(
        [
            "User Accounts",
            "Broker Accounts",
            "Property Listings",
            "Valuation Dataset",
        ]
    )

    with users_tab:
        st.subheader("Registered user and admin accounts")
        if users:
            st.dataframe(
                pd.DataFrame(users),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No user accounts have been registered yet.")

    with brokers_tab:
        st.subheader("Broker partner directory")
        if brokers:
            st.dataframe(
                pd.DataFrame(brokers),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No broker partner accounts are registered yet.")

    with listings_tab:
        st.subheader("Review broker submissions")
        listing_filter = st.selectbox(
            "Listing review queue",
            ["Pending Review", "All", "Active", "Rejected"],
            index=0 if pending_count else 1,
            key="admin_listing_filter",
        )
        filtered_listings = (
            listings
            if listing_filter == "All"
            else [
                item for item in listings
                if item.get("status", "Active") == listing_filter
            ]
        )
        if not filtered_listings:
            if listing_filter == broker_manager.PENDING_REVIEW_STATUS:
                st.info("There are no broker submissions awaiting review.")
            else:
                st.info("There are no broker property listings in this queue.")
        else:
            listing_options = {
                f"{item.get('title', 'Untitled')} · {item.get('listing_id')}": item
                for item in filtered_listings
            }
            selected_label = st.selectbox(
                "Select a broker submission to review",
                list(listing_options),
                key="admin_listing_selection",
            )
            selected_listing = listing_options[selected_label]
            current_status = selected_listing.get("status", "Active")

            _render_listing_details(selected_listing)

            if current_status == broker_manager.PENDING_REVIEW_STATUS:
                approve_col, reject_col = st.columns(2)
                with approve_col:
                    if st.button(
                        "Approve and publish listing",
                        type="primary",
                        use_container_width=True,
                        key=f"admin_listing_approve_{selected_listing.get('listing_id')}",
                    ):
                        if broker_manager.update_broker_listing_status(
                            str(selected_listing["listing_id"]), "Active"
                        ):
                            st.success("Listing approved and published.")
                            st.rerun()
                        else:
                            st.error("The listing could not be approved. Refresh and try again.")
                with reject_col:
                    if st.button(
                        "Reject submission",
                        use_container_width=True,
                        key=f"admin_listing_reject_{selected_listing.get('listing_id')}",
                    ):
                        if broker_manager.update_broker_listing_status(
                            str(selected_listing["listing_id"]), "Rejected"
                        ):
                            st.success("Listing rejected.")
                            st.rerun()
                        else:
                            st.error("The listing could not be rejected. Refresh and try again.")
            else:
                status_options = list(broker_manager.LISTING_STATUSES)
                next_status = st.selectbox(
                    "Listing status",
                    status_options,
                    index=status_options.index(current_status)
                    if current_status in status_options
                    else status_options.index("Active"),
                    key=f"admin_listing_status_{selected_listing.get('listing_id')}",
                )
                if st.button(
                    "Save listing status",
                    type="primary",
                    use_container_width=True,
                    key=f"admin_listing_status_save_{selected_listing.get('listing_id')}",
                ):
                    if broker_manager.update_broker_listing_status(
                        str(selected_listing["listing_id"]), next_status
                    ):
                        st.success("Listing status updated.")
                        st.rerun()
                    else:
                        st.error("The listing could not be updated. Refresh and try again.")

    with dataset_tab:
        _render_dataset_management_tab(admin)

    st.divider()
    if st.button("Sign out", key="admin_logout", use_container_width=True):
        auth_manager.logout_user()
