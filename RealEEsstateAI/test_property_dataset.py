from pathlib import Path
from io import BytesIO
import json
from unittest.mock import patch

import pandas as pd
import pytest
from PIL import Image

import price_model
import property_dataset


def _sales(count, *, first_id=0, verified=True):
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
                "transaction_id": f"txn-{index}",
                "property_type": "Apartment",
                "bhk_configuration": "2 BHK",
                "address": f"{index} Registry Road",
                "locality": f"Locality {index % 5}",
                "city": districts[index % len(districts)][1],
                "state": "Karnataka",
                "district": districts[index % len(districts)][0],
                "taluk": f"Taluk {index % 4}",
                "pincode": "560001",
                "carpet_area_sqft": 700 + index,
                "built_up_area_sqft": 900 + index,
                "sale_price_inr": 8_000_000 + index * 10_000,
                "currency": "INR",
                "sale_date": (
                    base_date - pd.Timedelta(days=60 + (index * 17 % 40))
                ).date(),
                "source": "Land records extract",
                "verification_reference": f"registry-ref-{index}",
                "verified_sale": verified,
            }
            for index in range(first_id, first_id + count)
        ]
    )


def _paths(tmp_path: Path):
    database = tmp_path / "property_sales.sqlite3"
    csv_path = tmp_path / "properties.csv"
    csv_path.write_text(",".join(property_dataset.CSV_COLUMNS) + "\n", encoding="utf-8")
    return database, csv_path


def _upload(frame, filename="transactions.csv"):
    return filename, frame.to_csv(index=False).encode("utf-8")


def _evidence(filename="sale-deed.pdf"):
    return [(filename, b"%PDF-1.4\nsynthetic test evidence")]


def _plot_photo(filename="plot.png"):
    output = BytesIO()
    Image.new("RGB", (32, 24), color=(72, 126, 48)).save(output, format="PNG")
    return filename, output.getvalue()


def test_import_persists_pending_records_across_store_reopen(tmp_path):
    database, csv_path = _paths(tmp_path)
    result = property_dataset.import_csv_uploads(
        [_upload(_sales(2))],
        actor="dataset-admin",
        db_path=database,
        csv_path=csv_path,
    )

    assert result["total_records"] == 2
    assert result["pending_records"] == 2
    assert result["rejected_records"] == 0
    assert result["duplicate_records"] == 0

    reopened = property_dataset.get_dataset_dashboard(db_path=database)
    assert reopened["valid_records"] == 0
    assert reopened["remaining_records"] == price_model.MIN_TRAINING_RECORDS
    assert reopened["pending_records"] == 2
    assert not reopened["ready"]
    pending = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    )
    assert reopened["total_records"] == 2
    assert reopened["submitted_records"] == 2
    assert reopened["approved_records"] == 0
    assert reopened["remaining_records"] == 50
    assert reopened["valid_records"] == 0
    assert reopened["unverified_records"] == 2
    assert len(pending) == 2
    assert pending["verified_sale"].eq(False).all()


def test_empty_csv_is_previewed_as_zero_records(tmp_path):
    database, _ = _paths(tmp_path)
    preview = property_dataset.preview_csv_uploads(
        [("empty.csv", (",".join(property_dataset.CSV_COLUMNS) + "\n").encode())],
        db_path=database,
    )

    assert preview["summary"]["total_records"] == 0
    assert preview["summary"]["pending_records"] == 0
    assert any("no transaction rows" in error for error in preview["summary"]["file_errors"])


def test_dataset_dashboard_exposes_karnataka_coverage_and_schema_migration(tmp_path):
    database, _ = _paths(tmp_path)

    dashboard = property_dataset.get_dataset_dashboard(db_path=database)

    assert dashboard["dataset_schema_version"] == 3
    assert len(dashboard["karnataka_district_coverage"]) == 31
    assert dashboard["karnataka_districts_covered"] == 0
    assert dashboard["missing_field_counts"]["district"] == 0


def test_malformed_csv_is_reported_without_persisting_rows(tmp_path):
    database, _ = _paths(tmp_path)

    preview = property_dataset.preview_csv_uploads(
        [("broken.csv", b'"unterminated CSV field')],
        db_path=database,
    )

    assert preview["summary"]["total_records"] == 0
    assert preview["summary"]["file_errors"]
    assert property_dataset.get_dataset_records(db_path=database).empty


def test_custom_store_does_not_silently_import_the_default_csv(tmp_path):
    database, _ = _paths(tmp_path)

    property_dataset.initialize_dataset_store(db_path=database)

    assert property_dataset.get_dataset_records(db_path=database).empty


def test_legacy_csv_verification_claim_requires_admin_review(tmp_path):
    database, csv_path = _paths(tmp_path)
    _sales(1).to_csv(csv_path, index=False)

    property_dataset.initialize_dataset_store(database, csv_path)

    dashboard = property_dataset.get_dataset_dashboard(db_path=database)
    pending = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    )
    assert dashboard["total_records"] == 1
    assert dashboard["valid_records"] == 0
    assert dashboard["unverified_records"] == 1
    assert len(pending) == 1
    assert "requires administrator review" in pending.iloc[0]["rejection_reason"]


def test_csv_is_migrated_when_store_was_previously_initialized_empty(tmp_path):
    database, csv_path = _paths(tmp_path)
    property_dataset.initialize_dataset_store(database, csv_path)
    _sales(1).to_csv(csv_path, index=False)

    property_dataset.initialize_dataset_store(database, csv_path)

    dashboard = property_dataset.get_dataset_dashboard(db_path=database)
    pending = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    )
    assert dashboard["total_records"] == 1
    assert dashboard["pending_records"] == 1
    assert dashboard["valid_records"] == 0
    assert not pending.iloc[0]["verified_sale"]


@pytest.mark.parametrize(
    "record_type",
    [
        "SYNTHETIC_DEMO_NOT_FOR_REAL_VALUATION",
        "SYNTHETIC_NOT_VERIFIED",
    ],
)
def test_synthetic_demo_csv_is_not_migrated_as_transaction_records(
    tmp_path,
    record_type,
):
    database = tmp_path / "property_sales.sqlite3"
    csv_path = tmp_path / "properties.csv"
    pd.DataFrame(
        [
            {
                "property_id": "SYN-1",
                "city": "Bengaluru",
                "locality": "Whitefield",
                "property_type": "Apartment",
                "area_sqft": 1200,
                "sale_price_inr": 12_000_000,
                "currency": "INR",
                "source": "synthetic_demo_generated_not_a_real_sale",
                "is_verified": False,
                "record_type": record_type,
            }
        ]
    ).to_csv(csv_path, index=False)

    property_dataset.initialize_dataset_store(database, csv_path)

    dashboard = property_dataset.get_dataset_dashboard(db_path=database)
    audit = property_dataset.get_audit_history(db_path=database)
    assert dashboard["total_records"] == 0
    assert dashboard["valid_records"] == 0
    assert "skip_synthetic_legacy_csv" in audit["action"].tolist()


def test_approval_export_does_not_overwrite_demo_properties_csv(
    tmp_path,
    monkeypatch,
):
    database, demo_csv = _paths(tmp_path)
    pd.DataFrame(
        [
            {
                "property_id": "SYN-1",
                "sale_price_inr": 12_000_000,
                "currency": "INR",
                "source": "synthetic_demo_generated_not_a_real_sale",
                "is_verified": False,
                "record_type": "SYNTHETIC_DEMO_NOT_FOR_REAL_VALUATION",
            }
        ]
    ).to_csv(demo_csv, index=False)
    original_demo = demo_csv.read_bytes()
    export_path = tmp_path / "verified_property_sales.csv"
    monkeypatch.setattr(property_dataset, "VERIFIED_EXPORT_PATH", export_path)
    property_dataset.import_csv_uploads(
        [_upload(_sales(1))],
        actor="dataset-admin",
        db_path=database,
        csv_path=demo_csv,
    )
    pending = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    ).iloc[0]

    property_dataset.attach_evidence_documents(
        str(pending["record_id"]),
        _evidence(),
        actor="dataset-admin",
        db_path=database,
    )
    property_dataset.approve_transaction(
        str(pending["record_id"]),
        actor="dataset-admin",
        db_path=database,
    )

    assert demo_csv.read_bytes() == original_demo
    assert export_path.is_file()
    assert len(pd.read_csv(export_path)) == 1


def test_uploaded_verification_claim_does_not_bypass_admin_approval(tmp_path):
    database, csv_path = _paths(tmp_path)
    property_dataset.import_csv_uploads(
        [_upload(_sales(1, verified=True))],
        actor="dataset-admin",
        db_path=database,
        csv_path=csv_path,
    )
    pending = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    ).iloc[0]
    assert pending["claimed_verified_sale"] == "True"
    assert pending["status"] == "pending_verification"
    assert property_dataset.get_verified_sales_dataframe(db_path=database).empty
    before_approval = property_dataset.get_dataset_dashboard(db_path=database)
    assert before_approval["valid_records"] == 0
    assert before_approval["remaining_records"] == price_model.MIN_TRAINING_RECORDS
    assert before_approval["pending_records"] == 1

    property_dataset.attach_evidence_documents(
        str(pending["record_id"]),
        _evidence(),
        actor="dataset-admin",
        db_path=database,
    )
    property_dataset.approve_transaction(
        str(pending["record_id"]),
        actor="dataset-admin",
        db_path=database,
        csv_path=csv_path,
    )

    verified = property_dataset.get_verified_sales_dataframe(db_path=database)
    exported = pd.read_csv(csv_path)
    after_approval = property_dataset.get_dataset_dashboard(db_path=database)
    assert len(verified) == 1
    assert after_approval["valid_records"] == 1
    assert after_approval["remaining_records"] == price_model.MIN_TRAINING_RECORDS - 1
    assert after_approval["pending_records"] == 0
    readiness = price_model.assess_valuation_readiness(
        verified,
        pending_records=after_approval["pending_records"],
    )
    assert readiness["valid_records"] == 1
    assert "1 approved, valid recent INR sale records" in readiness["reason"]
    assert "49 more are required" in readiness["reason"]
    assert verified.loc[0, "verified_sale"]
    assert verified.loc[0, "verification_status"] == "verified"
    assert len(exported) == 1
    assert exported.loc[0, "currency"] == "INR"
    assert property_dataset.get_dataset_dashboard(db_path=database)["valid_records"] == 1


def test_readiness_changes_only_after_fifty_records_are_approved(tmp_path, monkeypatch):
    database, csv_path = _paths(tmp_path)
    monkeypatch.setattr(property_dataset, "_create_backup_existing", lambda path: None)
    monkeypatch.setattr(
        property_dataset,
        "export_verified_csv",
        lambda **kwargs: b"",
    )
    property_dataset.import_csv_uploads(
        [_upload(_sales(50))],
        actor="dataset-admin",
        db_path=database,
        csv_path=csv_path,
    )
    pending = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    )

    for _, row in pending.iloc[:49].iterrows():
        property_dataset.attach_evidence_documents(
            str(row["record_id"]),
            _evidence(f"{row['transaction_id']}.pdf"),
            actor="dataset-admin",
            db_path=database,
        )
        property_dataset.approve_transaction(
            str(row["record_id"]),
            actor="dataset-admin",
            db_path=database,
            csv_path=csv_path,
        )
    below_threshold = property_dataset.get_dataset_dashboard(db_path=database)
    assert below_threshold["valid_records"] == 49
    assert not below_threshold["ready"]

    property_dataset.attach_evidence_documents(
        str(pending.iloc[49]["record_id"]),
        _evidence(f"{pending.iloc[49]['transaction_id']}.pdf"),
        actor="dataset-admin",
        db_path=database,
    )
    property_dataset.approve_transaction(
        str(pending.iloc[49]["record_id"]),
        actor="dataset-admin",
        db_path=database,
        csv_path=csv_path,
    )
    threshold_reached = property_dataset.get_dataset_dashboard(db_path=database)
    assert threshold_reached["valid_records"] == 50
    assert threshold_reached["ready"]
    approved_sales = property_dataset.get_verified_sales_dataframe(
        db_path=database
    )
    model_bundle = price_model.load_or_train_model(
        approved_sales,
        model_path=tmp_path / "integration-property-model.joblib",
    )
    readiness = price_model.assess_valuation_readiness(
        approved_sales,
        model_bundle,
    )
    assert readiness["available"]


def test_direct_submission_stays_pending_and_keeps_private_evidence(tmp_path):
    database, _ = _paths(tmp_path)
    record = _sales(1).iloc[0].to_dict()

    result = property_dataset.submit_sale_record(
        record,
        _evidence(),
        actor="verified-user",
        db_path=database,
    )

    assert result["status"] == "pending_verification"
    dashboard = property_dataset.get_dataset_dashboard(db_path=database)
    assert dashboard["submitted_records"] == 1
    assert dashboard["pending_records"] == 1
    assert dashboard["approved_records"] == 0
    assert dashboard["valid_records"] == 0
    own_submissions = property_dataset.get_dataset_records(
        submitted_by="verified-user",
        db_path=database,
    )
    assert len(own_submissions) == 1
    documents = property_dataset.get_evidence_documents(
        result["record_id"],
        db_path=database,
    )
    metadata, content = property_dataset.read_evidence_document(
        str(documents.iloc[0]["document_id"]),
        db_path=database,
    )
    assert metadata["filename"] == "sale-deed.pdf"
    assert content.startswith(b"%PDF-")


def test_submission_rejects_bad_or_missing_evidence_and_detects_duplicate(tmp_path):
    database, _ = _paths(tmp_path)
    record = _sales(1).iloc[0].to_dict()

    with pytest.raises(ValueError, match="Attach at least one"):
        property_dataset.submit_sale_record(
            record,
            [],
            actor="verified-user",
            db_path=database,
        )
    with pytest.raises(ValueError, match="does not contain a valid PDF"):
        property_dataset.submit_sale_record(
            record,
            [("sale-deed.pdf", b"not a pdf")],
            actor="verified-user",
            db_path=database,
        )

    first = property_dataset.submit_sale_record(
        record,
        _evidence(),
        actor="verified-user",
        db_path=database,
    )
    duplicate = property_dataset.submit_sale_record(
        record,
        _evidence("copy.pdf"),
        actor="another-user",
        db_path=database,
    )
    assert first["status"] == "pending_verification"
    assert duplicate["status"] == "duplicate"
    assert "already exist" in duplicate["reason"]


def test_incomplete_and_outdated_user_submissions_are_flagged_as_rejected(tmp_path):
    database, _ = _paths(tmp_path)
    outdated = _sales(1).iloc[0].to_dict()
    outdated["sale_date"] = "2010-01-01"
    result = property_dataset.submit_sale_record(
        outdated,
        _evidence(),
        actor="verified-user",
        db_path=database,
    )

    assert result["status"] == "rejected"
    assert "more than five years old" in result["reason"]
    dashboard = property_dataset.get_dataset_dashboard(db_path=database)
    assert dashboard["pending_records"] == 0
    assert dashboard["rejected_records"] == 1
    assert dashboard["outdated_records"] == 1


def test_suspicious_price_per_area_is_retained_as_a_review_flag(tmp_path):
    database, csv_path = _paths(tmp_path)
    record = _sales(1)
    record["price_per_sqft"] = 100

    result = property_dataset.import_csv_uploads(
        [_upload(record)],
        actor="sale-submit-user",
        db_path=database,
        csv_path=csv_path,
    )
    pending = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    ).iloc[0]

    assert result["pending_records"] == 1
    assert "differs from sale price" in pending["review_flags"]


def test_approval_requires_evidence_and_records_admin_decision(tmp_path):
    database, csv_path = _paths(tmp_path)
    property_dataset.import_csv_uploads(
        [_upload(_sales(1))],
        actor="submitter",
        db_path=database,
        csv_path=csv_path,
    )
    pending = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    ).iloc[0]

    with pytest.raises(ValueError, match="supporting document"):
        property_dataset.approve_transaction(
            str(pending["record_id"]),
            actor="review-admin",
            db_path=database,
            csv_path=csv_path,
        )

    property_dataset.attach_evidence_documents(
        str(pending["record_id"]),
        _evidence(),
        actor="review-admin",
        db_path=database,
    )
    property_dataset.approve_transaction(
        str(pending["record_id"]),
        actor="review-admin",
        db_path=database,
        csv_path=csv_path,
    )
    approved = property_dataset.get_dataset_records(
        "verified",
        db_path=database,
    ).iloc[0]
    assert approved["verified_by"] == "review-admin"
    assert approved["verified_at"]


def test_rejection_records_admin_and_timestamp(tmp_path):
    database, _ = _paths(tmp_path)
    property_dataset.import_csv_uploads(
        [_upload(_sales(1))],
        actor="submitter",
        db_path=database,
    )
    pending = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    ).iloc[0]

    property_dataset.reject_transaction(
        str(pending["record_id"]),
        actor="review-admin",
        reason="Supporting documents do not prove a completed sale.",
        db_path=database,
    )
    rejected = property_dataset.get_dataset_records(
        "rejected",
        db_path=database,
    ).iloc[0]
    assert rejected["rejected_by"] == "review-admin"
    assert rejected["rejected_at"]
    assert rejected["rejection_reason"]


def test_preview_separates_duplicates_and_invalid_rows_with_reasons(tmp_path):
    database, csv_path = _paths(tmp_path)
    rows = _sales(1)
    duplicate = rows.copy()
    invalid = _sales(1, first_id=5)
    invalid.loc[0, "currency"] = "USD"
    combined = pd.concat([rows, duplicate, invalid], ignore_index=True)

    preview = property_dataset.preview_csv_uploads(
        [_upload(combined)],
        db_path=database,
    )

    assert preview["summary"]["total_records"] == 3
    assert preview["summary"]["pending_records"] == 1
    assert preview["summary"]["duplicate_records"] == 1
    assert preview["summary"]["rejected_records"] == 1
    rejected = preview["records"].loc[
        preview["records"]["_import_status"] == "rejected"
    ]
    assert "Currency must be explicitly INR" in rejected.iloc[0]["_import_reason"]

    imported = property_dataset.import_csv_uploads(
        [_upload(combined)],
        actor="dataset-admin",
        db_path=database,
        csv_path=csv_path,
    )
    assert imported["pending_records"] == 1
    assert imported["duplicate_records"] == 1
    assert imported["rejected_records"] == 1


def test_conflicting_transaction_id_and_outdated_rows_are_rejected(tmp_path):
    database, csv_path = _paths(tmp_path)
    original = _sales(1)
    property_dataset.import_csv_uploads(
        [_upload(original, "original.csv")],
        actor="dataset-admin",
        db_path=database,
        csv_path=csv_path,
    )

    conflict = original.copy()
    conflict.loc[0, "sale_price_inr"] = 99_000_000
    outdated = _sales(1, first_id=3)
    outdated.loc[0, "sale_date"] = "2010-01-01"
    result = property_dataset.import_csv_uploads(
        [
            _upload(conflict, "conflict.csv"),
            _upload(outdated, "outdated.csv"),
        ],
        actor="dataset-admin",
        db_path=database,
        csv_path=csv_path,
    )

    assert result["rejected_records"] == 2
    dashboard = property_dataset.get_dataset_dashboard(db_path=database)
    assert dashboard["outdated_records"] == 1
    assert dashboard["valid_records"] == 0


def test_image_linked_land_sale_requires_review_analysis_and_persists_provenance(tmp_path):
    database, csv_path = _paths(tmp_path)
    plot = _sales(1)
    plot["property_type"] = "Residential Plot"
    plot["land_area_sqft"] = 2400
    plot["built_up_area_sqft"] = None
    plot["latitude"] = 12.9716
    plot["longitude"] = 77.5946
    result = property_dataset.import_csv_uploads(
        [_upload(plot)],
        actor="data-admin",
        db_path=database,
        csv_path=csv_path,
    )
    pending = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    )
    record_id = str(pending.iloc[0]["record_id"])
    property_dataset.attach_evidence_documents(
        record_id,
        _evidence(),
        actor="data-admin",
        db_path=database,
    )
    assert property_dataset.attach_land_transaction_photos(
        record_id,
        [_plot_photo()],
        actor="data-admin",
        db_path=database,
    ) == 1
    photos = property_dataset.get_land_transaction_photos(
        record_id,
        db_path=database,
    )
    photo_id = str(photos.iloc[0]["photo_id"])
    metadata, original_bytes = property_dataset.read_land_transaction_photo(
        photo_id,
        db_path=database,
    )
    assert metadata["association_status"] == "pending_review"
    assert original_bytes == _plot_photo()[1]
    with pytest.raises(ValueError, match="Review every linked plot"):
        property_dataset.approve_transaction(
            record_id,
            actor="data-admin",
            db_path=database,
            csv_path=csv_path,
        )

    property_dataset.review_land_photo_association(
        photo_id,
        actor="data-admin",
        approve=True,
        reason="Original registry photograph matched to the parcel address and record.",
        db_path=database,
    )
    with pytest.raises(ValueError, match="Run and store structured AI analysis"):
        property_dataset.approve_transaction(
            record_id,
            actor="data-admin",
            db_path=database,
            csv_path=csv_path,
        )

    with patch(
        "land_visual_valuation.analyze_land_photos",
        return_value={
            "source": "local_pixel_heuristics",
            "analysis_error": "Vision service timed out.",
        },
    ):
        with pytest.raises(ValueError, match="Vision service timed out"):
            property_dataset.analyze_linked_land_photo(
                photo_id,
                actor="data-admin",
                db_path=database,
            )
    photo_status = property_dataset.get_land_transaction_photos(
        record_id,
        db_path=database,
    ).iloc[0]
    assert not photo_status["analysis_ready"]
    assert photo_status["analysis_error"] == "Vision service timed out."

    def structured_analysis(_images, *, allow_external_analysis):
        assert allow_external_analysis
        return {
            "source": "openai_vision",
            "model_id": "test-vision-model",
            "quality_score": 88.0,
            "observations": {
                "road_access": {
                    "value": "direct",
                    "evidence": "A road surface is visible beside the plot.",
                    "confidence": 0.8,
                    "observable": True,
                }
            },
        }

    with patch(
        "land_visual_valuation.analyze_land_photos",
        side_effect=structured_analysis,
    ):
        analysis = property_dataset.analyze_linked_land_photo(
            photo_id,
            actor="data-admin",
            db_path=database,
        )
    assert analysis["model_id"] == "test-vision-model"
    property_dataset.approve_transaction(
        record_id,
        actor="data-admin",
        db_path=database,
        csv_path=csv_path,
    )
    approved = property_dataset.get_verified_sales_dataframe(db_path=database)
    assert len(approved) == 1
    sale = approved.iloc[0]
    assert sale["land_photo_association_status"] == "approved"
    assert sale["land_visual_reviewed_by_admin"]
    assert len(json.loads(sale["land_photo_ids"])) == 1
    assert len(json.loads(sale["land_photo_sha256s"])) == 1
    assert json.loads(sale["land_visual_observations"])["source"] == "openai_vision"


def test_linked_land_photo_rejects_malformed_image_and_cross_transaction_reuse(tmp_path):
    database, csv_path = _paths(tmp_path)
    plots = _sales(2)
    plots["property_type"] = "Residential Plot"
    plots["land_area_sqft"] = 2400
    plots["built_up_area_sqft"] = None
    imported = property_dataset.import_csv_uploads(
        [_upload(plots)],
        actor="data-admin",
        db_path=database,
        csv_path=csv_path,
    )
    pending = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    )
    first_id, second_id = pending["record_id"].astype(str).tolist()
    with pytest.raises(ValueError, match="valid JPEG or PNG"):
        property_dataset.attach_land_transaction_photos(
            first_id,
            [("photo.png", b"not an image")],
            actor="data-admin",
            db_path=database,
        )
    photo = _plot_photo()
    property_dataset.attach_land_transaction_photos(
        first_id,
        [photo],
        actor="data-admin",
        db_path=database,
    )
    with pytest.raises(ValueError, match="already linked to a different transaction"):
        property_dataset.attach_land_transaction_photos(
            second_id,
            [photo],
            actor="data-admin",
            db_path=database,
        )


def test_image_model_registry_requires_chronological_pass_and_admin_approval(tmp_path):
    database, _ = _paths(tmp_path)
    artifact = {
        "validated": True,
        "approval_eligible": True,
        "model_id": "vision-v1",
        "validation": {
            "validation_passed": True,
            "test_passed": True,
            "dataset_records": 100,
            "holdout_records": 20,
        },
    }
    with pytest.raises(ValueError, match="passes chronological"):
        property_dataset.save_visual_land_model_candidate(
            {**artifact, "approval_eligible": False},
            actor="data-admin",
            db_path=database,
        )
    assert property_dataset.get_approved_visual_land_model(db_path=database) is None

    model_record_id = property_dataset.save_visual_land_model_candidate(
        artifact,
        actor="data-admin",
        db_path=database,
    )
    assert property_dataset.get_approved_visual_land_model(db_path=database) is None
    property_dataset.approve_visual_land_model(
        model_record_id,
        actor="data-admin",
        reason="Reviewed chronological holdout performance and source lineage.",
        db_path=database,
    )
    active = property_dataset.get_approved_visual_land_model(db_path=database)
    assert active["model_record_id"] == model_record_id
    assert active["model"]["validated"]
    assert property_dataset.get_visual_land_models(
        db_path=database,
    ).iloc[0]["status"] == "approved"


def test_import_history_audit_and_backup_restore(tmp_path):
    database, csv_path = _paths(tmp_path)
    property_dataset.import_csv_uploads(
        [_upload(_sales(1))],
        actor="dataset-admin",
        db_path=database,
        csv_path=csv_path,
    )
    history = property_dataset.get_import_history(db_path=database)
    audit = property_dataset.get_audit_history(db_path=database)
    backup = property_dataset.create_dataset_backup(db_path=database)

    assert history.iloc[0]["total_rows"] == 1
    assert history.iloc[0]["imported_by"] == "dataset-admin"
    assert (audit["action"] == "import_batch").any()
    assert backup.is_file()

    row = property_dataset.get_dataset_records(
        "pending_verification",
        db_path=database,
    ).iloc[0]
    property_dataset.reject_transaction(
        str(row["record_id"]),
        actor="dataset-admin",
        reason="Evidence could not be verified.",
        db_path=database,
    )
    property_dataset.restore_dataset_backup(
        backup.read_bytes(),
        actor="dataset-admin",
        db_path=database,
        csv_path=csv_path,
    )
    assert len(
        property_dataset.get_dataset_records(
            "pending_verification",
            db_path=database,
        )
    ) == 1
