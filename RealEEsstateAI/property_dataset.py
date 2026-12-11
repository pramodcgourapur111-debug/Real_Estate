"""Persistent administration and audit tools for verified property-sale data."""

from __future__ import annotations

from datetime import date, datetime, timezone
from contextlib import contextmanager
from io import BytesIO
import json
import hashlib
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
from typing import Any, Generator, Iterable, Mapping
from uuid import uuid4

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from price_model import (
    DATA_PATH,
    KARNATAKA_DISTRICT_NAMES,
    MIN_TRAINING_RECORDS,
    normalize_sale_columns,
    validate_sale_records,
)


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "property_sales.sqlite3"
LEGACY_CSV_PATH = BASE_DIR / "properties.csv"
CSV_PATH = LEGACY_CSV_PATH
VERIFIED_EXPORT_PATH = DATA_PATH
BACKUP_DIRECTORY_NAME = "property_sales_backups"
MAX_EVIDENCE_FILE_BYTES = 10 * 1024 * 1024
MAX_EVIDENCE_TOTAL_BYTES = 25 * 1024 * 1024
MAX_EVIDENCE_FILES = 5
DATASET_SCHEMA_VERSION = 3
MAX_LAND_PHOTO_BYTES = 10 * 1024 * 1024
MAX_LAND_PHOTO_PIXELS = 25_000_000

CSV_COLUMNS = [
    "listing_id",
    "price_inr",
    "currency",
    "property_type",
    "city",
    "locality",
    "state",
    "district",
    "taluk",
    "pincode",
    "built_up_area_sqft",
    "carpet_area_sqft",
    "land_area_sqft",
    "bedrooms",
    "bathrooms",
    "property_age_years",
    "floor_number",
    "total_floors",
    "construction_quality",
    "condition",
    "furnishing",
    "parking_spaces",
    "latitude",
    "longitude",
    "amenities",
    "visual_quality",
    "sale_date",
    "source",
    "verification_reference",
    "verified_sale",
    "bhk_configuration",
    "address",
    "price_per_sqft",
    "land_visual_observations",
    "land_visual_reviewed_by_admin",
]

_DB_TABLES = {"dataset_records", "import_history", "dataset_audit", "dataset_meta"}


class DatasetPersistenceError(RuntimeError):
    """Raised when a persistent dataset operation fails."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _connection(
    db_path: str | os.PathLike[str] | None = None,
) -> Generator[sqlite3.Connection, None, None]:
    path = Path(db_path or DATABASE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA synchronous = FULL")
    connection.execute("PRAGMA busy_timeout = 30000")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item) for item in value]
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return None
    except (TypeError, ValueError):
        pass
    return value


def _serialize_record(record: Mapping[str, Any]) -> str:
    return json.dumps(
        {str(key): _json_value(value) for key, value in record.items()},
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )


def _deserialize_record(value: str) -> dict[str, Any]:
    try:
        result = json.loads(value)
    except json.JSONDecodeError as error:
        raise DatasetPersistenceError(
            f"A stored transaction record could not be decoded: {error}"
        ) from error
    if not isinstance(result, dict):
        raise DatasetPersistenceError("A stored transaction record is not an object.")
    return result


def _text(value: Any) -> str:
    if value is None:
        return ""
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _transaction_id(record: Mapping[str, Any]) -> str:
    return _text(record.get("listing_id") or record.get("transaction_id"))


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS dataset_records (
            record_id TEXT PRIMARY KEY,
            transaction_id TEXT NOT NULL DEFAULT '',
            payload_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK (
                status IN (
                    'pending_verification',
                    'verified',
                    'rejected',
                    'duplicate'
                )
            ),
            rejection_reason TEXT NOT NULL DEFAULT '',
            source_filename TEXT NOT NULL DEFAULT '',
            source_row INTEGER,
            import_id TEXT,
            imported_by TEXT NOT NULL,
            imported_at TEXT NOT NULL,
            verified_by TEXT,
            verified_at TEXT,
            rejected_by TEXT,
            rejected_at TEXT,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_dataset_records_status
            ON dataset_records(status, imported_at);
        CREATE INDEX IF NOT EXISTS idx_dataset_records_transaction
            ON dataset_records(transaction_id, status);
        CREATE TABLE IF NOT EXISTS import_history (
            import_id TEXT PRIMARY KEY,
            filenames_json TEXT NOT NULL,
            total_rows INTEGER NOT NULL,
            pending_rows INTEGER NOT NULL,
            rejected_rows INTEGER NOT NULL,
            duplicate_rows INTEGER NOT NULL,
            import_errors_json TEXT NOT NULL,
            imported_by TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS dataset_audit (
            audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            transaction_id TEXT NOT NULL DEFAULT '',
            record_id TEXT NOT NULL DEFAULT '',
            details_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS dataset_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS evidence_documents (
            document_id TEXT PRIMARY KEY,
            record_id TEXT NOT NULL REFERENCES dataset_records(record_id) ON DELETE CASCADE,
            filename TEXT NOT NULL,
            content_type TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            content BLOB NOT NULL,
            uploaded_by TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            UNIQUE(record_id, sha256)
        );
        CREATE INDEX IF NOT EXISTS idx_evidence_documents_record
            ON evidence_documents(record_id, uploaded_at);
        CREATE TABLE IF NOT EXISTS land_transaction_photos (
            photo_id TEXT PRIMARY KEY,
            record_id TEXT NOT NULL REFERENCES dataset_records(record_id) ON DELETE CASCADE,
            filename TEXT NOT NULL,
            content_type TEXT NOT NULL CHECK (content_type IN ('image/jpeg', 'image/png')),
            sha256 TEXT NOT NULL UNIQUE,
            content BLOB NOT NULL,
            uploaded_by TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            association_status TEXT NOT NULL DEFAULT 'pending_review' CHECK (
                association_status IN ('pending_review', 'approved', 'rejected')
            ),
            association_reviewed_by TEXT,
            association_reviewed_at TEXT,
            analysis_json TEXT,
            analysis_error TEXT NOT NULL DEFAULT '',
            analyzed_by TEXT,
            analyzed_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_land_photos_record_status
            ON land_transaction_photos(record_id, association_status);
        CREATE TABLE IF NOT EXISTS visual_land_models (
            model_record_id TEXT PRIMARY KEY,
            artifact_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK (
                status IN ('pending_approval', 'approved', 'rejected', 'superseded')
            ),
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL,
            reviewed_by TEXT,
            reviewed_at TEXT,
            decision_reason TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_visual_models_status
            ON visual_land_models(status, created_at);
        """
    )
    existing_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(dataset_records)")
    }
    if "rejected_by" not in existing_columns:
        connection.execute("ALTER TABLE dataset_records ADD COLUMN rejected_by TEXT")
    if "rejected_at" not in existing_columns:
        connection.execute("ALTER TABLE dataset_records ADD COLUMN rejected_at TEXT")


def _audit(
    connection: sqlite3.Connection,
    *,
    actor: str,
    action: str,
    transaction_id: str = "",
    record_id: str = "",
    details: Mapping[str, Any] | None = None,
) -> None:
    connection.execute(
        """
        INSERT INTO dataset_audit (
            actor, action, transaction_id, record_id, details_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            actor.strip() or "unknown administrator",
            action,
            transaction_id,
            record_id,
            _serialize_record(details or {}),
            _utc_now(),
        ),
    )


def _record_insert(
    connection: sqlite3.Connection,
    *,
    payload: Mapping[str, Any],
    status: str,
    rejection_reason: str,
    source_filename: str,
    source_row: int | None,
    import_id: str,
    actor: str,
    record_id: str | None = None,
    verified_by: str | None = None,
    verified_at: str | None = None,
) -> str:
    inserted_id = record_id or uuid4().hex
    now = _utc_now()
    connection.execute(
        """
        INSERT INTO dataset_records (
            record_id, transaction_id, payload_json, status, rejection_reason,
            source_filename, source_row, import_id, imported_by, imported_at,
            verified_by, verified_at, rejected_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            inserted_id,
            _transaction_id(payload),
            _serialize_record(payload),
            status,
            rejection_reason,
            source_filename,
            source_row,
            import_id,
            actor,
            now,
            verified_by,
            verified_at,
            now if status == "rejected" else None,
            now,
        ),
    )
    return inserted_id


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=CSV_COLUMNS)


def _is_synthetic_demo_dataset(data: pd.DataFrame) -> bool:
    if data.empty or not {"record_type", "source"}.issubset(data.columns):
        return False
    record_types = data["record_type"].astype(str).str.strip().str.upper()
    sources = data["source"].astype(str).str.strip().str.casefold()
    return bool(
        record_types.isin(
            {
                "SYNTHETIC_DEMO_NOT_FOR_REAL_VALUATION",
                "SYNTHETIC_NOT_VERIFIED",
            }
        ).all()
        and sources.str.contains("synthetic_demo", regex=False).all()
    )


def initialize_dataset_store(
    db_path: str | os.PathLike[str] | None = None,
    csv_path: str | os.PathLike[str] | None = None,
) -> None:
    """Initialize durable transaction, audit, and import-history tables."""
    database = Path(db_path or DATABASE_PATH)
    if csv_path is not None:
        source_csv = Path(csv_path)
    elif database.resolve() == DATABASE_PATH.resolve():
        source_csv = CSV_PATH
    else:
        source_csv = None
    try:
        with _connection(database) as connection:
            _create_schema(connection)
            connection.execute(
                """
                INSERT OR REPLACE INTO dataset_meta (key, value)
                VALUES ('dataset_schema_version', ?)
                """,
                (str(DATASET_SCHEMA_VERSION),),
            )
            migration = connection.execute(
                "SELECT value FROM dataset_meta WHERE key = 'legacy_csv_migrated'"
            ).fetchone()
            if migration:
                existing_records = connection.execute(
                    "SELECT COUNT(*) FROM dataset_records"
                ).fetchone()[0]
                if existing_records:
                    return

            import_id = f"legacy-{uuid4().hex[:12]}"
            imported = 0
            if source_csv is not None and source_csv.is_file():
                legacy = _read_csv(source_csv)
                if _is_synthetic_demo_dataset(legacy):
                    _audit(
                        connection,
                        actor="system CSV migration",
                        action="skip_synthetic_legacy_csv",
                        details={
                            "filename": source_csv.name,
                            "rows": len(legacy),
                            "reason": "Synthetic demonstration rows are not sale records.",
                        },
                    )
                    legacy = pd.DataFrame()
                if not legacy.empty:
                    validated = validate_sale_records(legacy)
                    for row_index, row in validated.iterrows():
                        payload = {
                            key: _json_value(value)
                            for key, value in row.items()
                            if not key.startswith("_")
                        }
                        status = str(row["_validation_status"])
                        reasons = str(row["_rejection_reason"] or "")
                        if status in {"valid", "pending_verification"}:
                            payload["claimed_verified_sale"] = payload.get(
                                "verified_sale"
                            )
                            payload["verified_sale"] = False
                            payload["verification_status"] = "pending"
                            record_status = "pending_verification"
                            if status == "valid":
                                reasons = (
                                    "Legacy CSV verification claim requires "
                                    "administrator review."
                                )
                        elif status in {"duplicate", "conflicting_transaction_id"}:
                            record_status = "duplicate"
                        else:
                            record_status = "rejected"
                        _record_insert(
                            connection,
                            payload=payload,
                            status=record_status,
                            rejection_reason=reasons,
                            source_filename=source_csv.name,
                            source_row=int(row_index) + 2,
                            import_id=import_id,
                            actor="system CSV migration",
                            verified_by=None,
                            verified_at=None,
                        )
                        imported += 1
                    connection.execute(
                        """
                        INSERT INTO import_history (
                            import_id, filenames_json, total_rows, pending_rows,
                            rejected_rows, duplicate_rows, import_errors_json,
                            imported_by, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            import_id,
                            _serialize_record({"files": [source_csv.name]}),
                            imported,
                            sum(
                                str(row) in {"valid", "pending_verification"}
                                for row in validated["_validation_status"]
                            ),
                            sum(
                                str(row) in {"invalid", "outdated"}
                                for row in validated["_validation_status"]
                            ),
                            sum(
                                str(row)
                                in {"duplicate", "conflicting_transaction_id"}
                                for row in validated["_validation_status"]
                            ),
                            "[]",
                            "system CSV migration",
                            _utc_now(),
                        ),
                    )
                    _audit(
                        connection,
                        actor="system CSV migration",
                        action="migrate_legacy_csv",
                        details={
                            "filename": source_csv.name,
                            "rows": imported,
                        },
                    )
            connection.execute(
                """
                INSERT OR REPLACE INTO dataset_meta (key, value)
                VALUES ('legacy_csv_migrated', ?)
                """,
                (_utc_now(),),
            )
    except (OSError, sqlite3.Error, pd.errors.ParserError) as error:
        raise DatasetPersistenceError(
            f"Could not initialize the property transaction store: {error}"
        ) from error


def _backup_path_for(database: Path) -> Path:
    return database.parent / BACKUP_DIRECTORY_NAME


def _create_backup_existing(database: Path) -> Path | None:
    if not database.is_file() or database.stat().st_size == 0:
        return None
    backup_directory = _backup_path_for(database)
    backup_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = backup_directory / f"property-sales-{timestamp}.sqlite3"
    temporary = destination.with_suffix(".tmp")
    try:
        source = sqlite3.connect(database)
        target = sqlite3.connect(temporary)
        try:
            source.backup(target)
        finally:
            target.close()
            source.close()
        os.replace(temporary, destination)
    except (OSError, sqlite3.Error) as error:
        temporary.unlink(missing_ok=True)
        raise DatasetPersistenceError(
            f"Could not create a transaction-store backup: {error}"
        ) from error
    return destination


def create_dataset_backup(
    db_path: str | os.PathLike[str] | None = None,
) -> Path:
    database = Path(db_path or DATABASE_PATH)
    initialize_dataset_store(database)
    backup = _create_backup_existing(database)
    if backup is None:
        raise DatasetPersistenceError("The transaction database is not available to back up.")
    return backup


def latest_dataset_backup(
    db_path: str | os.PathLike[str] | None = None,
) -> Path | None:
    database = Path(db_path or DATABASE_PATH)
    backup_directory = _backup_path_for(database)
    if not backup_directory.is_dir():
        return None
    backups = sorted(
        backup_directory.glob("property-sales-*.sqlite3"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    return backups[0] if backups else None


def _read_upload(upload: Any) -> tuple[str, bytes]:
    if isinstance(upload, tuple) and len(upload) == 2:
        filename, content = upload
        return Path(str(filename)).name, bytes(content)
    filename = Path(str(getattr(upload, "name", "upload.csv"))).name
    if hasattr(upload, "getvalue"):
        return filename, bytes(upload.getvalue())
    raise ValueError("Each uploaded item must provide a filename and CSV content.")


def _read_evidence_upload(upload: Any) -> tuple[str, str, str, bytes]:
    if isinstance(upload, tuple) and len(upload) == 2:
        raw_filename, content = upload
        try:
            content = bytes(content)
        except (TypeError, ValueError) as error:
            raise ValueError("Evidence file content must be binary.") from error
        declared_type = ""
    else:
        raw_filename = getattr(upload, "name", "")
        declared_type = str(getattr(upload, "type", "") or "")
        if not hasattr(upload, "getvalue"):
            raise ValueError("Each evidence file must include a filename and content.")
        content = bytes(upload.getvalue())

    filename = Path(str(raw_filename).replace("\\", "/")).name
    filename = "".join(
        character
        for character in filename
        if character.isalnum() or character in " ._-"
    ).strip(" .")
    filename = filename[:120]
    extension = Path(filename).suffix.casefold()
    signatures = {
        ".pdf": (b"%PDF-", "application/pdf"),
        ".png": (b"\x89PNG\r\n\x1a\n", "image/png"),
        ".jpg": (b"\xff\xd8\xff", "image/jpeg"),
        ".jpeg": (b"\xff\xd8\xff", "image/jpeg"),
    }
    if not filename or extension not in signatures:
        raise ValueError("Evidence files must be PDF, PNG, or JPEG documents.")
    signature, content_type = signatures[extension]
    if declared_type and declared_type not in {
        content_type,
        "image/jpg" if extension in {".jpg", ".jpeg"} else content_type,
        "application/octet-stream",
    }:
        raise ValueError(f"{filename} has a file type that does not match its extension.")
    if not content or not content.startswith(signature):
        raise ValueError(f"{filename} does not contain a valid {extension[1:].upper()} file.")
    if len(content) > MAX_EVIDENCE_FILE_BYTES:
        raise ValueError(
            f"{filename} exceeds the {MAX_EVIDENCE_FILE_BYTES // (1024 * 1024)} MB per-file limit."
        )
    return filename, content_type, hashlib.sha256(content).hexdigest(), content


def _prepare_evidence_uploads(uploads: Iterable[Any]) -> list[tuple[str, str, str, bytes]]:
    uploads = list(uploads)
    if len(uploads) > MAX_EVIDENCE_FILES:
        raise ValueError(f"Attach no more than {MAX_EVIDENCE_FILES} evidence files.")
    documents = [_read_evidence_upload(upload) for upload in uploads]
    if not documents:
        raise ValueError("Attach at least one supporting PDF, PNG, or JPEG document.")
    if sum(len(document[3]) for document in documents) > MAX_EVIDENCE_TOTAL_BYTES:
        raise ValueError(
            f"Supporting documents exceed the {MAX_EVIDENCE_TOTAL_BYTES // (1024 * 1024)} MB total limit."
        )
    unique_documents = []
    seen_hashes = set()
    for document in documents:
        if document[2] not in seen_hashes:
            unique_documents.append(document)
            seen_hashes.add(document[2])
    return unique_documents


def _read_land_photo(upload: Any) -> tuple[str, str, str, bytes]:
    if isinstance(upload, tuple) and len(upload) == 2:
        raw_filename, raw_content = upload
        declared_type = ""
        try:
            content = bytes(raw_content)
        except (TypeError, ValueError) as error:
            raise ValueError("Plot photograph content must be binary.") from error
    else:
        raw_filename = getattr(upload, "name", "")
        declared_type = str(getattr(upload, "type", "") or "")
        if not hasattr(upload, "getvalue"):
            raise ValueError("A plot photo must include a filename and binary content.")
        content = bytes(upload.getvalue())

    filename = Path(str(raw_filename).replace("\\", "/")).name
    extension = Path(filename).suffix.casefold()
    accepted = {
        ".jpg": ("image/jpeg", "JPEG"),
        ".jpeg": ("image/jpeg", "JPEG"),
        ".png": ("image/png", "PNG"),
    }
    if extension not in accepted:
        raise ValueError("Transaction photographs must be JPEG or PNG images.")
    content_type, expected_format = accepted[extension]
    if declared_type and declared_type not in {
        content_type,
        "image/jpg" if content_type == "image/jpeg" else content_type,
        "application/octet-stream",
    }:
        raise ValueError("The photograph content type does not match its filename.")
    if not content or len(content) > MAX_LAND_PHOTO_BYTES:
        raise ValueError(
            f"Each transaction photograph must be between 1 byte and "
            f"{MAX_LAND_PHOTO_BYTES // (1024 * 1024)} MB."
        )
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as image:
                if image.format != expected_format:
                    raise ValueError("The photograph's actual format does not match its filename.")
                if image.width * image.height > MAX_LAND_PHOTO_PIXELS:
                    raise ValueError("The photograph dimensions exceed the safe processing limit.")
                image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as error:
        raise ValueError("The uploaded file is not a safe, valid JPEG or PNG image.") from error
    safe_filename = "".join(
        character
        for character in filename
        if character.isalnum() or character in " ._-"
    ).strip(" .")[:120]
    if not safe_filename:
        raise ValueError("The photograph filename is invalid.")
    return safe_filename, content_type, hashlib.sha256(content).hexdigest(), content


def attach_land_transaction_photos(
    record_id: str,
    photo_uploads: Iterable[Any],
    *,
    actor: str,
    db_path: str | os.PathLike[str] | None = None,
) -> int:
    """Persist original plot photographs against one pending sale record."""
    actor = _text(actor)
    if not actor:
        raise ValueError("An authenticated administrator is required.")
    uploads = list(photo_uploads)
    if not uploads:
        raise ValueError("Select at least one plot photograph.")
    if len(uploads) > 5:
        raise ValueError("Attach no more than five plot photographs per transaction.")
    photos = [_read_land_photo(upload) for upload in uploads]
    if len({photo[2] for photo in photos}) != len(photos):
        raise ValueError("The selected photographs contain duplicates.")

    initialize_dataset_store(db_path)
    stored = 0
    try:
        with _connection(db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            record = _load_record(connection, record_id)
            if record is None or record["status"] != "pending_verification":
                raise ValueError("Photos can only be linked to a pending transaction.")
            record_payload = _deserialize_record(record["payload_json"])
            if not any(
                term in _text(record_payload.get("property_type")).casefold()
                for term in ("plot", "land", "farm")
            ):
                raise ValueError(
                    "Transaction-linked valuation photographs are supported only "
                    "for land and plot sales."
                )
            for filename, content_type, digest, content in photos:
                existing = connection.execute(
                    "SELECT record_id FROM land_transaction_photos WHERE sha256 = ?",
                    (digest,),
                ).fetchone()
                if existing and existing["record_id"] != record_id:
                    raise ValueError(
                        "This exact photograph is already linked to a different "
                        "transaction and cannot be reused."
                    )
                if existing:
                    continue
                connection.execute(
                    """
                    INSERT INTO land_transaction_photos (
                        photo_id, record_id, filename, content_type, sha256,
                        content, uploaded_by, uploaded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid4().hex,
                        record_id,
                        filename,
                        content_type,
                        digest,
                        sqlite3.Binary(content),
                        actor,
                        _utc_now(),
                    ),
                )
                stored += 1
            _audit(
                connection,
                actor=actor,
                action="attach_land_transaction_photos",
                transaction_id=record["transaction_id"],
                record_id=record_id,
                details={
                    "stored_photo_count": stored,
                    "photo_sha256": [photo[2] for photo in photos],
                },
            )
    except (OSError, sqlite3.Error) as error:
        raise DatasetPersistenceError(
            f"Could not store plot photographs: {error}"
        ) from error
    return stored


def get_land_transaction_photos(
    record_id: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    initialize_dataset_store(db_path)
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT photo_id, record_id, filename, content_type, sha256,
                   uploaded_by, uploaded_at, association_status,
                   association_reviewed_by, association_reviewed_at,
                   analysis_json, analysis_error, analyzed_by, analyzed_at
            FROM land_transaction_photos
            WHERE record_id = ?
            ORDER BY uploaded_at, photo_id
            """,
            (record_id,),
        ).fetchall()
    records = [dict(row) for row in rows]
    for record in records:
        raw_analysis = record.pop("analysis_json")
        record["analysis"] = (
            _deserialize_record(raw_analysis) if raw_analysis else None
        )
        record["analysis_ready"] = record["analysis"] is not None
    return pd.DataFrame(records)


def read_land_transaction_photo(
    photo_id: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[dict[str, Any], bytes]:
    initialize_dataset_store(db_path)
    with _connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT p.photo_id, p.record_id, p.filename, p.content_type, p.sha256,
                   p.uploaded_by, p.uploaded_at, p.association_status,
                   r.transaction_id, p.content
            FROM land_transaction_photos p
            JOIN dataset_records r ON r.record_id = p.record_id
            WHERE p.photo_id = ?
            """,
            (photo_id,),
        ).fetchone()
    if row is None:
        raise ValueError("The requested transaction photograph does not exist.")
    metadata = {key: row[key] for key in row.keys() if key != "content"}
    return metadata, bytes(row["content"])


def review_land_photo_association(
    photo_id: str,
    *,
    actor: str,
    approve: bool,
    reason: str,
    db_path: str | os.PathLike[str] | None = None,
) -> None:
    actor, reason = _text(actor), _text(reason)
    if not actor:
        raise ValueError("An authenticated administrator is required.")
    if approve and not reason:
        raise ValueError(
            "Record how the photograph was matched to the transaction before approval."
        )
    initialize_dataset_store(db_path)
    reviewed_at = _utc_now()
    try:
        with _connection(db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT p.record_id, p.association_status, r.transaction_id, r.status
                FROM land_transaction_photos p
                JOIN dataset_records r ON r.record_id = p.record_id
                WHERE p.photo_id = ?
                """,
                (photo_id,),
            ).fetchone()
            if row is None:
                raise ValueError("The transaction photograph no longer exists.")
            if row["status"] != "pending_verification":
                raise ValueError(
                    "Photo associations can only be reviewed before transaction approval."
                )
            if row["association_status"] != "pending_review":
                raise ValueError("This photograph association has already been reviewed.")
            status = "approved" if approve else "rejected"
            connection.execute(
                """
                UPDATE land_transaction_photos
                SET association_status = ?, association_reviewed_by = ?,
                    association_reviewed_at = ?, analysis_json = NULL,
                    analysis_error = '', analyzed_by = NULL, analyzed_at = NULL
                WHERE photo_id = ?
                """,
                (status, actor, reviewed_at, photo_id),
            )
            _audit(
                connection,
                actor=actor,
                action="review_land_photo_association",
                transaction_id=row["transaction_id"],
                record_id=row["record_id"],
                details={
                    "photo_id": photo_id,
                    "association_status": status,
                    "reason": reason,
                },
            )
    except sqlite3.Error as error:
        raise DatasetPersistenceError(
            f"Could not save the photograph association review: {error}"
        ) from error


def analyze_linked_land_photo(
    photo_id: str,
    *,
    actor: str,
    db_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Analyze an explicitly approved photo link and persist structured evidence."""
    actor = _text(actor)
    if not actor:
        raise ValueError("An authenticated administrator is required.")
    metadata, content = read_land_transaction_photo(photo_id, db_path=db_path)
    if metadata["association_status"] != "approved":
        raise ValueError("Review and approve the photo/transaction match first.")
    with _connection(db_path) as connection:
        record = _load_record(connection, metadata["record_id"])
    if record is None or record["status"] != "pending_verification":
        raise ValueError("Only pending transaction photographs can be analyzed.")

    from land_visual_valuation import analyze_land_photos

    analysis = analyze_land_photos([content], allow_external_analysis=True)
    if analysis.get("source") != "openai_vision" or analysis.get("analysis_error"):
        reason = str(
            analysis.get("analysis_error")
            or "The configured semantic vision model did not return usable analysis."
        )
        with _connection(db_path) as connection:
            connection.execute(
                """
                UPDATE land_transaction_photos
                SET analysis_error = ?, analyzed_by = ?, analyzed_at = ?
                WHERE photo_id = ?
                """,
                (reason[:1000], actor, _utc_now(), photo_id),
            )
        raise ValueError(f"Image analysis was not stored: {reason}")

    observations = analysis.get("observations")
    if not isinstance(observations, Mapping):
        raise ValueError("The vision service returned no validated observation fields.")
    analyzed_at = _utc_now()
    try:
        with _connection(db_path) as connection:
            connection.execute(
                """
                UPDATE land_transaction_photos
                SET analysis_json = ?, analysis_error = '', analyzed_by = ?,
                    analyzed_at = ?
                WHERE photo_id = ? AND association_status = 'approved'
                """,
                (_serialize_record(analysis), actor, analyzed_at, photo_id),
            )
            _audit(
                connection,
                actor=actor,
                action="analyze_linked_land_photo",
                transaction_id=metadata.get("transaction_id", ""),
                record_id=metadata["record_id"],
                details={
                    "photo_id": photo_id,
                    "photo_sha256": metadata["sha256"],
                    "vision_source": analysis.get("source"),
                    "vision_model_id": analysis.get("model_id"),
                    "analyzed_at": analyzed_at,
                },
            )
    except sqlite3.Error as error:
        raise DatasetPersistenceError(
            f"Could not store structured photo analysis: {error}"
        ) from error
    return analysis


def _store_evidence_documents(
    connection: sqlite3.Connection,
    *,
    record_id: str,
    documents: Iterable[tuple[str, str, str, bytes]],
    actor: str,
) -> int:
    stored = 0
    for filename, content_type, digest, content in documents:
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO evidence_documents (
                document_id, record_id, filename, content_type, sha256,
                content, uploaded_by, uploaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uuid4().hex,
                record_id,
                filename,
                content_type,
                digest,
                sqlite3.Binary(content),
                actor,
                _utc_now(),
            ),
        )
        stored += cursor.rowcount
    return stored


def submit_sale_record(
    record: Mapping[str, Any],
    evidence_files: Iterable[Any],
    *,
    actor: str,
    db_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Persist an authenticated user's sale claim as pending or flagged for review."""
    actor = _text(actor)
    if not actor:
        raise ValueError("An authenticated submitter is required.")
    documents = _prepare_evidence_uploads(evidence_files)
    normalized = normalize_sale_columns(pd.DataFrame([dict(record)])).iloc[0].to_dict()
    payload = {
        key: _json_value(value)
        for key, value in normalized.items()
        if not str(key).startswith("_")
    }
    for key in ("listing_id", "property_type", "address", "locality", "city", "state"):
        payload[key] = " ".join(_text(payload.get(key)).split())
    payload["currency"] = "INR"
    payload["verified_sale"] = False
    payload["verification_status"] = "pending"
    payload["claimed_verified_sale"] = False
    payload["claimed_verification_status"] = "pending"
    payload = _materialize_price_per_sqft(payload)
    validation = validate_sale_records(pd.DataFrame([payload])).iloc[0]
    validation_status = str(validation["_validation_status"])
    reason = str(validation["_rejection_reason"] or "")
    payload["review_flags"] = str(validation["_review_flags"] or "")
    status = (
        "pending_verification"
        if validation_status == "pending_verification"
        else "duplicate"
        if validation_status == "duplicate"
        else "rejected"
    )
    database = Path(db_path or DATABASE_PATH)
    initialize_dataset_store(database)
    _create_backup_existing(database)
    record_id = uuid4().hex
    import_id = f"submission-{uuid4().hex[:12]}"

    try:
        with _connection(database) as connection:
            connection.execute("BEGIN IMMEDIATE")
            transaction_id = _transaction_id(payload).casefold()
            existing_matches = _active_records_by_id(connection).get(
                transaction_id, []
            )
            if existing_matches and status == "pending_verification":
                if any(
                    _signature(item["payload"]) == _signature(payload)
                    for item in existing_matches
                ):
                    status = "duplicate"
                    reason = "This transaction ID and record already exist in the persistent dataset."
                else:
                    status = "rejected"
                    reason = "Conflicting transaction ID already exists in the persistent dataset."
            payload["verification_status"] = (
                "pending" if status == "pending_verification" else status
            )
            record_id = _record_insert(
                connection,
                payload=payload,
                status=status,
                rejection_reason=reason,
                source_filename="authenticated user submission",
                source_row=None,
                import_id=import_id,
                actor=actor,
                record_id=record_id,
            )
            document_count = _store_evidence_documents(
                connection,
                record_id=record_id,
                documents=documents,
                actor=actor,
            )
            _audit(
                connection,
                actor=actor,
                action="submit_sale_record",
                transaction_id=_transaction_id(payload),
                record_id=record_id,
                details={
                    "status": status,
                    "reason": reason,
                    "evidence_document_count": document_count,
                    "evidence_sha256": [document[2] for document in documents],
                },
            )
    except (OSError, sqlite3.Error, ValueError, TypeError) as error:
        raise DatasetPersistenceError(
            f"Could not save the submitted transaction: {error}"
        ) from error
    return {
        "record_id": record_id,
        "status": status,
        "reason": reason,
        "evidence_document_count": document_count,
    }


def attach_evidence_documents(
    record_id: str,
    evidence_files: Iterable[Any],
    *,
    actor: str,
    db_path: str | os.PathLike[str] | None = None,
) -> int:
    """Attach administrator-reviewed documents to an existing pending transaction."""
    actor = _text(actor)
    if not actor:
        raise ValueError("An authenticated administrator is required.")
    documents = _prepare_evidence_uploads(evidence_files)
    database = Path(db_path or DATABASE_PATH)
    initialize_dataset_store(database)
    try:
        with _connection(database) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = _load_record(connection, record_id)
            if row is None or row["status"] != "pending_verification":
                raise ValueError("Evidence can only be attached to a pending transaction.")
            stored = _store_evidence_documents(
                connection,
                record_id=record_id,
                documents=documents,
                actor=actor,
            )
            _audit(
                connection,
                actor=actor,
                action="attach_transaction_evidence",
                transaction_id=row["transaction_id"],
                record_id=record_id,
                details={
                    "stored_document_count": stored,
                    "evidence_sha256": [document[2] for document in documents],
                },
            )
    except (OSError, sqlite3.Error) as error:
        raise DatasetPersistenceError(
            f"Could not attach transaction evidence: {error}"
        ) from error
    return stored


def get_evidence_documents(
    record_id: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    initialize_dataset_store(db_path)
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT document_id, filename, content_type, sha256, uploaded_by, uploaded_at
            FROM evidence_documents
            WHERE record_id = ?
            ORDER BY uploaded_at, document_id
            """,
            (record_id,),
        ).fetchall()
    return pd.DataFrame([dict(row) for row in rows])


def read_evidence_document(
    document_id: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[dict[str, Any], bytes]:
    initialize_dataset_store(db_path)
    with _connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT record_id, filename, content_type, sha256, uploaded_by,
                   uploaded_at, content
            FROM evidence_documents
            WHERE document_id = ?
            """,
            (document_id,),
        ).fetchone()
    if row is None:
        raise ValueError("The requested evidence document does not exist.")
    metadata = {
        key: row[key]
        for key in (
            "record_id",
            "filename",
            "content_type",
            "sha256",
            "uploaded_by",
            "uploaded_at",
        )
    }
    return metadata, bytes(row["content"])


def _signature(record: Mapping[str, Any]) -> str:
    comparable = {
        key: _text(value).casefold()
        for key, value in record.items()
        if key
        not in {
            "price_per_sqft",
            "verification_status",
            "verified_sale",
            "claimed_verified_sale",
            "review_flags",
        }
        and not key.startswith("_")
    }
    return json.dumps(comparable, sort_keys=True, ensure_ascii=False)


def _active_records_by_id(connection: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    rows = connection.execute(
        """
        SELECT transaction_id, payload_json, status
        FROM dataset_records
        WHERE status IN ('pending_verification', 'verified')
        """
    ).fetchall()
    indexed: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        transaction_id = str(row["transaction_id"]).strip().casefold()
        if transaction_id:
            indexed.setdefault(transaction_id, []).append(
                {
                    "payload": _deserialize_record(row["payload_json"]),
                    "status": row["status"],
                }
            )
    return indexed


def preview_csv_uploads(
    uploads: Iterable[Any],
    *,
    db_path: str | os.PathLike[str] | None = None,
    csv_path: str | os.PathLike[str] | None = None,
    now: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Parse and validate files without persisting or trusting their verification claims."""
    database = Path(db_path or DATABASE_PATH)
    initialize_dataset_store(database, csv_path)
    raw_frames: list[pd.DataFrame] = []
    filenames: list[str] = []
    errors: list[str] = []
    for upload in uploads:
        try:
            filename, content = _read_upload(upload)
            if not filename.lower().endswith(".csv"):
                errors.append(f"{filename}: Only CSV files are supported.")
                continue
            frame = pd.read_csv(
                BytesIO(content),
                dtype=str,
                keep_default_na=False,
            )
            filenames.append(filename)
            if frame.empty:
                errors.append(f"{filename}: The CSV contains no transaction rows.")
                continue
            frame = normalize_sale_columns(frame)
            frame["_source_filename"] = filename
            frame["_source_row"] = np.arange(2, len(frame) + 2)
            raw_frames.append(frame)
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            ValueError,
        ) as error:
            errors.append(f"{getattr(upload, 'name', 'CSV')}: {error}")
        except OSError as error:
            errors.append(f"{getattr(upload, 'name', 'CSV')}: Could not read file: {error}")

    if raw_frames:
        combined = pd.concat(raw_frames, ignore_index=True, sort=False)
        validation_input = combined.drop(
            columns=["_source_filename", "_source_row"],
            errors="ignore",
        )
        validated = validate_sale_records(validation_input, now=now)
        preview = combined.copy()
        preview["_validation_status"] = validated["_validation_status"].to_numpy()
        preview["_rejection_reason"] = validated["_rejection_reason"].to_numpy()
        preview["_review_flags"] = validated["_review_flags"].to_numpy()
    else:
        preview = pd.DataFrame(
            columns=[
                *CSV_COLUMNS,
                "_source_filename",
                "_source_row",
                "_validation_status",
                "_rejection_reason",
                "_review_flags",
            ]
        )

    with _connection(database) as connection:
        existing = _active_records_by_id(connection)
    preview_statuses: list[str] = []
    preview_reasons: list[str] = []
    seen_batch_ids: dict[str, list[int]] = {}
    for index, row in preview.iterrows():
        validation_status = str(row.get("_validation_status") or "invalid")
        reason = str(row.get("_rejection_reason") or "")
        transaction_id = _transaction_id(row.to_dict()).casefold()
        if transaction_id:
            seen_batch_ids.setdefault(transaction_id, []).append(index)

        if validation_status in {"duplicate", "conflicting_transaction_id"}:
            preview_status = "duplicate" if validation_status == "duplicate" else "rejected"
        elif validation_status in {"invalid", "outdated"}:
            preview_status = "rejected"
        else:
            preview_status = "pending_verification"
            if validation_status == "pending_verification":
                reason = "Awaiting administrator verification of transaction evidence."

        existing_matches = existing.get(transaction_id, []) if transaction_id else []
        if existing_matches and preview_status == "pending_verification":
            incoming = {
                key: value
                for key, value in row.to_dict().items()
                if not key.startswith("_")
            }
            if any(_signature(item["payload"]) == _signature(incoming) for item in existing_matches):
                preview_status = "duplicate"
                reason = "This transaction ID and record already exist in the persistent dataset."
            else:
                preview_status = "rejected"
                reason = "Conflicting transaction ID already exists in the persistent dataset."
        preview_statuses.append(preview_status)
        preview_reasons.append(reason)

    if len(preview):
        preview["_import_status"] = preview_statuses
        preview["_import_reason"] = preview_reasons

    statuses = preview.get("_import_status", pd.Series(dtype=str))
    summary = {
        "total_records": int(len(preview)),
        "pending_records": int(statuses.eq("pending_verification").sum()),
        "rejected_records": int(statuses.eq("rejected").sum()),
        "duplicate_records": int(statuses.eq("duplicate").sum()),
        "file_errors": errors,
        "filenames": filenames,
    }
    return {"records": preview, "summary": summary}


def _materialize_price_per_sqft(record: dict[str, Any]) -> dict[str, Any]:
    result = dict(record)
    if not _text(result.get("price_per_sqft")):
        price = result.get("price_inr", result.get("price"))
        area = result.get("built_up_area_sqft", result.get("built_up_sqft"))
        if _text(result.get("property_type")).casefold() in {
            "residential plot",
            "plot",
            "plot / land",
            "agricultural land",
            "farm land",
            "farmland",
        }:
            area = result.get(
                "land_area_sqft",
                result.get("plot_area_sqft", result.get("land_area")),
            )
        try:
            price_value = float(str(price).replace("₹", "").replace(",", "").strip())
            area_value = float(str(area).replace(",", "").strip())
        except (TypeError, ValueError, OverflowError):
            return result
        if np.isfinite(price_value) and np.isfinite(area_value) and area_value > 0:
            result["price_per_sqft"] = round(price_value / area_value, 2)
    return result


def import_csv_uploads(
    uploads: Iterable[Any],
    *,
    actor: str,
    db_path: str | os.PathLike[str] | None = None,
    csv_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Persist all uploaded rows; structurally valid rows remain pending review."""
    database = Path(db_path or DATABASE_PATH)
    initialize_dataset_store(database, csv_path)
    preview_result = preview_csv_uploads(
        uploads,
        db_path=database,
        csv_path=csv_path,
    )
    preview = preview_result["records"]
    summary = preview_result["summary"]
    import_id = f"import-{uuid4().hex[:12]}"
    _create_backup_existing(database)

    try:
        with _connection(database) as connection:
            connection.execute("BEGIN IMMEDIATE")
            current_existing = _active_records_by_id(connection)
            pending_count = rejected_count = duplicate_count = 0
            for _, row in preview.iterrows():
                record = {
                    key: _json_value(value)
                    for key, value in row.to_dict().items()
                    if not key.startswith("_")
                }
                record = normalize_sale_columns(pd.DataFrame([record])).iloc[0].to_dict()
                record = {
                    key: _json_value(value)
                    for key, value in record.items()
                    if not key.startswith("_")
                }
                record["review_flags"] = str(row.get("_review_flags") or "")
                transaction_id = _transaction_id(record).casefold()
                status = str(row.get("_import_status") or "rejected")
                reason = str(row.get("_import_reason") or "")
                existing_matches = current_existing.get(transaction_id, [])
                if existing_matches and status == "pending_verification":
                    if any(
                        _signature(item["payload"]) == _signature(record)
                        for item in existing_matches
                    ):
                        status = "duplicate"
                        reason = "This transaction already exists in the persistent dataset."
                    else:
                        status = "rejected"
                        reason = "Conflicting transaction ID already exists in the persistent dataset."
                record["claimed_verified_sale"] = record.get("verified_sale")
                record["claimed_verification_status"] = record.get(
                    "verification_status"
                )
                if status == "pending_verification":
                    record["verified_sale"] = False
                    record["verification_status"] = "pending"
                    record = _materialize_price_per_sqft(record)
                    pending_count += 1
                elif status == "duplicate":
                    record["verification_status"] = "duplicate"
                    duplicate_count += 1
                else:
                    record["verification_status"] = "rejected"
                    rejected_count += 1

                inserted_id = _record_insert(
                    connection,
                    payload=record,
                    status=status,
                    rejection_reason=reason,
                    source_filename=str(row.get("_source_filename") or ""),
                    source_row=(
                        int(row["_source_row"])
                        if _text(row.get("_source_row"))
                        else None
                    ),
                    import_id=import_id,
                    actor=actor,
                )
                _audit(
                    connection,
                    actor=actor,
                    action=f"import_{status}",
                    transaction_id=_transaction_id(record),
                    record_id=inserted_id,
                    details={
                        "import_id": import_id,
                        "source_filename": str(row.get("_source_filename") or ""),
                        "source_row": _json_value(row.get("_source_row")),
                        "reason": reason,
                    },
                )

            filenames = preview_result["summary"]["filenames"]
            errors = preview_result["summary"]["file_errors"]
            connection.execute(
                """
                INSERT INTO import_history (
                    import_id, filenames_json, total_rows, pending_rows,
                    rejected_rows, duplicate_rows, import_errors_json,
                    imported_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    import_id,
                    _serialize_record({"files": filenames}),
                    int(summary["total_records"]),
                    pending_count,
                    rejected_count,
                    duplicate_count,
                    json.dumps(errors, ensure_ascii=False),
                    actor,
                    _utc_now(),
                ),
            )
            _audit(
                connection,
                actor=actor,
                action="import_batch",
                details={
                    "import_id": import_id,
                    "filenames": filenames,
                    "total_records": summary["total_records"],
                    "pending_records": pending_count,
                    "rejected_records": rejected_count,
                    "duplicate_records": duplicate_count,
                    "file_errors": errors,
                },
            )
    except (OSError, sqlite3.Error, ValueError) as error:
        raise DatasetPersistenceError(f"Could not save uploaded transactions: {error}") from error

    return {
        **summary,
        "pending_records": pending_count,
        "rejected_records": rejected_count,
        "duplicate_records": duplicate_count,
        "import_id": import_id,
    }


def _load_record(connection: sqlite3.Connection, record_id: str) -> sqlite3.Row | None:
    return connection.execute(
        "SELECT * FROM dataset_records WHERE record_id = ?",
        (record_id,),
    ).fetchone()


def _verified_payloads(
    db_path: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    initialize_dataset_store(db_path)
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT record_id, transaction_id, payload_json FROM dataset_records
            WHERE status = 'verified'
            ORDER BY verified_at, transaction_id
            """
        ).fetchall()
    payloads = []
    for row in rows:
        payload = _deserialize_record(row["payload_json"])
        payload["verified_sale"] = True
        payload["verification_status"] = "verified"
        payload["transaction_id"] = row["transaction_id"]
        payload["land_visual_reviewed_by_admin"] = False
        payload["land_visual_observations"] = None
        payload["land_photo_ids"] = "[]"
        payload["land_photo_sha256s"] = "[]"
        payload["land_photo_association_status"] = ""
        with _connection(db_path) as connection:
            photos = connection.execute(
                """
                SELECT photo_id, sha256, analysis_json
                FROM land_transaction_photos
                WHERE record_id = ? AND association_status = 'approved'
                  AND analysis_json IS NOT NULL
                ORDER BY uploaded_at, photo_id
                """,
                (row["record_id"],),
            ).fetchall()
        analyses = []
        for photo in photos:
            try:
                analysis = _deserialize_record(photo["analysis_json"])
            except DatasetPersistenceError:
                continue
            if (
                analysis.get("source") == "openai_vision"
                and analysis.get("model_id")
            ):
                analyses.append((photo, analysis))
        if analyses:
            model_counts = pd.Series(
                [str(analysis["model_id"]) for _, analysis in analyses]
            ).value_counts()
            selected_model = str(model_counts.index[0])
            linked = [
                (photo, analysis)
                for photo, analysis in analyses
                if str(analysis["model_id"]) == selected_model
            ]
            from land_visual_valuation import validate_land_visual_observations

            normalized = [
                validate_land_visual_observations(analysis)
                for _, analysis in linked
            ]
            combined = normalized[0]
            combined_observations = combined["observations"]
            for other in normalized[1:]:
                for field, observation in other["observations"].items():
                    current = combined_observations[field]
                    if (
                        observation.get("observable")
                        and (
                            not current.get("observable")
                            or observation.get("confidence", 0)
                            > current.get("confidence", 0)
                        )
                    ):
                        combined_observations[field] = observation
            unknown_fields = [
                field
                for field, observation in combined_observations.items()
                if not observation.get("observable")
            ]
            combined["observations"] = combined_observations
            combined["unknown_fields"] = unknown_fields
            combined["source"] = "openai_vision"
            combined["model_id"] = selected_model
            combined["quality_score"] = min(
                float(analysis.get("quality_score") or 0)
                for _, analysis in linked
            )
            payload["land_visual_observations"] = _serialize_record(combined)
            payload["land_visual_reviewed_by_admin"] = True
            payload["land_photo_ids"] = json.dumps(
                [photo["photo_id"] for photo, _ in linked],
                ensure_ascii=False,
            )
            payload["land_photo_sha256s"] = json.dumps(
                [photo["sha256"] for photo, _ in linked],
                ensure_ascii=False,
            )
            payload["land_photo_association_status"] = "approved"
        payloads.append(_materialize_price_per_sqft(payload))
    return payloads


def save_visual_land_model_candidate(
    model: Mapping[str, Any],
    *,
    actor: str,
    db_path: str | os.PathLike[str] | None = None,
) -> str:
    """Persist only a model that passed both chronological quality gates."""
    actor = _text(actor)
    if not actor:
        raise ValueError("An authenticated administrator is required.")
    validation = model.get("validation")
    if (
        not model.get("validated")
        or not model.get("approval_eligible")
        or not isinstance(validation, Mapping)
        or not validation.get("validation_passed")
        or not validation.get("test_passed")
    ):
        raise ValueError(
            "Only a model that passes chronological validation and unseen testing "
            "can be submitted for administrator approval."
        )
    model_record_id = uuid4().hex
    initialize_dataset_store(db_path)
    try:
        with _connection(db_path) as connection:
            connection.execute(
                """
                INSERT INTO visual_land_models (
                    model_record_id, artifact_json, status, created_by, created_at
                ) VALUES (?, ?, 'pending_approval', ?, ?)
                """,
                (model_record_id, _serialize_record(model), actor, _utc_now()),
            )
            _audit(
                connection,
                actor=actor,
                action="submit_visual_land_model",
                record_id=model_record_id,
                details={
                    "model_id": model.get("model_id"),
                    "dataset_records": validation.get("dataset_records"),
                    "test_records": validation.get("holdout_records"),
                },
            )
    except sqlite3.Error as error:
        raise DatasetPersistenceError(
            f"Could not save the validated image model: {error}"
        ) from error
    return model_record_id


def get_visual_land_models(
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    initialize_dataset_store(db_path)
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT model_record_id, artifact_json, status, created_by, created_at,
                   reviewed_by, reviewed_at, decision_reason
            FROM visual_land_models
            ORDER BY created_at DESC, model_record_id DESC
            """
        ).fetchall()
    result = []
    for row in rows:
        artifact = _deserialize_record(row["artifact_json"])
        validation = artifact.get("validation", {})
        test = validation.get("test", {})
        result.append(
            {
                "model_record_id": row["model_record_id"],
                "model_id": artifact.get("model_id"),
                "status": row["status"],
                "created_by": row["created_by"],
                "created_at": row["created_at"],
                "reviewed_by": row["reviewed_by"],
                "reviewed_at": row["reviewed_at"],
                "decision_reason": row["decision_reason"],
                "dataset_records": validation.get("dataset_records"),
                "training_records": validation.get("training_records"),
                "validation_records": validation.get("validation", {}).get("records"),
                "test_records": validation.get("holdout_records"),
                "test_baseline_mae_inr": test.get("baseline", {}).get("mae_inr"),
                "test_image_mae_inr": test.get("image_model", {}).get("mae_inr"),
                "test_mae_improvement_pct": test.get("mae_improvement_pct"),
                "validation": validation,
            }
        )
    return pd.DataFrame(result)


def approve_visual_land_model(
    model_record_id: str,
    *,
    actor: str,
    reason: str,
    db_path: str | os.PathLike[str] | None = None,
) -> None:
    actor, reason = _text(actor), _text(reason)
    if not actor or not reason:
        raise ValueError("An administrator and an approval rationale are required.")
    initialize_dataset_store(db_path)
    reviewed_at = _utc_now()
    try:
        with _connection(db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT artifact_json, status FROM visual_land_models
                WHERE model_record_id = ?
                """,
                (model_record_id,),
            ).fetchone()
            if row is None or row["status"] != "pending_approval":
                raise ValueError("Only a pending validated image model can be approved.")
            artifact = _deserialize_record(row["artifact_json"])
            validation = artifact.get("validation", {})
            if (
                not artifact.get("validated")
                or not artifact.get("approval_eligible")
                or not validation.get("validation_passed")
                or not validation.get("test_passed")
            ):
                raise ValueError("The model no longer satisfies production approval criteria.")
            connection.execute(
                """
                UPDATE visual_land_models
                SET status = 'superseded', decision_reason = ?
                WHERE status = 'approved'
                """,
                (f"Superseded by {model_record_id}",),
            )
            connection.execute(
                """
                UPDATE visual_land_models
                SET status = 'approved', reviewed_by = ?, reviewed_at = ?,
                    decision_reason = ?
                WHERE model_record_id = ?
                """,
                (actor, reviewed_at, reason, model_record_id),
            )
            _audit(
                connection,
                actor=actor,
                action="approve_visual_land_model",
                record_id=model_record_id,
                details={
                    "model_id": artifact.get("model_id"),
                    "reason": reason,
                    "validation": validation,
                },
            )
    except sqlite3.Error as error:
        raise DatasetPersistenceError(
            f"Could not approve the image valuation model: {error}"
        ) from error


def reject_visual_land_model(
    model_record_id: str,
    *,
    actor: str,
    reason: str,
    db_path: str | os.PathLike[str] | None = None,
) -> None:
    actor, reason = _text(actor), _text(reason)
    if not actor or not reason:
        raise ValueError("An administrator and rejection rationale are required.")
    initialize_dataset_store(db_path)
    try:
        with _connection(db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                """
                UPDATE visual_land_models
                SET status = 'rejected', reviewed_by = ?, reviewed_at = ?,
                    decision_reason = ?
                WHERE model_record_id = ? AND status = 'pending_approval'
                """,
                (actor, _utc_now(), reason, model_record_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("Only a pending image model can be rejected.")
            _audit(
                connection,
                actor=actor,
                action="reject_visual_land_model",
                record_id=model_record_id,
                details={"reason": reason},
            )
    except sqlite3.Error as error:
        raise DatasetPersistenceError(
            f"Could not reject the image valuation model: {error}"
        ) from error


def get_approved_visual_land_model(
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any] | None:
    initialize_dataset_store(db_path)
    with _connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT model_record_id, artifact_json, reviewed_by, reviewed_at,
                   decision_reason
            FROM visual_land_models
            WHERE status = 'approved'
            ORDER BY reviewed_at DESC, model_record_id DESC
            LIMIT 1
            """
        ).fetchone()
    if row is None:
        return None
    artifact = _deserialize_record(row["artifact_json"])
    if (
        not artifact.get("validated")
        or not artifact.get("approval_eligible")
        or not artifact.get("validation", {}).get("test_passed")
    ):
        return None
    return {
        "model_record_id": row["model_record_id"],
        "model": artifact,
        "approved_by": row["reviewed_by"],
        "approved_at": row["reviewed_at"],
        "approval_reason": row["decision_reason"],
    }


def get_verified_sales_dataframe(
    db_path: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Return only administrator-approved verified records for model training."""
    payloads = _verified_payloads(db_path)
    if not payloads:
        return pd.DataFrame(columns=CSV_COLUMNS)
    records = normalize_sale_columns(pd.DataFrame(payloads))
    validation = validate_sale_records(records)
    return records.loc[validation["_validation_status"].eq("valid")].reset_index(drop=True)


def _verified_csv_bytes(
    db_path: str | os.PathLike[str] | None = None,
) -> bytes:
    records = get_verified_sales_dataframe(db_path)
    columns = list(dict.fromkeys([*CSV_COLUMNS, *records.columns]))
    records = records.reindex(columns=columns)
    return records.to_csv(index=False).encode("utf-8-sig")


def _backup_csv_before_write(csv_path: Path, database: Path) -> None:
    if csv_path.is_file():
        backup_directory = _backup_path_for(database)
        backup_directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        shutil.copy2(
            csv_path,
            backup_directory / f"properties-{timestamp}.csv",
        )


def export_verified_csv(
    *,
    db_path: str | os.PathLike[str] | None = None,
    csv_path: str | os.PathLike[str] | None = None,
    write_file: bool = False,
) -> bytes:
    """Export approved sales separately from the properties.csv demo dataset."""
    database = Path(db_path or DATABASE_PATH)
    destination = Path(csv_path or VERIFIED_EXPORT_PATH)
    content = _verified_csv_bytes(database)
    if not write_file:
        return content

    initialize_dataset_store(database)
    _backup_csv_before_write(destination, database)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, destination)
    except OSError as error:
        if temporary_path:
            temporary_path.unlink(missing_ok=True)
        raise DatasetPersistenceError(
            f"Verified transactions are stored, but properties.csv could not be refreshed: {error}"
        ) from error
    return content


def approve_transaction(
    record_id: str,
    *,
    actor: str,
    db_path: str | os.PathLike[str] | None = None,
    csv_path: str | os.PathLike[str] | None = None,
) -> None:
    """Approve a pending record only after the administrator has reviewed its evidence."""
    database = Path(db_path or DATABASE_PATH)
    destination = Path(csv_path or VERIFIED_EXPORT_PATH)
    initialize_dataset_store(database)
    with _connection(database) as connection:
        row = _load_record(connection, record_id)
        if row is None:
            raise ValueError("The selected transaction no longer exists.")
        if row["status"] != "pending_verification":
            raise ValueError("Only pending transactions can be verified.")
        payload = _deserialize_record(row["payload_json"])
        transaction_id = _transaction_id(payload)
        duplicate = connection.execute(
            """
            SELECT record_id FROM dataset_records
            WHERE transaction_id = ? AND status = 'verified' AND record_id != ?
            """,
            (transaction_id, record_id),
        ).fetchone()
        if duplicate:
            raise ValueError(
                "Another verified transaction already uses this transaction ID."
            )

    payload["verified_sale"] = True
    payload["verification_status"] = "verified"
    payload = _materialize_price_per_sqft(payload)
    validation = validate_sale_records(pd.DataFrame([payload])).iloc[0]
    if validation["_validation_status"] != "valid":
        raise ValueError(
            "Transaction cannot be verified until corrected: "
            + str(validation["_rejection_reason"])
        )

    _create_backup_existing(database)
    verified_at = _utc_now()
    try:
        with _connection(database) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = _load_record(connection, record_id)
            if row is None or row["status"] != "pending_verification":
                raise ValueError("The transaction status changed; refresh and review again.")
            evidence_count = connection.execute(
                "SELECT COUNT(*) FROM evidence_documents WHERE record_id = ?",
                (record_id,),
            ).fetchone()[0]
            if not evidence_count:
                raise ValueError(
                    "Attach and review at least one supporting document before approval."
                )
            photo_rows = connection.execute(
                """
                SELECT association_status, analysis_json
                FROM land_transaction_photos
                WHERE record_id = ?
                """,
                (record_id,),
            ).fetchall()
            if any(photo["association_status"] == "pending_review" for photo in photo_rows):
                raise ValueError(
                    "Review every linked plot photograph as a transaction match or "
                    "reject the association before approving the sale."
                )
            approved_photos = [
                photo for photo in photo_rows
                if photo["association_status"] == "approved"
            ]
            if any(not photo["analysis_json"] for photo in approved_photos):
                raise ValueError(
                    "Run and store structured AI analysis for every approved plot "
                    "photograph before approving its transaction."
                )
            payload["land_visual_reviewed_by_admin"] = bool(approved_photos)
            duplicate = connection.execute(
                """
                SELECT record_id FROM dataset_records
                WHERE transaction_id = ? AND status = 'verified' AND record_id != ?
                """,
                (transaction_id, record_id),
            ).fetchone()
            if duplicate:
                raise ValueError(
                    "Another verified transaction already uses this transaction ID."
                )
            connection.execute(
                """
                UPDATE dataset_records
                SET payload_json = ?, status = 'verified', rejection_reason = '',
                    verified_by = ?, verified_at = ?, rejected_by = NULL,
                    rejected_at = NULL, updated_at = ?
                WHERE record_id = ?
                """,
                (
                    _serialize_record(payload),
                    actor,
                    verified_at,
                    verified_at,
                    record_id,
                ),
            )
            _audit(
                connection,
                actor=actor,
                action="verify_transaction",
                transaction_id=transaction_id,
                record_id=record_id,
                details={
                    "source": payload.get("source"),
                    "verification_reference": payload.get("verification_reference"),
                },
            )
    except (sqlite3.Error, OSError) as error:
        raise DatasetPersistenceError(f"Could not verify the transaction: {error}") from error
    export_verified_csv(
        db_path=database,
        csv_path=destination,
        write_file=True,
    )


def reject_transaction(
    record_id: str,
    *,
    actor: str,
    reason: str,
    db_path: str | os.PathLike[str] | None = None,
) -> None:
    reason = reason.strip()
    if not reason:
        raise ValueError("Enter a reason before rejecting a transaction.")
    database = Path(db_path or DATABASE_PATH)
    initialize_dataset_store(database)
    _create_backup_existing(database)
    rejected_at = _utc_now()
    try:
        with _connection(database) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = _load_record(connection, record_id)
            if row is None or row["status"] != "pending_verification":
                raise ValueError("Only pending transactions can be rejected.")
            connection.execute(
                """
                UPDATE dataset_records
                SET status = 'rejected', rejection_reason = ?, rejected_by = ?,
                    rejected_at = ?, updated_at = ?
                WHERE record_id = ?
                """,
                (reason, actor, rejected_at, rejected_at, record_id),
            )
            _audit(
                connection,
                actor=actor,
                action="reject_transaction",
                transaction_id=row["transaction_id"],
                record_id=record_id,
                details={"reason": reason},
            )
    except sqlite3.Error as error:
        raise DatasetPersistenceError(f"Could not reject the transaction: {error}") from error


def remove_duplicate_records(
    record_ids: Iterable[str],
    *,
    actor: str,
    db_path: str | os.PathLike[str] | None = None,
) -> int:
    selected = list(dict.fromkeys(str(value) for value in record_ids))
    if not selected:
        return 0
    database = Path(db_path or DATABASE_PATH)
    initialize_dataset_store(database)
    _create_backup_existing(database)
    removed = 0
    try:
        with _connection(database) as connection:
            connection.execute("BEGIN IMMEDIATE")
            for record_id in selected:
                row = _load_record(connection, record_id)
                if row is None or row["status"] != "duplicate":
                    continue
                connection.execute(
                    "DELETE FROM dataset_records WHERE record_id = ?",
                    (record_id,),
                )
                _audit(
                    connection,
                    actor=actor,
                    action="remove_duplicate",
                    transaction_id=row["transaction_id"],
                    record_id=record_id,
                )
                removed += 1
    except sqlite3.Error as error:
        raise DatasetPersistenceError(f"Could not remove duplicate records: {error}") from error
    return removed


def get_dataset_records(
    status: str | None = None,
    *,
    submitted_by: str | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    initialize_dataset_store(db_path)
    query = "SELECT * FROM dataset_records"
    filters = []
    parameters: list[Any] = []
    if status:
        filters.append("status = ?")
        parameters.append(status)
    if submitted_by:
        filters.append("imported_by = ?")
        parameters.append(submitted_by)
    if filters:
        query += " WHERE " + " AND ".join(filters)
    query += " ORDER BY imported_at DESC, source_filename, source_row"
    with _connection(db_path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    records = []
    for row in rows:
        item = {
            "record_id": row["record_id"],
            "transaction_id": row["transaction_id"],
            "status": row["status"],
            "rejection_reason": row["rejection_reason"],
            "source_filename": row["source_filename"],
            "source_row": row["source_row"],
            "imported_by": row["imported_by"],
            "imported_at": row["imported_at"],
            "verified_by": row["verified_by"],
            "verified_at": row["verified_at"],
            "rejected_by": row["rejected_by"],
            "rejected_at": row["rejected_at"],
            **_deserialize_record(row["payload_json"]),
        }
        records.append(item)
    return pd.DataFrame(records)


def get_import_history(
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    initialize_dataset_store(db_path)
    with _connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM import_history ORDER BY created_at DESC"
        ).fetchall()
    return pd.DataFrame(
        [
            {
                **dict(row),
                "filenames": ", ".join(
                    json.loads(row["filenames_json"]).get("files", [])
                ),
                "import_errors": "; ".join(
                    json.loads(row["import_errors_json"])
                ),
            }
            for row in rows
        ]
    )


def get_audit_history(
    *,
    db_path: str | os.PathLike[str] | None = None,
    limit: int = 500,
) -> pd.DataFrame:
    initialize_dataset_store(db_path)
    with _connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM dataset_audit ORDER BY audit_id DESC LIMIT ?",
            (max(1, min(int(limit), 5000)),),
        ).fetchall()
    return pd.DataFrame(
        [
            {
                **dict(row),
                "details": json.loads(row["details_json"]),
            }
            for row in rows
        ]
    )


def get_dataset_dashboard(
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    all_records = get_dataset_records(db_path=db_path)
    if all_records.empty:
        status_counts: dict[str, int] = {}
    else:
        status_counts = {
            str(status): int(count)
            for status, count in all_records["status"].value_counts().items()
        }
    verified = get_verified_sales_dataframe(db_path)
    verified_statuses = validate_sale_records(verified)["_validation_status"]
    valid_count = int(verified_statuses.eq("valid").sum())
    normalized_all = normalize_sale_columns(all_records) if not all_records.empty else all_records
    tracked_fields = (
        "state",
        "district",
        "taluk",
        "city",
        "locality",
        "pincode",
        "built_up_area_sqft",
        "carpet_area_sqft",
        "land_area_sqft",
        "construction_quality",
        "condition",
        "furnishing",
        "parking_spaces",
    )
    missing_field_counts = {
        field: (
            int(
                normalized_all.get(
                    field,
                    pd.Series(index=normalized_all.index, dtype=object),
                )
                .isna()
                .sum()
                + normalized_all.get(
                    field,
                    pd.Series(index=normalized_all.index, dtype=object),
                )
                .astype(str)
                .str.strip()
                .eq("")
                .sum()
            )
            if not normalized_all.empty
            else 0
        )
        for field in tracked_fields
    }
    district_coverage = (
        verified["district"].value_counts().astype(int).to_dict()
        if not verified.empty and "district" in verified
        else {}
    )
    karnataka_district_coverage = {
        district: int(district_coverage.get(district, 0))
        for district in KARNATAKA_DISTRICT_NAMES
    }
    property_type_coverage = (
        verified["property_type"].value_counts().astype(int).to_dict()
        if not verified.empty and "property_type" in verified
        else {}
    )
    rejected_reasons = (
        all_records["rejection_reason"].fillna("").astype(str)
        if not all_records.empty
        else pd.Series(dtype=str)
    )
    outdated_count = int(
        rejected_reasons.str.contains(
            r"outdated|more than five years|future|date is missing or invalid",
            case=False,
            regex=True,
        ).sum()
    )
    inr_count = (
        int(
            all_records.get("currency", pd.Series(dtype=str))
            .astype(str)
            .str.strip()
            .str.upper()
            .eq("INR")
            .sum()
        )
        if not all_records.empty
        else 0
    )
    pending_count = status_counts.get("pending_verification", 0)
    approved_count = status_counts.get("verified", 0)
    rejected_count = status_counts.get("rejected", 0)
    duplicate_count = status_counts.get("duplicate", 0)
    remaining = max(0, MIN_TRAINING_RECORDS - valid_count)
    return {
        "total_records": int(len(all_records)),
        "submitted_records": int(len(all_records)),
        "approved_records": approved_count,
        "valid_records": valid_count,
        "invalid_records": rejected_count,
        "rejected_records": rejected_count,
        "duplicate_records": duplicate_count,
        "outdated_records": outdated_count,
        "unverified_records": pending_count,
        "pending_records": pending_count,
        "inr_records": inr_count,
        "district_coverage": district_coverage,
        "districts_covered": len(district_coverage),
        "karnataka_district_coverage": karnataka_district_coverage,
        "karnataka_districts_covered": sum(
            count > 0 for count in karnataka_district_coverage.values()
        ),
        "property_type_coverage": property_type_coverage,
        "missing_field_counts": missing_field_counts,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "required_records": MIN_TRAINING_RECORDS,
        "remaining_records": remaining,
        "ready": valid_count >= MIN_TRAINING_RECORDS,
        "status": (
            "Ready for model training"
            if valid_count >= MIN_TRAINING_RECORDS
            else "Insufficient verified records"
        ),
    }


def restore_dataset_backup(
    backup_bytes: bytes,
    *,
    actor: str,
    db_path: str | os.PathLike[str] | None = None,
    csv_path: str | os.PathLike[str] | None = None,
) -> None:
    """Restore a valid database snapshot after automatically backing up current data."""
    database = Path(db_path or DATABASE_PATH)
    destination = Path(csv_path or VERIFIED_EXPORT_PATH)
    initialize_dataset_store(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=database.parent,
            prefix=".restore-property-sales-",
            suffix=".sqlite3",
            delete=False,
        ) as file:
            file.write(backup_bytes)
            file.flush()
            os.fsync(file.fileno())
            temporary = Path(file.name)
        candidate = sqlite3.connect(temporary)
        try:
            integrity = candidate.execute("PRAGMA integrity_check").fetchone()
            tables = {
                row[0]
                for row in candidate.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        finally:
            candidate.close()
        if not integrity or integrity[0] != "ok" or not _DB_TABLES.issubset(tables):
            raise ValueError("The uploaded backup is not a valid property dataset database.")

        _create_backup_existing(database)
        os.replace(temporary, database)
        temporary = None
        with _connection(database) as connection:
            _audit(
                connection,
                actor=actor,
                action="restore_database_backup",
                details={"source": "administrator-uploaded SQLite backup"},
            )
        export_verified_csv(
            db_path=database,
            csv_path=destination,
            write_file=True,
        )
    except (OSError, sqlite3.Error) as error:
        raise DatasetPersistenceError(f"Could not restore the dataset backup: {error}") from error
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
