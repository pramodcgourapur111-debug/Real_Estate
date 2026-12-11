"""Branded evidence-first PDF appraisal report generation."""

from __future__ import annotations

from io import BytesIO
import logging
from typing import Any, Mapping
import html
import math

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as PdfImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from pdf_formatting import format_currency, format_number, format_percent, format_date


logger = logging.getLogger(__name__)


def _table(rows: list[list[Any]]) -> Table:
    table = Table(rows, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def generate_client_appraisal_pdf(
    *,
    property_details: Mapping[str, Any] | None = None,
    lower_bound_inr: Any = None,
    upper_bound_inr: Any = None,
    confidence_pct: Any = None,
    contributions: list[Mapping[str, Any]] | None = None,
    comps: list[Mapping[str, Any]] | None = None,
    acquisition: Mapping[str, Any] | None = None,
    photos: list[Mapping[str, Any]] | None = None,
) -> bytes:
    lower_number = _valid_optional_number(lower_bound_inr)
    upper_number = _valid_optional_number(upper_bound_inr)
    confidence_number = _valid_optional_number(confidence_pct)
    if lower_number is not None and lower_number < 0:
        raise ValueError("Report valuation lower bound cannot be negative.")
    if (
        lower_number is not None
        and upper_number is not None
        and upper_number < lower_number
    ):
        raise ValueError("Report valuation band is invalid.")
    if confidence_number is not None and not 0 <= confidence_number <= 100:
        raise ValueError("Report valuation band or confidence is invalid.")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="EstateTitle", parent=styles["Title"], textColor=colors.HexColor("#0F172A")))
    comparable_rows = [
        [
            html.escape(_display_value(item.get("Locality"))),
            html.escape(_display_value(item.get("BHK"))),
            (
                f"{format_number(item.get('Carpet Area (sq.ft.)'))} "
                f"({html.escape(_display_value(item.get('Area Basis', 'area')))})"
            ),
            html.escape(format_date(item.get("Sale Date"))),
            html.escape(format_currency(item.get("Verified Price (INR)"))),
            html.escape(format_currency(item.get("Rate (₹/sq.ft.)"))),
        ]
        for item in (comps or [])[:3]
    ]
    if not comparable_rows:
        comparable_rows = [["No approved comparable transactions", "", "", "", "", ""]]
    story = [
        Paragraph("AI ESTATE | Client Appraisal Report", styles["EstateTitle"]),
        Paragraph(
            "Evidence-first estimate from administrator-approved recent INR sales. "
            "The local evidence score is heuristic, not a calibrated probability. "
            "Not a certified appraisal, guarantee, offer, or investment advice.",
            styles["BodyText"],
        ),
        Spacer(1, 0.16 * inch),
        Paragraph(
            f"<b>Estimated band:</b> {html.escape(format_currency(lower_number))} - "
            f"{html.escape(format_currency(upper_number))}"
            f"<br/><b>Local comparable evidence score:</b> "
            f"{html.escape(format_percent(confidence_number))}",
            styles["Heading2"],
        ),
        Spacer(1, 0.12 * inch),
        Paragraph("Property specifications", styles["Heading2"]),
        _table(
            [["Field", "Value"]]
            + [
                [
                    html.escape(str(key)),
                    html.escape(_display_value(value)),
                ]
                for key, value in (property_details or {}).items()
            ]
        ),
        Spacer(1, 0.12 * inch),
        Paragraph("SHAP feature impact (INR; model-specific, not causal)", styles["Heading2"]),
        _table(
            [["Feature", "Impact (INR)"]]
            + [
                [
                    html.escape(str(item.get("feature", ""))),
                    _format_signed_number(item.get("impact_inr")),
                ]
                for item in (contributions or [])[:12]
            ]
        ),
        Spacer(1, 0.12 * inch),
        Paragraph("Approved comparable transactions", styles["Heading2"]),
        _table(
            [["Locality", "BHK", "Area", "Sale date", "Verified price", "Rate (INR/sq.ft.)"]]
            + comparable_rows
        ),
    ]
    story.extend(
        [
            Spacer(1, 0.12 * inch),
            Paragraph("Buyer acquisition-cost estimate", styles["Heading2"]),
        ]
    )
    if acquisition:
        story.extend(
            [
                _table(
                    [["Cost item", "Amount / rate"]]
                    + [
                        ["State / region", html.escape(str(acquisition.get("state", "Not provided")))],
                        ["Construction status", html.escape(str(acquisition.get("status", "Not provided")))],
                    ]
                    + [
                        [key.replace("_", " ").title(), html.escape(format_currency(acquisition[key]))]
                        for key in ("base_price_inr", "stamp_duty_inr", "registration_inr", "gst_inr", "total_inr")
                        if key in acquisition
                    ]
                ),
                Paragraph(
                    "Tax and registration amounts use rates entered and confirmed by the user; "
                    "verify current state rules with official sources.",
                    styles["BodyText"],
                ),
            ]
        )
    else:
        story.append(
            Paragraph(
                "Not calculated: applicable state stamp-duty and registration rates "
                "were not confirmed by the user.",
                styles["BodyText"],
            )
        )
    if photos:
        story.extend([Spacer(1, 0.12 * inch), Paragraph("Supplemental photos", styles["Heading2"])])
        cells = []
        for photo in photos[:4]:
            content = photo.get("content")
            if content:
                try:
                    image = PdfImage(
                        BytesIO(content),
                        width=2.2 * inch,
                        height=1.45 * inch,
                        kind="proportional",
                    )
                except (OSError, TypeError, ValueError):
                    logger.warning("Skipping unreadable supplemental PDF photo.")
                else:
                    cells.append(
                        [
                            image,
                            Paragraph(
                                "Generic image evidence only; not a condition inspection.",
                                styles["BodyText"],
                            ),
                        ]
                    )
        if cells:
            story.append(Table(cells, colWidths=[2.5 * inch, 3.5 * inch]))
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="AI Estate Client Appraisal",
    )
    try:
        document.build(story)
    except Exception:
        logger.exception("Could not build client appraisal PDF.")
        raise
    return buffer.getvalue()


def _valid_optional_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _display_value(value: Any) -> str:
    if value is None:
        return "Not available"
    text = str(value).strip()
    if not text or text.casefold() in {"none", "null", "nan", "nat", "<na>"}:
        return "Not available"
    return text


def _format_signed_number(value: Any) -> str:
    number = _valid_optional_number(value)
    return f"{number:+,.0f}" if number is not None else "Not available"
