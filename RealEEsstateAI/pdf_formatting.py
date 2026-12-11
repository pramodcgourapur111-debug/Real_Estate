"""Safe scalar formatting helpers shared by generated valuation PDFs."""

from __future__ import annotations

from datetime import date, datetime
import math
from typing import Any


NOT_AVAILABLE = "Not available"


def numeric_value(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        if not str(value).strip():
            return None
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def format_number(value: Any, spec: str = ",.0f") -> str:
    number = numeric_value(value)
    return format(number, spec) if number is not None else NOT_AVAILABLE


def format_currency(value: Any, *, currency: str = "INR") -> str:
    number = numeric_value(value)
    if number is None:
        return NOT_AVAILABLE
    if currency == "INR":
        return f"INR {number:,.0f}"
    if currency == "USD":
        return f"USD {number:,.2f}"
    return f"{currency} {number:,.2f}"


def format_percent(value: Any, spec: str = ".1f") -> str:
    number = numeric_value(value)
    return f"{number:{spec}}%" if number is not None else NOT_AVAILABLE


def format_date(value: Any) -> str:
    if value is None:
        return NOT_AVAILABLE
    if isinstance(value, (datetime, date)):
        return value.strftime("%Y-%m-%d")
    text = str(value).strip()
    if not text or text.casefold() in {"nat", "nan", "none", "null"}:
        return NOT_AVAILABLE
    return text
