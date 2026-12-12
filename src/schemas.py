"""Pydantic models (receipt, expense, monthly summary) and small pure helpers."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from typing import Literal, get_args

from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

Category = Literal[
    "Groceries",
    "Cafes and restaurants",
    "Transport",
    "Health",
    "Home and household",
    "Clothing",
    "Entertainment",
    "Subscriptions and telecom",
    "Other",
]
CATEGORIES: tuple[str, ...] = get_args(Category)

_DATE_FORMATS = ("%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%y", "%d/%m/%y")


def normalize_date(value: str | None) -> str | None:
    """Convert a date to ISO 'YYYY-MM-DD'; None if the format is not recognized."""
    if not value:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10]).isoformat()
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def month_bounds(year_month: str | None = None, *, today: date | None = None) -> tuple[date, date]:
    """First and last day of a month. Format 'YYYY-MM'; None means the current month."""
    if year_month:
        text = year_month.strip()
        parts = text.split("-")
        if len(parts) != 2 or len(parts[0]) != 4 or not text.replace("-", "").isdigit():
            raise ValueError(
                f"Invalid month format {year_month!r}: expected 'YYYY-MM', e.g. '2025-06'"
            )
        year, month = int(parts[0]), int(parts[1])
        if not 1 <= month <= 12:
            raise ValueError(f"Month number must be between 1 and 12, got {month}")
        start = date(year, month, 1)
    else:
        start = (today or date.today()).replace(day=1)
    if start.month == 12:
        next_month = date(start.year + 1, 1, 1)
    else:
        next_month = date(start.year, start.month + 1, 1)
    return start, next_month - timedelta(days=1)


def parse_float(value: object) -> float | None:
    """Carefully turn a Sheets cell value into a number (or None)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("\u00a0", "").replace(" ", "")
    if not text:
        return None
    text = text.replace(",", ".")
    if text.count(".") > 1 or text.count("-") > 1:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def money(amount: float) -> str:
    """Human-friendly amount: 1500.0 -> '1500', 1234.5 -> '1234.5'."""
    if amount == int(amount):
        return str(int(amount))
    return f"{amount:.2f}".rstrip("0").rstrip(".")


class ReceiptExtraction(BaseModel):
    """Structured receipt recognition result (used with with_structured_output)."""

    is_readable: bool = Field(
        description=(
            "true — the receipt is readable: the total and the point of the purchase "
            "are visible. false — heavy blur, the total is cut off, or it is not a receipt."
        )
    )
    unreadable_reason: str | None = Field(
        default=None,
        description=(
            "Short reason why the receipt is unreadable "
            "(required when is_readable=false)."
        ),
    )
    date: str | None = Field(
        default=None,
        description=(
            "Date from the receipt in YYYY-MM-DD format. If the date is not visible — null."
        ),
    )
    merchant: str | None = Field(
        default=None,
        description=(
            "Store or service name in Latin script: transliterate the printed name "
            "or use the common English name (for example, 'Yerevan City' for "
            "'Երևան Սիթի')."
        ),
    )
    total_amount: float | None = Field(
        default=None,
        description="Final (TOTAL) receipt amount, a number. Not a subtotal and not the change.",
    )
    currency: str = Field(
        default="AMD",
        description=(
            "Currency code from the receipt: AMD, RUB, USD, EUR, etc. "
            "If not visible but the amounts are in Armenian drams — AMD."
        ),
    )
    category: Category = Field(
        description="Expense category from the fixed list (for an unreadable receipt — 'Other').",
    )
    items_summary: str | None = Field(
        description=(
            "REQUIRED — never omit this field: the full list of purchased items "
            "with prices, translated into English, items separated by '; '. "
            "Include quantity or weight when printed; include delivery and service "
            "lines if they are part of the total. Example: 'chicken mince 0.896 kg "
            "— 2190; sour cream 400g — 820; plastic bag — 50; delivery — 100'. "
            "null is allowed only when the receipt is unreadable."
        ),
    )

    @field_validator("date")
    @classmethod
    def _normalize_date(cls, value: str | None) -> str | None:
        return normalize_date(value)

    @model_validator(mode="after")
    def _guard(self) -> ReceiptExtraction:
        """A receipt without a total is not recognized — do not let empty data through."""
        # The two strings below are user-facing (shown in the bot's reply).
        if self.is_readable and self.total_amount is None:
            self.is_readable = False
            self.unreadable_reason = (
                self.unreadable_reason or "the total amount could not be determined"
            )
        if not self.is_readable and not self.unreadable_reason:
            self.unreadable_reason = "the receipt is unreadable"
        return self


class Expense(BaseModel):
    """One row of the expense journal in Google Sheets."""

    row_index: int | None = None
    worksheet: str | None = None  # month tab title, e.g. 'December 2026'
    date: date
    merchant: str
    category: str
    amount: float
    currency: str
    items_summary: str = ""
    source: str = "photo"
    # Telegram file_unique_id: the same photo always yields the same value.
    # Empty for text-entered expenses and for rows saved before this column existed.
    receipt_id: str = ""

    def as_row(self) -> list[object]:
        """A row for append_rows:
        Date, Merchant, Category, Amount, Currency, Items, Source, ReceiptID."""
        return [
            self.date.isoformat(),
            self.merchant,
            self.category,
            self.amount,
            self.currency,
            self.items_summary,
            self.source,
            self.receipt_id,
        ]

    def as_dict(self) -> dict[str, object]:
        """A compact form for the agent's JSON tools."""
        return {
            "date": self.date.isoformat(),
            "merchant": self.merchant,
            "category": self.category,
            "amount": round(self.amount, 2),
            "currency": self.currency,
            "items": self.items_summary,
            "source": self.source,
        }

    @classmethod
    def from_row(
        cls, row: Sequence[object], row_index: int | None = None, worksheet: str | None = None
    ) -> Expense | None:
        """Parse a spreadsheet row; None if the row is empty or broken."""
        cells = ["" if cell is None else str(cell).strip() for cell in row]
        if not any(cells):
            return None
        if len(cells) < 8:
            cells += [""] * (8 - len(cells))
        day = normalize_date(cells[0])
        amount = parse_float(cells[3])
        if day is None or amount is None:
            logger.warning("Skipping a broken spreadsheet row %s: %r", row_index, row)
            return None
        return cls(
            row_index=row_index,
            worksheet=worksheet,
            date=date.fromisoformat(day),
            merchant=cells[1] or "Not specified",
            category=cells[2] if cells[2] in CATEGORIES else "Other",
            amount=amount,
            currency=(cells[4] or "AMD").upper(),
            items_summary=cells[5],
            source=cells[6] or "photo",
            receipt_id=cells[7].strip(),
        )


class CurrencyStats(BaseModel):
    """Expenses for one month in one currency."""

    total: float = Field(description="Total amount for the month.")
    receipts: int = Field(description="Number of records (receipts/expenses).")
    by_category: dict[str, float] = Field(default_factory=dict, description="Totals by category.")
    top_merchants: dict[str, float] = Field(
        default_factory=dict,
        description="Top-3 merchants by total spent.",
    )


class MonthSummary(BaseModel):
    """A compact monthly summary — this is what goes to the LLM instead of raw rows."""

    month: str = Field(description="Report month, 'YYYY-MM'.")
    prev_month: str = Field(description="Previous month, 'YYYY-MM'.")
    currencies: dict[str, CurrencyStats] = Field(description="Stats per currency.")
    prev_month_totals: dict[str, float] = Field(description="Previous month totals per currency.")
    changes_pct: dict[str, float | None] = Field(
        description="Change vs the previous month, % (null — no data for the previous month)."
    )

    def to_prompt_json(self) -> str:
        """Compact JSON for the digest: aggregates only, no raw rows."""
        return self.model_dump_json()
