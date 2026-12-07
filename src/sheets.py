"""A gspread wrapper: one Google Sheets worksheet as the expense journal.

gspread 6.x is a synchronous library, so every blocking call runs in a
separate thread through asyncio.to_thread, and an asyncio.Lock makes sure
only one request to Sheets runs at a time (a personal bot has no queues).

The methods cover everything the bot needs: auto-creating the header row on
first start, adding a record, deleting a row by number, selecting a period,
and aggregating.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import TypeVar

import gspread
from google.oauth2.service_account import Credentials
from gspread import Worksheet, WorksheetNotFound
from gspread.utils import ValueInputOption, ValueRenderOption

from .schemas import Expense

logger = logging.getLogger(__name__)

GOOGLE_SCOPES = ("https://www.googleapis.com/auth/spreadsheets",)

# Column names are data shown in the spreadsheet.
HEADERS: tuple[str, ...] = (
    "Date",
    "Merchant",
    "Category",
    "Amount",
    "Currency",
    "Items",
    "Source",
)

T = TypeVar("T")


class SheetsError(RuntimeError):
    """A Google Sheets access error (credentials, spreadsheet, worksheet)."""


class SheetsClient:
    """All operations with the expense worksheet. Call connect() before use."""

    def __init__(self, sheet_id: str, credentials_file: Path, worksheet_name: str) -> None:
        self._sheet_id = sheet_id
        self._credentials_file = credentials_file
        self._worksheet_name = worksheet_name
        self._worksheet: Worksheet | None = None
        self._lock = asyncio.Lock()

    async def _run(self, operation: Callable[[], T]) -> T:
        """Run a blocking gspread call in a separate thread under the lock."""
        async with self._lock:
            return await asyncio.to_thread(operation)

    async def connect(self) -> None:
        """Authorize with the service account, open the spreadsheet, prepare the worksheet."""
        if not self._credentials_file.exists():
            raise SheetsError(
                f"Service account key file not found: {self._credentials_file}. "
                "Put credentials.json in the project root and check GOOGLE_CREDENTIALS_PATH."
            )

        def _open_worksheet() -> Worksheet:
            credentials = Credentials.from_service_account_file(
                filename=str(self._credentials_file),
                scopes=list(GOOGLE_SCOPES),
            )
            client = gspread.authorize(credentials)
            spreadsheet = client.open_by_key(self._sheet_id)
            try:
                return spreadsheet.worksheet(self._worksheet_name)
            except WorksheetNotFound:
                logger.info("Worksheet %r not found — creating it", self._worksheet_name)
                return spreadsheet.add_worksheet(
                    title=self._worksheet_name,
                    rows=1000,
                    cols=len(HEADERS),
                )

        worksheet = await self._run(_open_worksheet)
        await self._ensure_headers(worksheet)
        self._worksheet = worksheet
        logger.info(
            "Google Sheets connected: worksheet %r (%s columns)", self._worksheet_name, len(HEADERS)
        )

    async def add_expense(self, record: Expense) -> int:
        """Append a record and return its row number — for the delete button."""
        worksheet = self._require_connected()

        def _append() -> int:
            response = worksheet.append_rows(
                [record.as_row()], value_input_option=ValueInputOption.raw
            )
            return _extract_row_index(response)

        row_index = await self._run(_append)
        if row_index == 0:
            # Fallback for the rare case when Sheets returns no updatedRange.
            row_index = await self._run(lambda: len(worksheet.get_values()))
        return row_index

    async def delete_row(self, row_index: int) -> None:
        """Delete a row by number (row 1 is the header, it cannot be deleted)."""
        worksheet = self._require_connected()
        if row_index < 2:
            raise SheetsError(f"Row {row_index} is the header row, deleting it is not allowed")
        await self._run(lambda: worksheet.delete_rows(row_index))
        logger.info("Deleted spreadsheet row %s", row_index)

    async def get_expenses(
        self,
        *,
        start: date | None = None,
        end: date | None = None,
        limit: int | None = None,
    ) -> list[Expense]:
        """Journal records: filtered by period and/or the last N records."""
        worksheet = self._require_connected()

        def _read_rows() -> list[list[object]]:
            # UNFORMATTED_VALUE: dates stay 'YYYY-MM-DD' strings and numbers
            # stay numbers, no matter what locale the spreadsheet uses.
            return worksheet.get_values(value_render_option=ValueRenderOption.unformatted)

        rows = await self._run(_read_rows)
        expenses: list[Expense] = []
        for index, row in enumerate(rows, start=1):
            record = Expense.from_row(row, row_index=index)
            if record is None:
                continue
            if start is not None and record.date < start:
                continue
            if end is not None and record.date > end:
                continue
            expenses.append(record)
        if limit is not None and limit > 0:
            expenses = expenses[-limit:]
        return expenses

    async def get_recent_expenses(self, limit: int = 5) -> list[Expense]:
        """The last N journal records (for the agent's questions)."""
        return await self.get_expenses(limit=limit)

    async def get_category_totals(self, start: date, end: date) -> dict[str, dict[str, float]]:
        """Aggregation for a period: {currency: {category: total}}."""
        expenses = await self.get_expenses(start=start, end=end)
        totals: dict[str, dict[str, float]] = {}
        for record in expenses:
            by_category = totals.setdefault(record.currency, {})
            by_category[record.category] = round(
                by_category.get(record.category, 0.0) + record.amount, 2
            )
        return totals

    async def _ensure_headers(self, worksheet: Worksheet) -> None:
        """Create the header row on first start and freeze it."""

        def _first_row() -> list[list[object]]:
            return worksheet.get_values("A1:G1")

        first_row = await self._run(_first_row)
        if first_row and any(str(cell).strip() for cell in first_row[0]):
            return
        await self._run(
            lambda: worksheet.append_rows([list(HEADERS)], value_input_option=ValueInputOption.raw)
        )
        logger.info("Created the header row: %s", " | ".join(HEADERS))
        try:
            await self._run(lambda: worksheet.freeze(rows=1))
        except Exception:
            logger.debug("Could not freeze the header row", exc_info=True)

    def _require_connected(self) -> Worksheet:
        if self._worksheet is None:
            raise SheetsError("Google Sheets is not connected: call connect() first")
        return self._worksheet


def _extract_row_index(response: object) -> int:
    """Get the appended row number from the Sheets response (updatedRange: 'Expenses!A5:G5')."""
    try:
        updated_range = response["updates"]["updatedRange"]
        match = re.search(r"([A-Z]+)(\d+)", str(updated_range).rsplit("!", 1)[-1])
        if match:
            return int(match.group(2))
    except (KeyError, TypeError, AttributeError):
        pass
    logger.warning("Could not parse the Sheets append response: %r", response)
    return 0
