"""A gspread wrapper: the Google Sheets spreadsheet as a monthly expense journal.

Each month lives in its own worksheet (tab) named like 'December 2026'; a tab
is created automatically on the first record of the month. The rest of the
code (the agent tools, the report) never cares about tabs: it asks for date
ranges or the last N records, and this class picks the right tabs.

gspread 6.x is a synchronous library, so every blocking call runs in a
separate thread through asyncio.to_thread, and an asyncio.Lock makes sure
only one request to Sheets runs at a time (a personal bot has no queues).

The methods cover everything the bot needs: auto-creating tabs and the header
row on first use, adding a record to the right monthly tab, deleting a row by
number, selecting a period, and aggregating.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import TypeVar

import gspread
from google.oauth2.service_account import Credentials
from gspread import Spreadsheet, Worksheet, WorksheetNotFound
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
    "ReceiptID",
)

# Month tab titles: 'December 2026'. Hardcoded English names — strftime('%B')
# is locale-dependent, and tab names must stay stable.
_MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
MONTH_TAB_PATTERN = re.compile(r"^(" + "|".join(_MONTH_NAMES) + r") \d{4}$")

T = TypeVar("T")


def month_tab_name(day: date) -> str:
    """Worksheet (tab) title for the month of the given date: 'December 2026'."""
    return f"{_MONTH_NAMES[day.month - 1]} {day.year}"


def _tab_key(title: str) -> tuple[int, int]:
    """Chronological sort key for a month tab title: (year, month)."""
    month_name, year = title.split(" ", 1)
    return int(year), _MONTH_NAMES.index(month_name) + 1


def _tab_within(title: str, start: date | None, end: date | None) -> bool:
    """True if the month tab may contain dates from the [start, end] range."""
    key = _tab_key(title)
    lo = (start.year, start.month) if start is not None else None
    hi = (end.year, end.month) if end is not None else None
    return (lo is None or key >= lo) and (hi is None or key <= hi)


class SheetsError(RuntimeError):
    """A Google Sheets access error (credentials, spreadsheet, worksheet)."""


class SheetsClient:
    """All operations with the monthly expense tabs. Call connect() before use."""

    def __init__(self, sheet_id: str, credentials_file: Path) -> None:
        self._sheet_id = sheet_id
        self._credentials_file = credentials_file
        self._spreadsheet: Spreadsheet | None = None
        self._worksheet: Worksheet | None = None  # cached month tab
        self._worksheet_month: str | None = None  # title of the cached tab
        self._lock = asyncio.Lock()

    async def _run(self, operation: Callable[[], T]) -> T:
        """Run a blocking gspread call in a separate thread under the lock."""
        async with self._lock:
            return await asyncio.to_thread(operation)

    async def connect(self) -> None:
        """Authorize with the service account, open the spreadsheet,
        and prepare the current month tab."""
        if not self._credentials_file.exists():
            raise SheetsError(
                f"Service account key file not found: {self._credentials_file}. "
                "Put credentials.json in the project root and check GOOGLE_CREDENTIALS_PATH."
            )

        def _open_spreadsheet() -> Spreadsheet:
            credentials = Credentials.from_service_account_file(
                filename=str(self._credentials_file),
                scopes=list(GOOGLE_SCOPES),
            )
            client = gspread.authorize(credentials)
            return client.open_by_key(self._sheet_id)

        spreadsheet = await self._run(_open_spreadsheet)
        self._spreadsheet = spreadsheet
        await self._run(lambda: self._sync_month_tab(date.today()))
        logger.info(
            "Google Sheets connected: current month tab %r (%s columns)",
            self._worksheet_month,
            len(HEADERS),
        )

    async def add_expense(self, record: Expense) -> tuple[str, int]:
        """Append a record to its month tab; return (tab title, row number)
        — both are needed for the delete button."""
        self._require_connected()

        def _append() -> tuple[Worksheet, int]:
            worksheet = self._sync_month_tab(record.date)
            response = worksheet.append_rows(
                [record.as_row()], value_input_option=ValueInputOption.raw
            )
            return worksheet, _extract_row_index(response)

        worksheet, row_index = await self._run(_append)
        if row_index == 0:
            # Fallback for the rare case when Sheets returns no updatedRange.
            row_index = await self._run(lambda: len(worksheet.get_values()))
        return month_tab_name(record.date), row_index

    async def delete_row(self, worksheet_title: str, row_index: int) -> None:
        """Delete a row by number from the given month tab
        (row 1 is the header, it cannot be deleted)."""
        self._require_connected()
        if row_index < 2:
            raise SheetsError(f"Row {row_index} is the header row, deleting it is not allowed")

        def _delete() -> None:
            worksheet = self._find_tab(worksheet_title)
            worksheet.delete_rows(row_index)

        await self._run(_delete)
        logger.info("Deleted row %s from tab %r", row_index, worksheet_title)

    async def find_duplicates(
        self, record: Expense, *, days: int = 3
    ) -> list[Expense]:
        """Existing journal records that may be the same receipt as `record`.

        Two signals, either one is a match:
        - the same Telegram file_unique_id (the very same photo resent),
        - the same merchant + amount + currency with the date within +/-`days`
          (a re-photographed receipt; the window absorbs OCR date errors
          and month-tab boundaries).
        """
        start = record.date - timedelta(days=days)
        end = record.date + timedelta(days=days)
        window = await self.get_expenses(start=start, end=end)
        merchant = record.merchant.strip().casefold()
        matches: list[Expense] = []
        for existing in window:
            if record.receipt_id and existing.receipt_id == record.receipt_id:
                matches.append(existing)
            elif (
                existing.merchant.strip().casefold() == merchant
                and existing.currency == record.currency
                and abs(existing.amount - record.amount) < 0.01
            ):
                matches.append(existing)
        return matches

    async def get_expenses(
        self,
        *,
        start: date | None = None,
        end: date | None = None,
        limit: int | None = None,
    ) -> list[Expense]:
        """Journal records: filtered by period and/or the last N records.

        With a date range only the tabs that can overlap it are read; with only
        a limit, tabs are read newest-first and reading stops early.
        """
        self._require_connected()
        titles = await self._run(self._sync_tab_list)
        if start is not None or end is not None:
            titles = [title for title in titles if _tab_within(title, start, end)]
        newest_first = limit is not None and start is None and end is None

        expenses: list[Expense] = []
        for title in reversed(titles) if newest_first else titles:
            rows = await self._run(lambda t=title: self._sync_read_tab(t))
            records = _parse_rows(rows, title)
            if start is not None:
                records = [record for record in records if record.date >= start]
            if end is not None:
                records = [record for record in records if record.date <= end]
            # Tabs are chronological, and rows inside a tab are in append
            # (time) order, so reversed-per-tab gives a reverse-chronological
            # stream when reading newest-first.
            expenses.extend(reversed(records) if newest_first else records)
            if newest_first and len(expenses) >= limit:
                break
        if newest_first:
            expenses.reverse()
            return expenses[:limit]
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

    # ------------------------------------------------- sync gspread helpers ---
    # All of these make blocking gspread calls and must run through _run()
    # (they must never take the lock themselves — it is not reentrant).

    def _require_connected(self) -> Spreadsheet:
        if self._spreadsheet is None:
            raise SheetsError("Google Sheets is not connected: call connect() first")
        return self._spreadsheet

    def _sync_month_tab(self, day: date) -> Worksheet:
        """The month tab for the given date (cached; created with headers
        if missing). Must be called under the lock."""
        key = month_tab_name(day)
        if self._worksheet is not None and self._worksheet_month == key:
            return self._worksheet
        spreadsheet = self._require_connected()
        try:
            worksheet = spreadsheet.worksheet(key)
        except WorksheetNotFound:
            logger.info("Month tab %r not found — creating it", key)
            worksheet = spreadsheet.add_worksheet(
                title=key,
                rows=1000,
                cols=len(HEADERS),
            )
        self._sync_ensure_headers(worksheet)
        self._worksheet = worksheet
        self._worksheet_month = key
        return worksheet

    def _sync_ensure_headers(self, worksheet: Worksheet) -> None:
        """Create the header row if the tab is empty, and add the ReceiptID
        header to old tabs that were created before the column existed."""
        first_row = worksheet.get_values("A1:H1")
        if first_row and any(str(cell).strip() for cell in first_row[0]):
            if len(first_row[0]) < 8 or not str(first_row[0][7]).strip():
                worksheet.update_cell(1, 8, HEADERS[-1])
                logger.info("Added the %r column header to tab %r", HEADERS[-1], worksheet.title)
            return
        worksheet.append_rows([list(HEADERS)], value_input_option=ValueInputOption.raw)
        logger.info("Created the header row in tab %r: %s", worksheet.title, " | ".join(HEADERS))
        try:
            worksheet.freeze(rows=1)
        except Exception:
            logger.debug("Could not freeze the header row", exc_info=True)

    def _sync_tab_list(self) -> list[str]:
        """All month tab titles in chronological order."""
        spreadsheet = self._require_connected()
        titles = [
            worksheet.title
            for worksheet in spreadsheet.worksheets()
            if MONTH_TAB_PATTERN.fullmatch(worksheet.title)
        ]
        return sorted(titles, key=_tab_key)

    def _sync_read_tab(self, title: str) -> list[list[object]]:
        """All rows of one month tab (skips it if it disappeared mid-read)."""
        # UNFORMATTED_VALUE: dates stay 'YYYY-MM-DD' strings and numbers
        # stay numbers, no matter what locale the spreadsheet uses.
        try:
            worksheet = self._find_tab(title)
        except SheetsError:
            logger.warning("Month tab %r disappeared while reading", title)
            return []
        return worksheet.get_values(value_render_option=ValueRenderOption.unformatted)

    def _find_tab(self, title: str) -> Worksheet:
        spreadsheet = self._require_connected()
        try:
            return spreadsheet.worksheet(title)
        except WorksheetNotFound as exc:
            raise SheetsError(f"Month tab {title!r} not found") from exc


def _parse_rows(rows: list[list[object]], worksheet_title: str) -> list[Expense]:
    """Sheet rows -> Expense records (broken/empty rows are skipped)."""
    expenses: list[Expense] = []
    for index, row in enumerate(rows, start=1):
        record = Expense.from_row(row, row_index=index, worksheet=worksheet_title)
        if record is not None:
            expenses.append(record)
    return expenses


def _extract_row_index(response: object) -> int:
    """Get the appended row number from the Sheets response
    (updatedRange, for example 'December 2026!A5:G5')."""
    try:
        updated_range = response["updates"]["updatedRange"]
        match = re.search(r"([A-Z]+)(\d+)", str(updated_range).rsplit("!", 1)[-1])
        if match:
            return int(match.group(2))
    except (KeyError, TypeError, AttributeError):
        pass
    logger.warning("Could not parse the Sheets append response: %r", response)
    return 0
