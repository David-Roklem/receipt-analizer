"""The monthly analytical report.

All numbers are aggregated in plain Python (no LLM), and only a compact JSON
summary goes to the model — so the monthly report costs pennies. It is called
by the /report command and by the scheduler (APScheduler) on the 1st of each
month.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

from .ai_engine import AIEngine
from .schemas import CurrencyStats, Expense, MonthSummary, month_bounds
from .sheets import SheetsClient

logger = logging.getLogger(__name__)


def month_start_months_ago(months_back: int, *, today: date | None = None) -> date:
    """First day of the month N months back (1 = the previous month)."""
    result = (today or date.today()).replace(day=1)
    for _ in range(max(0, months_back)):
        result = (result - timedelta(days=1)).replace(day=1)
    return result


async def collect_month_summary(
    sheets: SheetsClient,
    *,
    target_month: date | None = None,
) -> MonthSummary:
    """Read Google Sheets for the report month and the previous one, then aggregate.

    target_month is any date inside the report month (None = the previous month).
    """
    target = target_month or month_start_months_ago(1)
    start, end = month_bounds(target.strftime("%Y-%m"))
    prev_start, prev_end = month_bounds(month_start_months_ago(1, today=target).strftime("%Y-%m"))
    current = await sheets.get_expenses(start=start, end=end)
    previous = await sheets.get_expenses(start=prev_start, end=prev_end)
    return build_summary(
        current,
        previous,
        month=start.strftime("%Y-%m"),
        prev_month=prev_start.strftime("%Y-%m"),
    )


def build_summary(
    current: list[Expense],
    previous: list[Expense],
    *,
    month: str,
    prev_month: str,
) -> MonthSummary:
    """Pure month aggregation: totals per currency/category,
    plus a comparison with the previous month.
    """
    currencies: dict[str, CurrencyStats] = {}
    for expense in current:
        stats = currencies.setdefault(
            expense.currency,
            CurrencyStats(total=0.0, receipts=0, by_category={}, top_merchants={}),
        )
        stats.total = round(stats.total + expense.amount, 2)
        stats.receipts += 1
        stats.by_category[expense.category] = round(
            stats.by_category.get(expense.category, 0.0) + expense.amount, 2
        )
        stats.top_merchants[expense.merchant] = round(
            stats.top_merchants.get(expense.merchant, 0.0) + expense.amount, 2
        )
    for stats in currencies.values():
        top = sorted(stats.top_merchants.items(), key=lambda item: item[1], reverse=True)
        stats.top_merchants = dict(top[:3])

    prev_totals: dict[str, float] = {}
    for expense in previous:
        prev_totals[expense.currency] = round(
            prev_totals.get(expense.currency, 0.0) + expense.amount, 2
        )

    changes_pct: dict[str, float | None] = {}
    for currency, stats in currencies.items():
        previous_total = prev_totals.get(currency)
        if previous_total is None:
            changes_pct[currency] = None
        elif previous_total == 0:
            changes_pct[currency] = 100.0
        else:
            changes_pct[currency] = round((stats.total - previous_total) / previous_total * 100, 1)

    return MonthSummary(
        month=month,
        prev_month=prev_month,
        currencies=currencies,
        prev_month_totals=prev_totals,
        changes_pct=changes_pct,
    )


async def generate_report_text(
    engine: AIEngine,
    sheets: SheetsClient,
    *,
    target_month: date | None = None,
) -> str:
    """Build the monthly report; if there were no expenses, the LLM is not called at all."""
    # The two strings below are user-facing.
    summary = await collect_month_summary(sheets, target_month=target_month)
    if not summary.currencies:
        return f"📊 {summary.month}: no expenses recorded."
    compact_json = summary.to_prompt_json()
    logger.info("Month %s summary goes to the LLM: %s", summary.month, compact_json)
    digest = await engine.generate_monthly_digest(compact_json)
    return digest.strip() or "⚠️ The model returned an empty report, try /report again."
