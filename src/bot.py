"""The Telegram bot entry point (aiogram 3, long polling) with the report scheduler.

Run on Windows:  uv run python -m src.bot
Stop:            Ctrl+C (polling and the scheduler shut down cleanly).

Comments, log messages and docstrings are in simple English, and so are all
texts shown to the end user.
"""

from __future__ import annotations

import asyncio
import html
import io
import logging
import sys
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import date
from uuid import uuid4
from zoneinfo import ZoneInfo

from aiogram import BaseMiddleware, Bot, Dispatcher, F, Router
from aiogram.client.default import Default, DefaultBotProperties
from aiogram.enums import ChatAction, ParseMode
from aiogram.filters import Command
from aiogram.types import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    TelegramObject,
    User,
)
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from .ai_engine import AIEngine
from .config import Settings, get_settings
from .logging_config import setup_logging
from .monthly_report import generate_report_text
from .schemas import Expense, money
from .sheets import SheetsClient

router = Router(name="receipts")

logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 20 * 1024 * 1024  # Telegram Bot API: getFile allows files up to 20 MB
TELEGRAM_TEXT_LIMIT = 4096
DEFAULT_PARSE_MODE = Default("parse_mode")

WELCOME = (
    "👋 Hi! I'm a receipt-based expense tracking bot.\n\n"
    "What I can do:\n"
    "• 📷 Send me a receipt photo — I'll recognize it and log it to Google Sheets.\n"
    "• 📄 You can also send it as an image file (without Telegram compression).\n"
    "• 💬 Ask about your expenses: \"How much did I spend on groceries this month?\", "
    "\"Show my last 5 receipts\".\n"
    "• ✍️ Log an expense as text: \"Log: taxi 1500 AMD today\".\n\n"
    "Commands:\n"
    "/report — an analytical report for the previous month."
)

UNRECOGNIZED_TEMPLATE = (
    "❌ Could not recognize the receipt ({reason}). Please retake the photo more "
    "clearly, or just type the expense to me as text (for example: \"Coffee 2500 AMD\"), "
    "and I'll add it manually."
)

DENIED_TEMPLATE = (
    "🚫 Unfortunately you're not allowed to use this bot. Contact '@DavidVar12' "
    "for more info, also see the GitHub for the repo "
    "(https://github.com/David-Roklem/receipt-analizer)"
)


class WhitelistMiddleware(BaseMiddleware):
    """Let through to the handlers only the users from ALLOWED_USER_IDS."""

    def __init__(self, allowed_ids: set[int]) -> None:
        super().__init__()
        self._allowed_ids = allowed_ids

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict], Awaitable[object]],
        event: TelegramObject,
        data: dict,
    ) -> object | None:
        user: User | None = data.get("event_from_user")
        if user is not None and user.id not in self._allowed_ids:
            logger.warning("Rejected a request from an unknown user %s", user.id)
            await self._notify_denied(event)
            return None
        return await handler(event, data)

    async def _notify_denied(self, event: TelegramObject) -> None:
        """Best effort: explain to a stranger why the bot ignores them."""
        try:
            if isinstance(event, Message):
                await event.answer(DENIED_TEMPLATE)
            elif isinstance(event, CallbackQuery):
                await event.answer(DENIED_TEMPLATE, show_alert=True)
        except Exception:  # noqa: BLE001 - a denied user must not crash polling
            logger.debug("Could not deliver the access-denied notice", exc_info=True)


# ---------------------------------------------------------------- handlers ---


@router.message(Command("start"))
async def cmd_start(message: Message) -> None:
    await message.answer(WELCOME)


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(WELCOME)


@router.message(Command("report"))
async def cmd_report(message: Message, bot: Bot, engine: AIEngine, sheets: SheetsClient) -> None:
    """Run the monthly report by hand — handy for local testing."""
    status = await message.answer("📊 Gathering statistics for the previous month…")
    await _typing(bot, message)
    try:
        text = await generate_report_text(engine, sheets)
    except Exception:
        logger.exception("Failed to build the report")
        await _safe_edit(status, "⚠️ Could not build the report — see the logs for details.")
        return
    await _safe_edit(status, _clip(text), parse_mode=None)


@router.message(F.photo)
async def handle_photo(message: Message, bot: Bot, engine: AIEngine, sheets: SheetsClient) -> None:
    photo = message.photo[-1] if message.photo else None
    if photo is None:
        return
    await _process_receipt(
        message=message,
        bot=bot,
        engine=engine,
        sheets=sheets,
        file_id=photo.file_id,
        file_unique_id=photo.file_unique_id,
    )


@router.message(F.document & F.document.mime_type.startswith("image/"))
async def handle_document(
    message: Message, bot: Bot, engine: AIEngine, sheets: SheetsClient
) -> None:
    document = message.document
    if document is None or (document.file_size or 0) > MAX_FILE_SIZE:
        await message.answer("⚠️ The file is too large (the limit is 20 MB). Send a smaller photo.")
        return
    await _process_receipt(
        message=message,
        bot=bot,
        engine=engine,
        sheets=sheets,
        file_id=document.file_id,
        file_unique_id=document.file_unique_id,
    )


@router.message(F.text & ~F.text.startswith("/"))
async def handle_text(message: Message, bot: Bot, engine: AIEngine) -> None:
    """Free-form text: expense questions and manual input through the ReAct agent."""
    text = (message.text or "").strip()
    if not text:
        return
    await _typing(bot, message)
    try:
        answer = await engine.chat(message.chat.id, text)
    except Exception:
        logger.exception("ReAct agent error")
        await message.answer("⚠️ Could not process the request. Please try again a bit later.")
        return
    await message.answer(_clip(answer), parse_mode=None)


@router.callback_query(F.data.startswith("del:"))
async def handle_delete(callback: CallbackQuery, sheets: SheetsClient) -> None:
    """The "Delete record" button on the confirmation card."""
    # Callback data: 'del:<month tab>:<row>' — the tab is needed to find the
    # row, because each month lives in its own worksheet.
    raw = (callback.data or "").removeprefix("del:")
    tab, separator, raw_row = raw.rpartition(":")
    try:
        row_index = int(raw_row) if separator and tab else None
    except ValueError:
        row_index = None
    if row_index is None:
        await callback.answer("The button is stale, the record is already deleted", show_alert=True)
        return
    try:
        await sheets.delete_row(tab, row_index)
    except Exception as exc:
        logger.exception("Failed to delete row %s from tab %r", row_index, tab)
        await callback.answer(f"Could not delete: {str(exc)[:160]}", show_alert=True)
        return
    message = callback.message
    if isinstance(message, Message):
        with suppress(Exception):
            await message.edit_text(f"🗑 Row {row_index} deleted from {tab}.")
    await callback.answer("Record deleted ✅")


# Expenses that matched an existing record and are waiting for the user's
# decision. Callback data is limited to 64 bytes, so the full Expense cannot
# travel inside the button — it is parked here under a short random key.
_pending_duplicates: dict[str, Expense] = {}


def _park_duplicate(record: Expense) -> str:
    """Store a record awaiting the "save anyway / cancel" decision; return its key."""
    key = uuid4().hex[:16]
    _pending_duplicates[key] = record
    # Don't grow forever if the user ignores the prompts: drop the oldest entries.
    while len(_pending_duplicates) > 100:
        _pending_duplicates.pop(next(iter(_pending_duplicates)))
    return key


@router.callback_query(F.data.startswith("dup:"))
async def handle_duplicate_decision(callback: CallbackQuery, sheets: SheetsClient) -> None:
    """The "Save anyway / Cancel" buttons on the possible-duplicate prompt."""
    # Callback data: 'dup:<key>:save' or 'dup:<key>:cancel'.
    raw = (callback.data or "").removeprefix("dup:")
    key, separator, action = raw.rpartition(":")
    record = _pending_duplicates.pop(key, None) if separator else None
    message = callback.message
    if record is None:
        await callback.answer("This prompt is stale, please resend the receipt", show_alert=True)
        if isinstance(message, Message):
            with suppress(Exception):
                await message.edit_text("⏭ The duplicate prompt expired.")
        return

    if action == "cancel":
        if isinstance(message, Message):
            with suppress(Exception):
                await message.edit_text("🚫 Duplicate skipped — nothing was saved.")
        await callback.answer("Skipped")
        return

    try:
        tab, row_index = await sheets.add_expense(record)
    except Exception as exc:
        logger.exception("Failed to save the duplicate-approved expense")
        await callback.answer(f"Could not save: {str(exc)[:160]}", show_alert=True)
        return
    if isinstance(message, Message):
        keyboard = None
        if row_index >= 2:
            keyboard = InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text="🗑 Delete record", callback_data=f"del:{tab}:{row_index}"
                        )
                    ]
                ]
            )
        await _safe_edit(
            message, _format_expense_card(record, tab, row_index), reply_markup=keyboard
        )
    await callback.answer("Saved ✅")


# ---------------------------------------------------------------- helpers ---


async def _process_receipt(
    *,
    message: Message,
    bot: Bot,
    engine: AIEngine,
    sheets: SheetsClient,
    file_id: str,
    file_unique_id: str = "",
) -> None:
    """The full flow: download -> compress -> recognize -> save -> confirmation card.

    The pipeline steps are logged (photo received, recognition outcome,
    duplicates, the saved row), and the per-model recognition details come
    from engine.extract_receipt — together they trace any receipt end to end.
    """
    status = await message.answer("🔍 Analyzing the receipt…")
    await _typing(bot, message)
    try:
        file = await bot.get_file(file_id)
        buffer = io.BytesIO()
        await bot.download_file(file.file_path, destination=buffer)
        image_bytes = buffer.getvalue()
        user_id = message.from_user.id if message.from_user else "unknown"
        logger.info(
            "Receipt photo from user %s (chat %s, file %s): %d KB",
            user_id,
            message.chat.id,
            file_unique_id or file.file_id,
            max(len(image_bytes) // 1024, 1),
        )
        extraction = await engine.extract_receipt(image_bytes)
    except Exception:
        logger.exception("Error while processing a receipt photo")
        await _safe_edit(
            status,
            UNRECOGNIZED_TEMPLATE.format(reason="a technical error, see the logs for details"),
        )
        return
    if not extraction.is_readable or extraction.total_amount is None:
        reason = extraction.unreadable_reason or "the receipt is unreadable"
        logger.warning("Receipt %s rejected: %s", file_unique_id or file.file_id, reason)
        await _safe_edit(status, UNRECOGNIZED_TEMPLATE.format(reason=reason))
        return

    record = Expense(
        date=date.fromisoformat(extraction.date or date.today().isoformat()),
        merchant=extraction.merchant or "Not specified",
        category=extraction.category,
        amount=extraction.total_amount,
        currency=extraction.currency.upper(),
        items_summary=extraction.items_summary or "",
        source="photo",
        receipt_id=file_unique_id,
    )

    try:
        duplicates = await sheets.find_duplicates(record)
    except Exception:
        logger.exception("Duplicate check failed; saving without it")
        duplicates = []
    if duplicates:
        logger.info(
            "Receipt %s: %d possible duplicate(s) found — asking the user",
            file_unique_id,
            len(duplicates),
        )
        key = _park_duplicate(record)
        await _safe_edit(
            status,
            _format_duplicate_card(record, duplicates),
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text="✅ Save anyway", callback_data=f"dup:{key}:save"
                        ),
                        InlineKeyboardButton(
                            text="🚫 Skip duplicate", callback_data=f"dup:{key}:cancel"
                        ),
                    ]
                ]
            ),
        )
        return

    try:
        tab, row_index = await sheets.add_expense(record)
    except Exception:
        logger.exception("Failed to save the expense to the spreadsheet")
        await _safe_edit(
            status,
            "⚠️ The receipt was recognized, but saving it to Google Sheets failed. "
            "Try again later.",
        )
        return

    keyboard = None
    if row_index >= 2:
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="🗑 Delete record", callback_data=f"del:{tab}:{row_index}"
                    )
                ]
            ]
        )
    logger.info(
        "Expense saved: %s — %s %s (%s), tab %r row %s",
        record.merchant,
        money(record.amount),
        record.currency,
        record.category,
        tab,
        row_index,
    )
    await _safe_edit(status, _format_expense_card(record, tab, row_index), reply_markup=keyboard)


async def _typing(bot: Bot, message: Message) -> None:
    """Show the "typing..." status — not critical, errors are suppressed."""
    with suppress(Exception):
        await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)


def _format_duplicate_card(record: Expense, duplicates: list[Expense]) -> str:
    """The possible-duplicate prompt (HTML); lists the matching records found."""
    lines = [
        "🤔 <b>This receipt looks like a duplicate</b>",
        "",
        "The new receipt:",
        f"🏪 {html.escape(record.merchant)} · 📅 {record.date.isoformat()} · "
        f"💰 {html.escape(money(record.amount) + ' ' + record.currency)}",
        "",
        "Already in the spreadsheet:",
    ]
    for existing in duplicates[:5]:
        place = (f"{existing.worksheet or '?'} · row #{existing.row_index}"
                 if existing.row_index else "")
        lines.append(
            f"• 🏪 {html.escape(existing.merchant)} · 📅 {existing.date.isoformat()} · "
            f"💰 {html.escape(money(existing.amount) + ' ' + existing.currency)}"
            + (f" · 📄 {html.escape(place)}" if place else "")
        )
    lines.append("")
    lines.append("Same receipt sent twice? Skip it. A legit repeated purchase? Save it anyway.")
    return "\n".join(lines)


def _format_expense_card(record: Expense, tab: str, row_index: int) -> str:
    """The confirmation card (HTML); every value from the receipt is escaped."""
    lines = [
        "✅ <b>Expense saved</b>",
        "",
        f"🏪 <b>Merchant:</b> {html.escape(record.merchant)}",
        f"📅 <b>Date:</b> {record.date.isoformat()}",
        f"💰 <b>Amount:</b> {html.escape(money(record.amount) + ' ' + record.currency)}",
        f"🏷 <b>Category:</b> {html.escape(record.category)}",
    ]
    if record.items_summary:
        items = record.items_summary
        if len(items) > 600:
            items = items[:600].rstrip() + "…"
        lines.append(f"🧾 <b>Items:</b> {html.escape(items)}")
    lines.append(f"📄 <b>Spreadsheet:</b> {html.escape(tab)} · row #{row_index}")
    return "\n".join(lines)


def _clip(text: str) -> str:
    """Cut the text to the Telegram limit (4096 characters)."""
    if len(text) <= TELEGRAM_TEXT_LIMIT - 2:
        return text
    return text[: TELEGRAM_TEXT_LIMIT - 20] + "…"


async def _safe_edit(
    status: Message,
    text: str,
    parse_mode: str | Default | None = DEFAULT_PARSE_MODE,
    reply_markup: object = None,
) -> None:
    """Edit the status message, logging failures instead of raising.

    ``parse_mode`` defaults to aiogram's ``Default`` sentinel so that unset means
    "bot-level default" (HTML); an explicit ``None`` still disables parsing.
    """
    try:
        await status.edit_text(_clip(text), parse_mode=parse_mode, reply_markup=reply_markup)
    except Exception:
        logger.exception("Failed to edit the status message")


async def _set_bot_commands(bot: Bot) -> None:
    # Command descriptions are shown in the Telegram menu.
    await bot.set_my_commands(
        [
            BotCommand(command="start", description="How to use the bot"),
            BotCommand(command="report", description="Report for the previous month"),
        ]
    )


def _build_scheduler(
    bot: Bot,
    engine: AIEngine,
    sheets: SheetsClient,
    settings: Settings,
) -> AsyncIOScheduler:
    """The scheduler: the report runs on the 1st of each month at REPORT_HOUR (TIMEZONE)."""
    try:
        ZoneInfo(settings.TIMEZONE)
    except Exception as exc:
        raise ValueError(
            f"Unknown TIMEZONE={settings.TIMEZONE!r} (use an IANA name, for example 'Asia/Yerevan')"
        ) from exc

    async def send_monthly_report() -> None:
        logger.info("APScheduler: building the monthly report")
        try:
            text = await generate_report_text(engine, sheets)
        except Exception:
            logger.exception("Failed to build the monthly report")
            return
        for user_id in settings.ALLOWED_USER_IDS:
            with suppress(Exception):
                await bot.send_message(user_id, _clip(text), parse_mode=None)
        logger.info("Monthly report sent to: %s", sorted(settings.ALLOWED_USER_IDS))

    scheduler = AsyncIOScheduler(timezone=settings.TIMEZONE)
    scheduler.add_job(
        send_monthly_report,
        CronTrigger(day=1, hour=settings.REPORT_HOUR, minute=0, timezone=settings.TIMEZONE),
        id="monthly_report",
        name="Monthly expense report",
        misfire_grace_time=12 * 3600,
    )
    return scheduler


async def main() -> None:
    settings = get_settings()
    log_file = setup_logging(settings)
    logger.info("Log file: %s (level=%s)", log_file, settings.LOG_LEVEL)

    bot = Bot(
        token=settings.TELEGRAM_BOT_TOKEN,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()
    whitelist = WhitelistMiddleware(settings.ALLOWED_USER_IDS)
    dp.message.outer_middleware(whitelist)
    dp.callback_query.outer_middleware(whitelist)
    dp.include_router(router)

    sheets = SheetsClient(
        sheet_id=settings.GOOGLE_SHEET_ID,
        credentials_file=settings.google_credentials_file,
    )
    try:
        await sheets.connect()
    except Exception as exc:
        logger.critical(
            "Could not connect to Google Sheets: %s\nCheck GOOGLE_SHEET_ID, the file %s, "
            "and that the spreadsheet is shared with the service account.",
            exc,
            settings.google_credentials_file,
        )
        raise SystemExit(2) from exc

    engine = AIEngine(sheets=sheets, settings=settings)
    dp["sheets"] = sheets
    dp["engine"] = engine

    scheduler = _build_scheduler(bot=bot, engine=engine, sheets=sheets, settings=settings)
    scheduler.start()
    logger.info(
        "Scheduler started: the report runs on the 1st at %02d:00 (%s)",
        settings.REPORT_HOUR,
        settings.TIMEZONE,
    )

    await _set_bot_commands(bot)
    logger.info("Bot started (long polling). Users: %s", sorted(settings.ALLOWED_USER_IDS))

    try:
        await dp.start_polling(bot)
    finally:
        scheduler.shutdown(wait=False)
        with suppress(Exception):
            await bot.session.close()
        logger.info("Bot stopped.")


def run() -> None:
    """Synchronous entry point with a clean Ctrl+C on Windows."""
    if sys.platform == "win32":
        # The selector loop shuts down more cleanly on Ctrl+C
        # (no 'Event loop is closed' noise).
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Stopped by the user (Ctrl+C).")


if __name__ == "__main__":
    run()
