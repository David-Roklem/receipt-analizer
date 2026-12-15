"""The AI core: LCEL receipt recognition, a ReAct agent (LangGraph), and the report digest.

Cost-saving decisions (on purpose):
- provider and model come from .env through the factory in src/llm.py
  (default: gpt-6-luna, the cheapest OpenAI vision model; LLM_PROVIDER=deepseek
  switches everything to deepseek-flash — it also reads receipt photos);
- temperature is not set at all (the gpt-6 models reject the parameter — see
  README, "Model choice"); at most one retry per chain
  (.with_retry(stop_after_attempt=2));
- two-tier vision: the cheap primary model runs first, and the fallback
  model (OPENAI_FALLBACK_MODEL / DEEPSEEK_FALLBACK_MODEL) is called at most
  once, only when the first result is weak (see is_weak_extraction);
- receipt photos are resized to 1024px / JPEG-80 before upload — fewer input tokens;
- the chat history of the agent is trimmed (pre_model_hook + RemoveMessage).

Logging: every LLM call (receipt extraction, agent answers, the digest) lands
in the log with the model name, the duration and a result summary — "which
model read this receipt and what did it see" must be answerable from the
log file alone, because the provider and the models are .env settings that
change without touching the code.
"""

from __future__ import annotations

import base64
import datetime as dt
import io
import json
import logging
import time
import warnings
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from PIL import Image, ImageOps

from .config import Settings
from .llm import create_chat_model, structured_output_method
from .schemas import CATEGORIES, Expense, ReceiptExtraction, money, month_bounds, normalize_date
from .sheets import SheetsClient

logger = logging.getLogger(__name__)

# We intentionally stay on langgraph.prebuilt.create_react_agent (the light
# langgraph package, without pulling in the big `langchain` package).
# The langgraph<2 pin guarantees the API stays available.
warnings.filterwarnings("ignore", message=".*create_react_agent has been moved.*")

MAX_IMAGE_SIDE = 1024
JPEG_QUALITY = 80

# --- System prompts: they steer the model that works with receipts
# --- and answers the bot's users.

RECEIPT_SYSTEM_PROMPT = """\
You are an accurate and careful analyzer of receipt photos.
Extract structured expense data from the image.

Strict rules:
1. NEVER invent or "fill in" data. If a value is not visible — return null.
2. If the photo is blurry, the total is cut off, or it is not a receipt at all —
   set is_readable=false and briefly state the reason in unreadable_reason (in English).
3. Set is_readable=true only when the total amount and the point of the purchase
   are visible.
4. total_amount — only the final (TOTAL) amount, not a subtotal and not the change.
5. date — the date from the receipt (YYYY-MM-DD). If the date is not visible — null.
6. currency — the currency code from the receipt (AMD, RUB, USD, EUR, etc.). If the
   code is not visible but the amounts are clearly in Armenian drams — AMD.
   No conversions and no exchange rates.
7. category — strictly one of: Groceries, Cafes and restaurants, Transport, Health,
   Home and household, Clothing, Entertainment, Subscriptions and telecom, Other.
8. merchant — the store name in Latin script: transliterate the printed name or
   use the common English name (for example, 'Yerevan City' for 'Երևան Սիթի').
9. items_summary — REQUIRED, never omit it: the full list of purchased items with
   prices, translated into English, items separated by '; '. Include quantity or
   weight when printed; include delivery and service lines if they are part of the
   total. Example: 'chicken mince 0.896 kg — 2190; sour cream 400g — 820; plastic
   bag — 50; delivery — 100'. null is allowed only when the receipt is unreadable.
"""

AGENT_SYSTEM_PROMPT = """\
You are a friendly personal expense assistant built into a Telegram bot.
Today: {today}.

What you can do:
- answer questions about expenses (category totals, recent receipts);
- record expenses from text when the user asks
  ("record", "add", "log this expense").

Rules:
- Answer in English, briefly (1–6 sentences), with no Markdown markup:
  Telegram will not render it.
- Always include the currency with amounts: "1500 AMD".
- Look up numbers ONLY through the tools — never answer from memory and never
  make them up.
- "How much did I spend on X this month?" → get_category_totals (no argument
  means the current month; for the previous one pass 'YYYY-MM').
- "Show my recent receipts" → get_recent_expenses.
- A request to record an expense → add_expense (translate "today"/"yesterday"
  into YYYY-MM-DD, today = {today}).
- After saving, confirm in one line what was added and where.
"""

DIGEST_SYSTEM_PROMPT = """\
You are a personal budget financial analyst. The input is a compact JSON with
a monthly expense summary (totals per currency and category, a comparison with
the previous month).

Write a lively but concise monthly digest in English:
1. The total for each currency (and how many receipts that is).
2. The largest expense categories.
3. A comparison with the previous month: up or down, and by how many percent.
4. One or two short observations or money-saving tips.

Requirements: use only the numbers from the JSON, invent nothing; at most
15 lines; emoji and the "•" marker instead of Markdown; do not mention JSON
or technical details.
"""


def _agent_system_prompt(state: dict[str, Any]) -> list[BaseMessage]:
    """Dynamic system prompt: the date is filled in on every request.

    The create_react_agent contract for a callable prompt: the returned list
    is the COMPLETE input sent to the model, so the state messages (the
    conversation the model must answer) must be appended after the system
    message — returning the system message alone silently hides every user
    question from the model.
    """
    system = SystemMessage(content=AGENT_SYSTEM_PROMPT.format(today=dt.date.today().isoformat()))
    return [system] + list(state.get("messages", []))


def compress_receipt_image(raw: bytes) -> bytes:
    """Shrink a receipt photo in memory: max 1024px on the long side, JPEG quality=80.

    This directly saves OpenAI vision tokens: the price depends on the image size.
    """
    with Image.open(io.BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source)
        if image is None:
            image = source.copy()
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), resample=Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        return buffer.getvalue()


def weak_extraction_reason(extraction: ReceiptExtraction) -> str | None:
    """Why the primary vision model result counts as weak; None when it is
    good enough. The reason string goes into the log, so a fallback retry is
    always explainable after the fact.

    Weak means: the receipt was declared unreadable, the item list is empty,
    some item names were not read ("unclear"), or the merchant is missing.
    """
    if not extraction.is_readable:
        return f"unreadable ({extraction.unreadable_reason or 'no reason given'})"
    items = (extraction.items_summary or "").strip().lower()
    if not items:
        return "the item list is empty"
    if "unclear" in items or "unreadable" in items:
        return "some item names were not read"
    if not extraction.merchant:
        return "the merchant is missing"
    return None


def is_weak_extraction(extraction: ReceiptExtraction) -> bool:
    """True if the primary (cheap) vision model result is not good enough
    and deserves one retry with the more accurate fallback model."""
    return weak_extraction_reason(extraction) is not None


class AIEngine:
    """All LLM features of the bot: the vision chain, the ReAct agent, the report digest."""

    def __init__(self, sheets: SheetsClient, settings: Settings) -> None:
        self._sheets = sheets

        # Vision: the cheap primary model first (gpt-6-luna / deepseek-flash by
        # default), and a fallback model for one retry when the first result is
        # weak. The factory picks the provider from LLM_PROVIDER; temperature
        # is not set there (the gpt-6 models reject the parameter) and
        # max_retries=0 is set there. The only API retry is .with_retry() on
        # each chain (one repeat at most).
        #
        # The model names are resolved once and kept for the logs — the whole
        # point of the detailed logging is that every record answers "which
        # model actually processed this".
        self._vision_model = settings.primary_model
        self._fallback_model = settings.fallback_model
        self._chat_model = settings.primary_model  # the ReAct agent and the digest
        vision_llm = create_chat_model(settings, timeout=60.0)
        fallback_llm = create_chat_model(settings, timeout=90.0, model=self._fallback_model)
        # LCEL chain: system prompt + multimodal message -> a Pydantic schema.
        receipt_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", RECEIPT_SYSTEM_PROMPT),
                MessagesPlaceholder("messages"),
            ]
        )
        # The structured-output method depends on the provider: OpenAI's
        # native json_schema is strictly enforced by their API, but DeepSeek
        # (and OpenAI-compatible relays) only supports it nominally — see
        # structured_output_method in src/llm.py.
        structured_method = structured_output_method(settings)
        self._extraction_chain: Runnable = (
            receipt_prompt
            | vision_llm.with_structured_output(ReceiptExtraction, method=structured_method)
            .with_retry(stop_after_attempt=2)
        )
        self._fallback_chain: Runnable = (
            receipt_prompt
            | fallback_llm.with_structured_output(ReceiptExtraction, method=structured_method)
            .with_retry(stop_after_attempt=2)
        )

        # Model for the chat agent and the monthly digest.
        chat_llm = create_chat_model(settings, timeout=90.0)
        self._digest_chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", DIGEST_SYSTEM_PROMPT),
                    ("human", "{summary_json}"),
                ]
            )
            | chat_llm
            | StrOutputParser()
        )

        # ReAct agent with in-memory history; the history is trimmed before
        # every LLM call.
        history_limit = settings.AGENT_HISTORY_LIMIT

        def trim_history(state: dict[str, Any]) -> dict[str, Any]:
            messages = state.get("messages", [])
            if len(messages) <= history_limit:
                return {}
            excess = messages[: len(messages) - history_limit]
            removals = [RemoveMessage(id=message.id) for message in excess if message.id]
            return {"messages": removals}

        self._agent = create_react_agent(
            model=chat_llm,
            tools=self._build_tools(),
            checkpointer=MemorySaver(),
            prompt=RunnableLambda(_agent_system_prompt),
            pre_model_hook=trim_history,
        )
        logger.info(
            "AIEngine ready: provider=%s, vision model=%s, fallback model=%s, "
            "chat model=%s, structured output=%s, agent history=%s messages",
            settings.LLM_PROVIDER,
            self._vision_model,
            self._fallback_model,
            self._chat_model,
            structured_method,
            history_limit,
        )

    async def extract_receipt(self, image_bytes: bytes) -> ReceiptExtraction:
        """Compress the photo and extract receipt data: the primary vision
        model first, one retry with the fallback model if the result is weak.

        Every attempt is logged with the model name, the duration and the
        extracted values (see the Logging note in the module docstring).
        """
        compressed = compress_receipt_image(image_bytes)
        message = self._receipt_message(compressed)

        started = time.monotonic()
        extraction = await self._invoke_extraction(self._extraction_chain, message)
        self._log_extraction("primary", self._vision_model, time.monotonic() - started, extraction)

        weak_reason = weak_extraction_reason(extraction)
        if weak_reason is None:
            return extraction
        logger.info(
            "Weak extraction from %s: %s — retrying once with %s",
            self._vision_model,
            weak_reason,
            self._fallback_model,
        )
        started = time.monotonic()
        extraction = await self._invoke_extraction(self._fallback_chain, message)
        self._log_extraction(
            "fallback", self._fallback_model, time.monotonic() - started, extraction
        )
        return extraction

    def _log_extraction(
        self, attempt: str, model: str, seconds: float, extraction: ReceiptExtraction
    ) -> None:
        """One INFO line per vision call: enough to audit the recognition later."""
        logger.info(
            "Receipt extraction (%s): model=%s, %.1fs, readable=%s, merchant=%r, "
            "total=%s, currency=%r, category=%r, items=%d chars",
            attempt,
            model,
            seconds,
            extraction.is_readable,
            extraction.merchant,
            extraction.total_amount,
            extraction.currency,
            extraction.category,
            len(extraction.items_summary or ""),
        )

    def _receipt_message(self, compressed: bytes) -> HumanMessage:
        """The multimodal user message with the compressed receipt photo."""
        encoded = base64.b64encode(compressed).decode("ascii")
        return HumanMessage(
            content=[
                {"type": "text", "text": "Extract the expense data from this receipt photo."},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                },
            ]
        )

    async def _invoke_extraction(self, chain: Runnable, message: HumanMessage) -> ReceiptExtraction:
        extraction = await chain.ainvoke({"messages": [message]})
        if not isinstance(extraction, ReceiptExtraction):
            raise TypeError(f"The vision model returned an unexpected type: {type(extraction)!r}")
        return extraction

    async def chat(self, thread_id: str | int, text: str) -> str:
        """Send a user question to the ReAct agent; thread_id = Telegram chat id."""
        logger.info(
            "Agent question (chat %s, model %s): %.300s",
            thread_id,
            self._chat_model,
            text,
        )
        started = time.monotonic()
        result = await self._agent.ainvoke(
            {"messages": [HumanMessage(content=text)]},
            config={"configurable": {"thread_id": str(thread_id)}},
        )
        for message in reversed(result.get("messages", [])):
            if isinstance(message, AIMessage) and message.content:
                content = message.content
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "") for part in content if isinstance(part, dict)
                    )
                answer = str(content).strip()
                logger.info("Agent answered in %.1fs: %.300s", time.monotonic() - started, answer)
                return answer
        logger.warning("The agent produced no answer in %.1fs", time.monotonic() - started)
        return "Could not get an answer — try rephrasing the question."

    async def generate_monthly_digest(self, summary_json: str) -> str:
        """Turn a compact monthly JSON summary into a human-readable digest."""
        started = time.monotonic()
        result = await self._digest_chain.ainvoke({"summary_json": summary_json})
        digest = str(result).strip()
        logger.info(
            "Monthly digest: model=%s, %.1fs, %d chars",
            self._chat_model,
            time.monotonic() - started,
            len(digest),
        )
        return digest

    def _build_tools(self) -> list[BaseTool]:
        """Agent tools: two for reading/aggregating Google Sheets, one for writing."""
        sheets = self._sheets

        @tool
        async def get_recent_expenses(limit: int = 5) -> str:
            """The latest expense records from the spreadsheet.

            Args:
                limit: how many latest records to return (default 5, max 30).

            Returns a JSON list: date, merchant, category, amount, currency, items.
            """
            try:
                records = await sheets.get_recent_expenses(limit=max(1, min(limit, 30)))
            except Exception as exc:
                return f"Error reading the spreadsheet: {exc}"
            return json.dumps([record.as_dict() for record in records], ensure_ascii=False)

        @tool
        async def get_category_totals(month: str | None = None) -> str:
            """Expense totals by category for a month.

            Args:
                month: month in 'YYYY-MM' format (for example '2025-06');
                    if not set — the current month.

            Returns JSON: {"month": "YYYY-MM", "totals": {currency: {category: total}}}.
            """
            try:
                start, end = month_bounds(month)
            except ValueError as exc:
                return f"Invalid argument: {exc}"
            try:
                totals = await sheets.get_category_totals(start, end)
            except Exception as exc:
                return f"Error reading the spreadsheet: {exc}"
            payload = {"month": start.strftime("%Y-%m"), "totals": totals}
            return json.dumps(payload, ensure_ascii=False)

        @tool
        async def add_expense(
            merchant: str,
            total_amount: float,
            currency: str = "AMD",
            category: str = "Other",
            date: str | None = None,
            items_summary: str | None = None,
        ) -> str:
            """Save an expense to the spreadsheet by hand.

            Args:
                merchant: what the money was spent on ("taxi", "coffee", "Pyrkalia").
                total_amount: the expense amount, a number.
                currency: currency code (AMD, RUB, USD, EUR, etc.).
                category: a category from the list below; when in doubt — "Other".
                date: the expense date 'YYYY-MM-DD'; null means today.
                items_summary: the optional full item list with prices,
                    in the 'name — price; name — price' format.

            Allowed categories: Groceries, Cafes and restaurants, Transport, Health,
            Home and household, Clothing, Entertainment, Subscriptions and telecom, Other.
            """
            day_iso = normalize_date(date)
            if date and day_iso is None:
                return f"Error: could not parse the date {date!r}; pass 'YYYY-MM-DD' or null."
            day = dt.date.fromisoformat(day_iso or dt.date.today().isoformat())
            chosen_category = category.strip() if category.strip() in CATEGORIES else "Other"
            record = Expense(
                date=day,
                merchant=merchant.strip() or "Not specified",
                category=chosen_category,
                amount=round(float(total_amount), 2),
                currency=(currency or "AMD").strip().upper(),
                items_summary=(items_summary or "").strip(),
                source="text",
            )
            try:
                tab, row_index = await sheets.add_expense(record)
            except Exception as exc:
                return f"Error writing to the spreadsheet: {exc}"
            return (
                f"OK: expense saved — {record.merchant}, {money(record.amount)} "
                f"{record.currency}, category «{record.category}», "
                f"{day.isoformat()} (row {row_index} in the '{tab}' tab)."
            )

        return [get_recent_expenses, get_category_totals, add_expense]
