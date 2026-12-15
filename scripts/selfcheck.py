"""An offline self-check of the project: imports, schemas, aggregation,
image compression and the agent graph — with no API keys and no network.

Run it with:  uv run python scripts/selfcheck.py
"""

from __future__ import annotations

import asyncio
import io
import logging
import shutil
import sys
import tempfile
import warnings
from contextlib import redirect_stderr, suppress
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# The agent is built on langgraph.prebuilt (see the comment in src/ai_engine.py).
warnings.filterwarnings("ignore", message=".*create_react_agent has been moved.*")

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from PIL import Image
from pydantic import ValidationError

import src.bot  # noqa: F401  (checks that the whole bot module imports)
from src.ai_engine import AIEngine, compress_receipt_image, is_weak_extraction
from src.config import Settings
from src.llm import ProviderNotAvailableError, create_chat_model, structured_output_method
from src.logging_config import DailySizeRotatingFileHandler
from src.monthly_report import build_summary
from src.schemas import (
    Expense,
    ReceiptExtraction,
    money,
    month_bounds,
    normalize_date,
    parse_float,
)
from src.sheets import SheetsClient


class EchoModel(BaseChatModel):
    """A fake model: it always answers "ok" (a graph test without any network).

    Records every batch of messages it receives, so tests can assert what
    the model actually sees (the system prompt AND the user question).
    """

    received: ClassVar[list[list[Any]]] = []

    @property
    def _llm_type(self) -> str:
        return "echo"

    def bind_tools(self, tools: Any, **kwargs: Any) -> EchoModel:
        return self

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        EchoModel.received.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


def check_helpers() -> None:
    assert normalize_date("05.03.2025") == "2025-03-05"
    assert normalize_date("2025-03-05") == "2025-03-05"
    assert normalize_date("2025-03-05T14:30") == "2025-03-05"
    assert normalize_date("15/07/25") == "2025-07-15"
    assert normalize_date("not a date") is None
    assert normalize_date(None) is None

    assert month_bounds("2025-02") == (date(2025, 2, 1), date(2025, 2, 28))
    assert month_bounds("2025-01") == (date(2025, 1, 1), date(2025, 1, 31))
    assert month_bounds("2025-12") == (date(2025, 12, 1), date(2025, 12, 31))
    for bad in ("2025-13", "13", "2025-06-01", "June"):
        try:
            month_bounds(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"month_bounds({bad!r}) should have raised ValueError")

    assert money(1500.0) == "1500"
    assert money(1234.5) == "1234.5"
    assert parse_float(1500) == 1500.0
    assert parse_float("1 500,25") == 1500.25
    assert parse_float("abc") is None
    assert parse_float("") is None
    print("✓ helpers (dates, amounts)")


def check_schemas() -> None:
    broken = ReceiptExtraction(
        is_readable=True, total_amount=None, currency="AMD", category="Other", items_summary=None
    )
    assert broken.is_readable is False and broken.unreadable_reason

    receipt = ReceiptExtraction(
        is_readable=True,
        date="05.03.2025",
        merchant="Dalma Garden Mall",
        total_amount=2500.0,
        currency="AMD",
        category="Groceries",
        items_summary="bread 400g — 150; milk 1l — 250",
    )
    assert receipt.date == "2025-03-05"

    record = Expense(
        date=date(2025, 3, 5),
        merchant="Coffee shop",
        category="Cafes and restaurants",
        amount=2500,
        currency="AMD",
    )
    assert record.as_row() == [
        "2025-03-05",
        "Coffee shop",
        "Cafes and restaurants",
        2500.0,
        "AMD",
        "",
        "photo",
        "",
    ]
    parsed = Expense.from_row(
        ["05.03.2025", "Coffee shop", "Cafes and restaurants", "2500", "AMD", "latte", "photo", ""]
    )
    assert parsed is not None
    assert parsed.amount == 2500.0 and parsed.date == date(2025, 3, 5)
    assert Expense.from_row(["", "", "", "", "", "", "", ""]) is None
    print("✓ Pydantic schemas (receipt, expense, guard against empty totals)")


def check_weak_extraction() -> None:
    """The two-tier trigger: which primary-model results deserve a fallback retry."""
    strong = ReceiptExtraction(
        is_readable=True,
        date="05.03.2025",
        merchant="Coffee shop",
        total_amount=2500.0,
        currency="AMD",
        category="Cafes and restaurants",
        items_summary="latte — 1200; croissant — 1300",
    )
    assert not is_weak_extraction(strong)

    def variant(**changes: object) -> ReceiptExtraction:
        return strong.model_copy(update=changes)

    assert is_weak_extraction(variant(is_readable=False, unreadable_reason="blurry"))
    assert is_weak_extraction(variant(items_summary=None))
    assert is_weak_extraction(variant(items_summary="item name unclear — 100"))
    assert is_weak_extraction(variant(merchant=None))
    print("✓ weak-extraction detection (the two-tier retry trigger)")


def check_report_aggregation() -> None:
    current = [
        Expense(
            date=date(2025, 5, 2),
            merchant="Yerevan City",
            category="Groceries",
            amount=10000,
            currency="AMD",
        ),
        Expense(
            date=date(2025, 5, 3),
            merchant="Yerevan City",
            category="Groceries",
            amount=5000,
            currency="AMD",
        ),
        Expense(
            date=date(2025, 5, 10),
            merchant="Taxi",
            category="Transport",
            amount=1500,
            currency="AMD",
        ),
        Expense(
            date=date(2025, 5, 11),
            merchant="Yandex Plus",
            category="Subscriptions and telecom",
            amount=300,
            currency="RUB",
        ),
    ]
    previous = [
        Expense(
            date=date(2025, 4, 1),
            merchant="Yerevan City",
            category="Groceries",
            amount=7500,
            currency="AMD",
        ),
    ]
    summary = build_summary(current, previous, month="2025-05", prev_month="2025-04")
    assert summary.currencies["AMD"].total == 16500.0
    assert summary.currencies["AMD"].receipts == 3
    assert summary.currencies["AMD"].by_category["Groceries"] == 15000.0
    assert summary.currencies["RUB"].total == 300.0
    assert summary.prev_month_totals == {"AMD": 7500.0}
    assert summary.changes_pct["AMD"] == 120.0  # (16500 - 7500) / 7500 * 100
    assert summary.changes_pct["RUB"] is None
    assert "Groceries" in summary.to_prompt_json()
    print("✓ monthly report aggregation (plain Python, no LLM)")


def check_image_compression() -> None:
    source = Image.new("RGB", (2000, 1000), color=(200, 30, 30))
    raw = io.BytesIO()
    source.save(raw, format="PNG")
    compressed = compress_receipt_image(raw.getvalue())
    with Image.open(io.BytesIO(compressed)) as result:
        assert result.format == "JPEG"
        assert result.size == (1024, 512)
        assert len(compressed) < len(raw.getvalue())
    print("✓ receipt photo compression (1024px, JPEG-80)")


def check_logging_degradation() -> None:
    """The log file handler must fail softly, not spam a traceback per record.

    Two server realities: the log directory can disappear (a Docker bind mount
    whose source was deleted from the host) and the log file itself can be
    deleted while the bot is running. A traceback on every log line is the
    wrong answer to either.
    """
    record = logging.LogRecord(
        "selfcheck", logging.INFO, __file__, 1, "hello", None, None
    )

    # A missing directory: exactly the FileNotFoundError from the server logs.
    gone_dir = Path(tempfile.mkdtemp(prefix="selfcheck-logging-"))
    missing = DailySizeRotatingFileHandler(
        gone_dir / "no" / "such" / "bot.log", max_bytes=1024, backup_count=3
    )
    stderr = io.StringIO()
    with redirect_stderr(stderr):
        missing.emit(record)  # OSError → ONE warning …
        missing.emit(record)  # … and silence for the records that follow
        missing.emit(record)
    output = stderr.getvalue()
    assert "File logging unavailable" in output
    assert output.count("File logging unavailable") == 1
    assert "Traceback" not in output

    # The log file deleted from the host: rotation skips the rename, the next
    # record recreates the file — no crash, no disabled file logging.
    work_dir = Path(tempfile.mkdtemp(prefix="selfcheck-logging-"))
    log_file = work_dir / "bot.log"
    log_file.write_text("day one\n", encoding="utf-8")
    rotating = DailySizeRotatingFileHandler(log_file, max_bytes=1024, backup_count=3)
    rotating.emit(record)  # opens the stream and writes
    # Close the stream before deleting the file: doRollover closes it before
    # rotating anyway, and Windows refuses to unlink a file that is open.
    assert rotating.stream is not None
    rotating.stream.close()
    rotating.stream = None
    log_file.unlink()
    stderr = io.StringIO()
    with redirect_stderr(stderr):
        rotating.doRollover()  # rename of a missing source: skipped
        rotating.emit(record)  # bot.log is back and keeps growing
    assert log_file.exists()
    assert "File logging unavailable" not in stderr.getvalue()

    missing.close()
    rotating.close()
    shutil.rmtree(gone_dir, ignore_errors=True)
    shutil.rmtree(work_dir, ignore_errors=True)
    print("✓ logging: missing dir → one warning; deleted file → rotation survives")


def check_llm_factory() -> None:
    """The factory: openai and deepseek build offline, others fail clearly."""
    # _env_file=None: the check must not depend on (or leak) the developer's
    # real .env — e.g. a real DEEPSEEK_API_KEY would silently satisfy the
    # "provider without its key" assertions below.
    settings = Settings(
        _env_file=None,
        TELEGRAM_BOT_TOKEN="x" * 30,
        ALLOWED_USER_IDS={111111111},
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="sk-offline-selfcheck",
        OPENAI_MODEL="gpt-6-luna",
        GOOGLE_SHEET_ID="dummy-sheet-id",
    )
    model = create_chat_model(settings, timeout=60.0)
    assert isinstance(model, BaseChatModel)

    # A typo in LLM_PROVIDER fails at Settings() with a did-you-mean hint
    # (this exact failure once looked like ".env is not being read").
    try:
        Settings(
            _env_file=None,
            TELEGRAM_BOT_TOKEN="x" * 30,
            ALLOWED_USER_IDS={111111111},
            LLM_PROVIDER="deepseekkk",
            GOOGLE_SHEET_ID="dummy-sheet-id",
        )
    except ValidationError as exc:
        assert "Did you mean 'deepseek'" in str(exc), "the typo hint should name the close match"
    else:
        raise AssertionError("A typo in LLM_PROVIDER should fail validation")

    # deepseek: the same ChatOpenAI client, pointed at the DeepSeek endpoint.
    deepseek = settings.model_copy(
        update={"LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "sk-offline-deepseek"}
    )
    ds_model = create_chat_model(deepseek, timeout=60.0)
    assert isinstance(ds_model, BaseChatModel)
    assert getattr(ds_model, "model_name", "") == "deepseek-flash", ds_model.model_name
    assert "api.deepseek.com" in str(getattr(ds_model, "openai_api_base", ""))
    # model= override (how the fallback vision tier is built)
    override = create_chat_model(deepseek, timeout=60.0, model="deepseek-v4-pro")
    assert getattr(override, "model_name", "") == "deepseek-v4-pro", override.model_name

    # A selected provider without its key must fail with a clear message.
    no_key = settings.model_copy(update={"LLM_PROVIDER": "deepseek"})
    try:
        create_chat_model(no_key, timeout=60.0)
    except ValueError:
        pass
    else:
        raise AssertionError("deepseek without DEEPSEEK_API_KEY should have raised ValueError")

    for provider in ("anthropic", "gemini"):
        future = settings.model_copy(update={"LLM_PROVIDER": provider})
        try:
            create_chat_model(future, timeout=60.0)
        except ProviderNotAvailableError:
            pass
        else:
            raise AssertionError(f"{provider} should have raised ProviderNotAvailableError")

    unknown = settings.model_copy(update={"LLM_PROVIDER": "skynet"})
    try:
        create_chat_model(unknown, timeout=60.0)
    except ValueError:
        pass
    else:
        raise AssertionError("An unknown provider should have raised ValueError")

    # The structured-output method per provider: OpenAI's native json_schema
    # is a guarantee of their API only; tool calling for everything else
    # (deepseek silently ignores json_schema strictness and sometimes wraps
    # the JSON in ```json fences, which crashes the strict post-parser).
    assert structured_output_method(settings) == "json_schema"
    relay = settings.model_copy(
        update={"OPENAI_BASE_URL": "https://openrouter.example/api/v1"}
    )
    assert structured_output_method(relay) == "function_calling"
    assert structured_output_method(deepseek) == "function_calling"
    print("✓ LLM factory: openai/deepseek build, missing keys and future providers raise")


def check_engine_construction() -> None:
    """AIEngine builds all chains and the agent offline — no API keys, no network."""
    settings = Settings(
        _env_file=None,
        TELEGRAM_BOT_TOKEN="x" * 30,
        ALLOWED_USER_IDS={111111111},
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="sk-offline-selfcheck",
        OPENAI_MODEL="gpt-6-luna",
        GOOGLE_SHEET_ID="dummy-sheet-id",
    )
    sheets = SheetsClient(sheet_id="dummy", credentials_file=Path("credentials.json"))
    engine = AIEngine(sheets=sheets, settings=settings)
    assert engine is not None

    # The same chains must build with the deepseek provider selected.
    deepseek = settings.model_copy(
        update={"LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "sk-offline-deepseek"}
    )
    deepseek_engine = AIEngine(sheets=sheets, settings=deepseek)
    assert deepseek_engine is not None
    print("✓ AIEngine: chains and the agent build for openai and deepseek (no network)")


async def check_agent_graph() -> None:
    """The agent graph (a mirror of the AIEngine settings) with a fake model."""

    def prompt(state: dict[str, Any]) -> list[Any]:
        # The create_react_agent contract: a callable prompt returns the FULL
        # message list sent to the model (system + conversation).
        return [SystemMessage(content="system")] + list(state.get("messages", []))

    def trim_history(state: dict[str, Any]) -> dict[str, Any]:
        messages = state.get("messages", [])
        if len(messages) <= 2:
            return {}
        excess = messages[: len(messages) - 2]
        return {"messages": [RemoveMessage(id=message.id) for message in excess]}

    agent = create_react_agent(
        model=EchoModel(),
        tools=[],
        checkpointer=MemorySaver(),
        prompt=RunnableLambda(prompt),
        pre_model_hook=trim_history,
    )
    config = {"configurable": {"thread_id": "selfcheck"}}
    first = await agent.ainvoke({"messages": [HumanMessage(content="hi")]}, config=config)
    assert first["messages"][-1].content == "ok"
    seen = EchoModel.received[-1]
    assert any(isinstance(m, SystemMessage) for m in seen), (
        "the model must receive the system prompt"
    )
    assert any(isinstance(m, HumanMessage) and m.content == "hi" for m in seen), (
        "the model must receive the user question: a callable prompt that returns "
        "only the system message hides every question from the model"
    )
    second = await agent.ainvoke(
        {"messages": [HumanMessage(content="one more question")]}, config=config
    )
    assert second["messages"][-1].content == "ok"
    state = await agent.aget_state(config)
    assert len(state.values.get("messages", [])) <= 3
    print("✓ LangGraph: the agent, MemorySaver and history trimming work")


def _force_utf8_console() -> None:
    """On Windows, force UTF-8 output: redirected stdout uses cp1252 by default
    and crashes on the ✓ emoji (interactive consoles are usually fine)."""
    for stream in (sys.stdout, sys.stderr):
        with suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")


async def main() -> None:
    _force_utf8_console()
    check_helpers()
    check_schemas()
    check_weak_extraction()
    check_report_aggregation()
    check_image_compression()
    check_logging_degradation()
    check_llm_factory()
    check_engine_construction()
    await check_agent_graph()
    print("\n✅ All offline checks passed: the environment and the code are fine.")


if __name__ == "__main__":
    asyncio.run(main())
