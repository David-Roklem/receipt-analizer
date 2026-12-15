"""The chat model factory: the single place where the LLM provider is chosen.

Ready now:
- openai (ChatOpenAI, gpt-6-luna by default; OPENAI_BASE_URL can point it
  at any OpenAI-compatible endpoint — OpenRouter, vLLM, Ollama, ...);
- deepseek — also ChatOpenAI, but with the DeepSeek base_url and key:
  their API is OpenAI-compatible and deepseek-flash (DeepSeek-V4.1) accepts
  images in chat completions, so receipt photos work with no extra package;
  the structured-output method per provider is also decided here (see
  structured_output_method below).
Kept for the future: anthropic and gemini — their packages are intentionally
NOT added to the dependencies; the branches below fail with a clear hint
about what to install.

How to add a provider (3 steps, nothing else in the project changes):
1. Package:     uv add "langchain-anthropic>=1,<2"
                (not needed for OpenAI-compatible providers — reuse the
                openai/deepseek pattern: base_url + key)
2. Settings:    ANTHROPIC_API_KEY / ANTHROPIC_MODEL fields in src/config.py
                (+ a branch in the primary_model/fallback_model properties)
3. Branch:      a lazy import + construction inside create_chat_model()
                (lazy, so the package loads only when the provider is really
                chosen, and others do not pay for an unused dependency).

The rest of the code (prompts, Pydantic schemas, LCEL chains, the LangGraph
agent, reports) is provider-agnostic: it only sees the BaseChatModel
interface. The single exception: the with_structured_output() method is
picked per provider by structured_output_method() below.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from .config import Settings


class ProviderNotAvailableError(RuntimeError):
    """The provider is declared, but its package/settings are not wired up yet."""


def structured_output_method(settings: Settings) -> str:
    """The with_structured_output() method the provider actually honors.

    langchain-openai defaults to method="json_schema" — OpenAI's native
    strict Structured Outputs, where the API itself guarantees clean JSON.
    DeepSeek (and any OpenAI-compatible relay behind OPENAI_BASE_URL:
    OpenRouter, vLLM, ...) accepts the parameter but does NOT enforce it —
    the model sometimes wraps the JSON in ```json fences, and the OpenAI
    SDK's strict post-parser then dies with "Invalid JSON" mid-chain.
    Tool calling (method="function_calling") is the mode those endpoints
    support reliably: the JSON arrives as tool-call arguments, which are
    parsed separately from the free-form content.

    Note for future providers (anthropic, gemini): their
    with_structured_output signatures differ from langchain-openai — pick
    the approach where the chains are built when wiring them up.
    """
    if settings.LLM_PROVIDER == "openai" and not settings.OPENAI_BASE_URL:
        return "json_schema"
    return "function_calling"


def create_chat_model(
    settings: Settings, *, timeout: float, model: str | None = None
) -> BaseChatModel:
    """Build a chat model from the settings (LLM_PROVIDER decides which one).

    ``model`` overrides the provider's default model — used for the fallback
    vision tier (a more accurate model, see src/ai_engine.py); without it the
    provider's primary model is built.

    Decisions shared by all providers live here, not at the call sites:
    temperature is not set at all (the gpt-6 models reject the parameter, and
    deepseek-flash then runs with its own default) and max_retries=0 (the
    single retry is done by .with_retry() in the chain, see ai_engine).
    API keys are checked here (not in config validation), so a setup with a
    single provider never requires the other providers' keys.
    """
    provider = settings.LLM_PROVIDER

    if provider == "openai":
        if not settings.OPENAI_API_KEY:
            raise ValueError(
                "LLM_PROVIDER=openai requires OPENAI_API_KEY — add it to .env "
                "(see .env.example)"
            )
        # The package is already in the dependencies. For OpenAI-compatible
        # endpoints (OpenRouter, vLLM, Ollama, ...) set OPENAI_BASE_URL.
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model or settings.OPENAI_MODEL,
            # temperature=0,
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL or None,
            timeout=timeout,
            max_retries=0,
        )

    if provider == "deepseek":
        # Same ChatOpenAI client as for openai: the DeepSeek API speaks the
        # OpenAI chat-completions format, and deepseek-flash reads images
        # (receipt photos) directly in the messages. No extra dependency.
        # Docs: https://api-docs.deepseek.com
        if not settings.DEEPSEEK_API_KEY:
            raise ValueError(
                "LLM_PROVIDER=deepseek requires DEEPSEEK_API_KEY — create one at "
                "platform.deepseek.com and add it to .env"
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model or settings.DEEPSEEK_MODEL,
            api_key=settings.DEEPSEEK_API_KEY,
            base_url=settings.DEEPSEEK_BASE_URL,
            timeout=timeout,
            max_retries=0,
        )

    if provider == "anthropic":
        # Template for the future:
        #   from langchain_anthropic import ChatAnthropic
        #   return ChatAnthropic(
        #       model=settings.ANTHROPIC_MODEL,
        #       api_key=settings.ANTHROPIC_API_KEY,
        #       timeout=timeout,
        #       max_retries=0,
        #   )
        raise ProviderNotAvailableError(
            "LLM_PROVIDER=anthropic is not wired up yet. Install the package "
            "(uv add 'langchain-anthropic>=1,<2') and add ANTHROPIC_API_KEY / "
            "ANTHROPIC_MODEL fields to src/config.py — see the branch template "
            "in src/llm.py."
        )

    if provider == "gemini":
        raise ProviderNotAvailableError(
            "LLM_PROVIDER=gemini is not wired up yet. Install the package "
            "(uv add 'langchain-google-genai') and add GOOGLE_API_KEY / "
            "GEMINI_MODEL fields to src/config.py."
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER={provider!r}. Available: openai and deepseek (both "
        "work), anthropic and gemini (after installing their packages, see src/llm.py)."
    )
