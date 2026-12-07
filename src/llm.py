"""The chat model factory: the single place where the LLM provider is chosen.

Ready now: openai (ChatOpenAI, gpt-6-luna by default).
Kept for the future: anthropic and gemini — their packages are intentionally
NOT added to the dependencies; the branches below fail with a clear hint
about what to install.

How to add a provider (3 steps, nothing else in the project changes):
1. Package:     uv add "langchain-anthropic>=1,<2"
2. Settings:    ANTHROPIC_API_KEY / ANTHROPIC_MODEL fields in src/config.py
3. Branch:      a lazy import + construction inside create_chat_model()
                (lazy, so the package loads only when the provider is really
                chosen, and others do not pay for an unused dependency).

The rest of the code (prompts, Pydantic schemas, LCEL chains, the LangGraph
agent, reports) is provider-agnostic: it only sees the BaseChatModel interface.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from .config import Settings


class ProviderNotAvailableError(RuntimeError):
    """The provider is declared, but its package/settings are not wired up yet."""


def create_chat_model(settings: Settings, *, timeout: float) -> BaseChatModel:
    """Build a chat model from the settings (LLM_PROVIDER decides which one).

    Decisions shared by all providers live here, not at the call sites:
    temperature=0 (deterministic and cheap) and max_retries=0 (the single
    retry is done by .with_retry() in the chain, see ai_engine).
    """
    provider = settings.LLM_PROVIDER

    if provider == "openai":
        # The package is already in the dependencies. For OpenAI-compatible
        # endpoints (OpenRouter, vLLM, Ollama, ...) add base_url=... here too.
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.OPENAI_MODEL,
            # temperature=0,
            api_key=settings.OPENAI_API_KEY,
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
        f"Unknown LLM_PROVIDER={provider!r}. Available: openai (works), "
        "anthropic and gemini (after installing their packages, see src/llm.py)."
    )
