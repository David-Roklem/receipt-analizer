"""receipt-analyzer: a Telegram bot that tracks expenses from receipt photos.

Stack: aiogram 3 (long polling) + LangChain/LangGraph (gpt-6-luna) +
Google Sheets (gspread) + APScheduler. Dependencies are managed with uv
(pyproject.toml + uv.lock).
"""
