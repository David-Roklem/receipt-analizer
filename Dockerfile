# syntax=docker/dockerfile:1

# receipt-analyzer — image for the Telegram bot (long polling, no ports needed)
FROM python:3.12-slim

# uv is copied from the official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# PYTHONUNBUFFERED: log lines appear in `docker logs` / Dozzle immediately
# PATH: the project venv created by `uv sync` is used directly
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies as a separate layer: rebuilt only when uv.lock changes
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# The application itself (scripts/ and tests stay on the dev machine)
COPY src/ src/

# Non-root user; uid 1000 matches the typical server user that owns ./logs
RUN useradd --uid 1000 --system --no-create-home appuser
USER appuser

# LOG_DIR=logs resolves to /app/logs (bind-mounted in docker-compose.yml);
# logs of other levels keep going to stdout/stderr, visible in Dozzle
CMD ["python", "-m", "src.bot"]
