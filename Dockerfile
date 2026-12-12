# syntax=docker/dockerfile:1

# receipt-analyzer — image for the Telegram bot (long polling, no ports needed)
FROM python:3.12-slim

# uv is copied from the official image. Pinned to the same version as the
# local uv that writes uv.lock (and setup-uv in CI): a floating :latest could
# one day change behavior and break the build — bump it deliberately.
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/

# PYTHONUNBUFFERED: log lines appear in `docker logs` / Dozzle immediately
# PATH: the project venv created by `uv sync` is used directly
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# System tzdata: python:3.12-slim ships none, and without /usr/share/zoneinfo
# glibc ignores the TZ env var set in docker-compose.yml — time.localtime (log
# timestamps, the midnight file rotation) would stay UTC. The bot itself and
# the scheduler are unaffected: they use zoneinfo + the pip `tzdata` package.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

# Dependencies as a separate layer: rebuilt only when uv.lock changes. The
# cache mount keeps uv's download cache across builds on the server, so a
# lock bump (or a pruned layer cache) downloads only the delta, not all pkgs.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

# The application itself (scripts/ and tests stay on the dev machine)
COPY src/ src/

# Non-root user; uid 1000 matches the typical server user that owns ./logs
RUN useradd --uid 1000 --system --no-create-home appuser

# A writable fallback for /app/logs inside the image: if the container is ever
# started without the ./logs bind mount (a bare `docker run`, an older compose
# file), the bot still has a directory to write its log file into instead of
# a missing /app/logs. With the bind mount active this copy is just shadowed.
RUN mkdir -p /app/logs && chown 1000:1000 /app/logs

USER appuser

# LOG_DIR=logs resolves to /app/logs (bind-mounted in docker-compose.yml);
# logs of other levels keep going to stdout/stderr, visible in Dozzle
CMD ["python", "-m", "src.bot"]
