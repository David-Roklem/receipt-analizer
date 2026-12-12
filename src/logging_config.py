"""Logging configuration: console (for Docker/Dozzle) plus a rotating log file.

Three handlers are attached to the root logger, so every ``logging.getLogger``
call in the project (aiogram, LangChain, gspread …) is covered:

* **stdout** — records below WARNING (``docker logs`` / Dozzle show these live);
* **stderr** — WARNING and above (errors stand out in Docker and Dozzle);
* a **file** that survives restarts: rotated daily at midnight, plus an extra
  safety rotation when a single day's file grows past ``LOG_MAX_BYTES``.

The settings live in :mod:`src.config` (``LOG_LEVEL``, ``LOG_DIR``,
``LOG_MAX_BYTES``, ``LOG_BACKUP_DAYS``) — everything is read from ``.env``.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from contextlib import suppress
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from .config import Settings

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-24s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

LOG_FILE_NAME = "bot.log"

# Rotated file names: bot.log.2026-12-08, bot.log.2026-12-08.1, .2, …
_ROTATED_NAME_RE = re.compile(r"(?P<date>\d{4}-\d{2}-\d{2})(?:\.(?P<part>\d+))?")

# Too chatty at INFO: only their warnings and errors are kept.
NOISY_LOGGERS = ("httpx", "apscheduler", "openai", "gspread", "google")


class DailySizeRotatingFileHandler(TimedRotatingFileHandler):
    """Rotate daily at midnight, and also when the file exceeds ``max_bytes``.

    The stdlib has a by-time handler (``TimedRotatingFileHandler``) and a
    by-size one (``RotatingFileHandler``), but not both at once — hence this
    subclass. Extra size-triggered rotations on the same day get numeric
    suffixes (``bot.log.2026-07-05.1``, ``.2``, …); the stock doRollover would
    either overwrite the midnight copy (Python ≤ 3.13) or skip the rotation
    entirely ("already rolled over", Python ≥ 3.14). Rotated files beyond
    ``backup_count`` are deleted by :meth:`getFilesToDelete`.
    """

    def __init__(
        self, filename: Path, *, max_bytes: int, backup_count: int
    ) -> None:
        super().__init__(
            filename,
            when="MIDNIGHT",
            backupCount=backup_count,
            encoding="utf-8",
            delay=True,
        )
        # 0 disables the size cap (rotate by day only).
        self.max_bytes = max_bytes
        # Set after the first OSError: the "file logging unavailable" warning
        # must be printed once, not on every record (see handleError).
        self._file_logging_warned = False

    def handleError(self, record: logging.LogRecord) -> None:
        """Environmental failures get ONE warning; real bugs keep the traceback.

        The stock ``handleError`` prints a full traceback — and the logging
        machinery calls it on every subsequent record, so an unwritable log
        directory (a Docker bind mount whose source was deleted from the host,
        wrong ownership, a full disk) spams a traceback per log line while the
        bot keeps running on its console handlers. An OSError is not a bug
        worth re-reporting: file logging bows out with a single message on
        stderr (visible in ``docker logs`` / Dozzle) and stays silent after.
        Anything that is not an OSError keeps the stock behavior.
        """
        exc = sys.exc_info()[1]
        if not isinstance(exc, OSError):
            super().handleError(record)
            return
        if not self._file_logging_warned:
            self._file_logging_warned = True
            with suppress(Exception):
                if self.stream:
                    self.stream.close()
                    self.stream = None
            print(
                f"⚠️  File logging unavailable: {self.baseFilename} "
                f"({exc.strerror or exc}). Console logging (Docker/Dozzle) "
                "continues; check the logs/ mount and restart the container "
                "to restore the log file.",
                file=sys.stderr,
                flush=True,
            )

    def shouldRollover(self, record: logging.LogRecord) -> bool:
        """Rollover when the day is over or the file has grown past max_bytes."""
        if super().shouldRollover(record):
            return True
        if self.max_bytes <= 0:
            return False
        if self.stream is None:  # delay=True: the file opens on the first record
            self.stream = self._open()
        # 'a' mode on Windows needs an explicit seek before tell()
        # (the same trick stdlib's RotatingFileHandler uses).
        self.stream.seek(0, os.SEEK_END)
        message = f"{self.format(record)}\n"
        return self.stream.tell() + len(message.encode("utf-8")) >= self.max_bytes

    def doRollover(self) -> None:
        """A full override: the stock doRollover cannot rotate twice a day."""
        if self.stream:
            self.stream.close()
            self.stream = None

        current_time = int(time.time())
        # The closed interval is [rolloverAt - interval, rolloverAt): name the
        # file after its start, so a file closed at 00:00 belongs to yesterday.
        # (DST zones can be off by one day around a transition — not our case.)
        interval_start = self.rolloverAt - self.interval
        # Advance the timer first: even if the rotation below fails halfway,
        # we must not re-trigger it on every next record.
        self.rolloverAt = self.computeRollover(current_time)

        time_tuple = (
            time.gmtime(interval_start) if self.utc else time.localtime(interval_start)
        )
        target = self.baseFilename + "." + time.strftime(self.suffix, time_tuple)
        if os.path.exists(target):
            # A size-triggered rollover later the same day: .1, .2, …
            index = 1
            while os.path.exists(f"{target}.{index}"):
                index += 1
            target = f"{target}.{index}"

        # The source may be gone (bot.log deleted from the host while the
        # bot was running): nothing to rotate, the next emit recreates it.
        # Other rename errors still surface via handleError.
        with suppress(FileNotFoundError):
            self.rotate(self.baseFilename, target)
        if self.backupCount > 0:
            for file in self.getFilesToDelete():
                with suppress(OSError):  # already gone — not worth crashing the logger
                    os.remove(file)
        if not self.delay:
            self.stream = self._open()

    def getFilesToDelete(self) -> list[str]:
        """Rotated files beyond backup_count, oldest first.

        An override: Python 3.14 changed the stock suffix matching, and it
        never recognized the ``.1``/``.2`` overflow parts anyway. Sorting by
        the parsed (date, part) also keeps ``.10`` after ``.2``, which a plain
        string sort would not.
        """
        dir_name, base_name = os.path.split(self.baseFilename)
        prefix = base_name + "."
        dated: list[tuple[tuple[str, int], str]] = []
        for file_name in os.listdir(dir_name):
            if not file_name.startswith(prefix):
                continue
            match = _ROTATED_NAME_RE.fullmatch(file_name[len(prefix):])
            if match:
                key = (match.group("date"), int(match.group("part") or 0))
                dated.append((key, file_name))
        dated.sort()
        excess = len(dated) - self.backupCount
        if excess <= 0:
            return []
        return [os.path.join(dir_name, name) for _, name in dated[:excess]]


def setup_logging(settings: Settings) -> Path:
    """Configure the root logger; returns the log file path (for the startup message)."""
    # On Windows the console is not always UTF-8 by default and emoji in log
    # messages would break the output; in Docker this reconfigure is a no-op.
    for stream in (sys.stdout, sys.stderr):
        with suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")

    log_dir = settings.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / LOG_FILE_NAME

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    root = logging.getLogger()
    root.setLevel(logging.getLevelName(settings.LOG_LEVEL))
    for handler in root.handlers[:]:  # idempotent re-configuration (tests)
        root.removeHandler(handler)

    console_out = logging.StreamHandler(sys.stdout)
    console_out.setLevel(logging.DEBUG)
    console_out.addFilter(lambda record: record.levelno < logging.WARNING)

    console_err = logging.StreamHandler(sys.stderr)
    console_err.setLevel(logging.WARNING)

    file_handler = DailySizeRotatingFileHandler(
        log_file,
        max_bytes=settings.LOG_MAX_BYTES,
        backup_count=settings.LOG_BACKUP_DAYS,
    )

    for handler in (console_out, console_err, file_handler):
        handler.setFormatter(formatter)
        root.addHandler(handler)

    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    return log_file
