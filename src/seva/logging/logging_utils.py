import logging
import re
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional


LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_ACTIVE_LOG_PATH: ContextVar[Optional[str]] = ContextVar("active_log_path", default=None)


@dataclass
class LogContext:
    log_path: Path


def configure_console_logging(level: int = logging.INFO) -> None:
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    for handler in root_logger.handlers:
        if getattr(handler, "_student_engagement_console", False):
            handler.setLevel(level)
            handler.setFormatter(formatter)
            return

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    console_handler._student_engagement_console = True
    root_logger.addHandler(console_handler)


def get_logger(name: str) -> logging.Logger:
    configure_console_logging()
    return logging.getLogger(name)


def get_active_log_path() -> Optional[str]:
    return _ACTIVE_LOG_PATH.get()


@contextmanager
def run_logging_context(
    stem: str,
    suffix: str = "",
    log_dir: str = "results/logs",
    level: int = logging.INFO,
) -> Iterator[LogContext]:
    configure_console_logging(level)

    output_dir = Path(log_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = _safe_log_stem(stem)
    name_parts = [safe_stem]
    if suffix:
        name_parts.append(_safe_log_stem(suffix))
    name_parts.append(timestamp)
    log_path = output_dir / f"{'_'.join(name_parts)}.log"

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.addHandler(file_handler)
    token = _ACTIVE_LOG_PATH.set(str(log_path))

    logger = logging.getLogger("logging")
    logger.info("Log file started: %s", log_path)
    try:
        yield LogContext(log_path=log_path)
    finally:
        logger.info("Log file closed: %s", log_path)
        _ACTIVE_LOG_PATH.reset(token)
        root_logger.removeHandler(file_handler)
        file_handler.close()


def _safe_log_stem(value: str) -> str:
    value = Path(str(value)).stem
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")
    return value or "run"
