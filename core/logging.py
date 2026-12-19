"""Logging setup for LiMu Helios."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_CONFIGURED = False


def setup_logging(log_file: Path, level: str = "INFO") -> logging.Logger:
    """Configure a rotating log file once per process."""
    global _CONFIGURED
    root = logging.getLogger("helios")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if _CONFIGURED:
        return root
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(log_file, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a child logger; handlers are added by setup_logging."""
    return logging.getLogger(f"helios.{name}")
