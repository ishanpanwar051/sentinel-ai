"""Structured JSON logging setup for SentinelAI API."""

from __future__ import annotations

import logging
import sys

from pythonjsonlogger import json as jsonlogger


def configure_logging(level_name: str = "INFO") -> None:
    """Configure structured JSON console logging."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)

    # Clear existing duplicate handlers
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    formatter = jsonlogger.JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        rename_fields={"asctime": "timestamp", "levelname": "level", "name": "logger"},
    )
    handler.setFormatter(formatter)
    root.addHandler(handler)
