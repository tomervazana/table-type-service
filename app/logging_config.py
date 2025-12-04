# app/logging_config.py
import logging
import sys

from .config import settings

def configure_logging() -> None:
    """Configure root logger for the service."""
    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        stream=sys.stdout,
    )
