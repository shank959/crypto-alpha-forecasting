from __future__ import annotations

import logging
import os

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def get_logger(name: str | None = None, level: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name if name is not None else __name__)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(_DEFAULT_FORMAT)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    env_level = os.environ.get("LOG_LEVEL", "INFO")
    use_level = level if level is not None else env_level
    logger.setLevel(getattr(logging, use_level.upper(), logging.INFO))
    logger.propagate = False
    return logger
