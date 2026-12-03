"""Centralized logging utilities for EVOX-AI."""

import logging
from pathlib import Path

EVOX_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
EVOX_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str = "evox",
    level: str | int = "INFO",
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Create or retrieve a configured EVOX-AI logger without duplicate handlers.

    Args:
        name: Logger name. Prefixed with ``evox.`` if not already ``evox`` or
            starting with ``evox.``.
        level: Logging level (e.g., ``"INFO"``, ``"DEBUG"``, or ``logging.INFO``).
        log_file: Optional file path for writing log records.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    logger_name = name if name == "evox" or name.startswith("evox.") else f"evox.{name}"
    logger = logging.getLogger(logger_name)

    resolved_level = (
        getattr(logging, level.upper(), logging.INFO) if isinstance(level, str) else level
    )
    logger.setLevel(resolved_level)
    logger.propagate = False

    formatter = logging.Formatter(fmt=EVOX_LOG_FORMAT, datefmt=EVOX_DATE_FORMAT)

    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    ):
        console_handler = logging.StreamHandler()
        console_handler.setLevel(resolved_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_file is not None:
        target_path = Path(log_file).resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        has_file_handler = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == target_path
            for h in logger.handlers
        )
        if not has_file_handler:
            file_handler = logging.FileHandler(target_path, encoding="utf-8")
            file_handler.setLevel(resolved_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger
