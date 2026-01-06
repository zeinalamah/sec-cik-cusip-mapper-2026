"""Consistent logger configuration for the mapping project.

Each module should obtain a logger via `get_logger(__name__)` rather
than instantiating logging objects directly.  The returned loggers are
configured to write messages both to the console and to a rotating file
under the `logs/` directory defined in `config.py`.  Log files are
rotated at 5 MB and up to three backups are kept.
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from . import config


def get_logger(name: str, *, log_file: Optional[str] = None) -> logging.Logger:
    """Create or return a configured logger.

    The first call with a given name will configure a logger instance
    with one console handler and one file handler.  Subsequent calls
    with the same name will return the same logger.  If a custom
    filename is not provided the module name (with dots replaced by
    underscores) and `.log` extension is used.

    Args:
        name: A dotted name, typically `__name__` of the caller.
        log_file: Optional override for the log file name.  If set,
            this value will be used instead of the derived one.

    Returns:
        A configured `logging.Logger` instance.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    # Set encoding for Windows to handle Unicode characters
    if hasattr(ch, 'stream') and hasattr(ch.stream, 'reconfigure'):
        ch.stream.reconfigure(encoding='utf-8')
    logger.addHandler(ch)

    # File handler
    if log_file is None:
        log_file = name.replace(".", "_") + ".log"
    log_path: Path = config.LOG_DIR / log_file
    fh = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    logger.propagate = False
    return logger

__all__ = ["get_logger"]