"""Logging configuration utilities."""

from __future__ import annotations

import logging


def setup_logging(verbose: bool) -> None:
    """Configure root logging.

    Args:
        verbose: If True, set log level to DEBUG; otherwise INFO.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
