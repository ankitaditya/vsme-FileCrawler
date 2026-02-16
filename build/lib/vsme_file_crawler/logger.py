"""
Central logging configuration for vSME File Crawler.

Features:
- Console logging with colored levels
- Optional file logging
- JSON-friendly structured logs
- Central logger for all modules
"""

import logging
import sys
from pathlib import Path
from typing import Optional

class VSMeLogger:
    """
    Singleton-style logger initializer.
    Usage:
        logger = VSMeLogger.get_logger("vsme").getLogger()
        logger.info("Hello world")
    """

    _logger_initialized = False

    @staticmethod
    def setup_logger(
        name: str = "vSME",
        level: str = "INFO",
        log_file: Optional[Path] = None,
        file_level: str = "DEBUG",
        enable_console: bool = True,
        enable_file: bool = True
    ) -> logging.Logger:
        """
        Sets up and returns a logger with console + file handlers.

        Args:
            name (str): Logger name
            level (str): Console log level
            log_file (Path, optional): Path to file log
            file_level (str): Log level for file
            enable_console (bool): Enable console logging
            enable_file (bool): Enable file logging
        """
        logger = logging.getLogger(name)

        if VSMeLogger._logger_initialized:
            return logger

        logger.setLevel(logging.DEBUG)  # Capture everything; handlers filter levels

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        if enable_console:
            ch = logging.StreamHandler(sys.stdout)
            ch.setLevel(getattr(logging, level.upper(), logging.INFO))
            ch.setFormatter(formatter)
            logger.addHandler(ch)

        if enable_file and log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
            fh.setLevel(getattr(logging, file_level.upper(), logging.DEBUG))
            fh.setFormatter(formatter)
            logger.addHandler(fh)

        # prevent logging duplication
        logger.propagate = False

        VSMeLogger._logger_initialized = True
        return logger

# -----------------------------
# Convenience method
# -----------------------------
def get_logger(
    name: str = "vSME",
    level: str = "INFO",
    log_file: Optional[Path] = None
) -> logging.Logger:
    """
    Simple helper to get a ready-to-use logger.
    """
    return VSMeLogger.setup_logger(name=name, level=level, log_file=log_file)
