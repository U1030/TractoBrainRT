"""
logger.py
---------

Custom logger utility for consistent terminal logging with colored levels.

Features
--------
- Color-coded logging for INFO, WARNING, ERROR, SUCCESS, etc.
- Special cyan highlight for step separators (e.g., headers, "──────").
- Automatically handles multiple modules using logger names.
- Works only in interactive terminals (TTY).

Dependencies
------------
- logging
- sys
"""

import logging
import sys


class ColoredFormatter(logging.Formatter):
    """
    Custom formatter to add ANSI colors to log messages based on severity.

    Colors
    ------
    DEBUG     : blue
    INFO      : white
    WARNING   : yellow
    ERROR     : red
    CRITICAL  : magenta
    SUCCESS   : green (based on keywords)
    Headings  : cyan (for lines containing "───────" or "Step")

    Only applies colors if output is to a TTY (terminal).
    """
    COLORS = {
        'DEBUG': '\033[94m',
        'INFO': '\033[97m',
        'WARNING': '\033[93m',
        'ERROR': '\033[91m',
        'CRITICAL': '\033[95m',
        'SUCCESS': '\033[92m',
    }
    CYAN = '\033[96m'
    RESET = '\033[0m'

    def format(self, record):
        message = super().format(record)
        msg_lower = message.lower()

        # Apply coloring only if output is a terminal
        if sys.stdout.isatty():
            # Cyan highlight for visual separators or steps
            if any(tag in message for tag in ["───────", "Step"]):
                return f"{self.CYAN}{message}{self.RESET}"

            # Keyword-based coloring for content (not just levelname)
            if any(kw in msg_lower for kw in ["success", "successfully", "complete", "saved:", "saved"]):
                color = self.COLORS["SUCCESS"]
            elif any(kw in msg_lower for kw in ["warning", "warning:"]):
                color = self.COLORS["WARNING"]
            elif any(kw in msg_lower for kw in ["error", "error:"]):
                color = self.COLORS["ERROR"]
            elif "critical" in msg_lower:
                color = self.COLORS["CRITICAL"]
            elif "debug" in msg_lower:
                color = self.COLORS["DEBUG"]
            else:
                color = self.COLORS.get(record.levelname, self.COLORS["INFO"])

            return f"{color}{message}{self.RESET}"

        return message


def setup_logger(name=__name__):
    """
    Set up a named logger with color formatting to stdout.

    Parameters
    ----------
    name : str, optional
        Logger name. Typically `__name__`.

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # Prevent duplicate handlers
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(logging.DEBUG)
        formatter = ColoredFormatter("[%(levelname)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
