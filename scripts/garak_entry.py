from __future__ import annotations

import logging
import runpy


def main() -> None:
    # Suppress noisy debug loggers that can trigger reentrant flush errors
    # when Garak uses multiprocessing on Windows.
    for logger_name in ("httpcore", "httpx", "openai"):
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.WARNING)
        logger.propagate = False

    runpy.run_module("garak", run_name="__main__")


if __name__ == "__main__":
    main()
