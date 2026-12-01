"""Start the development server with ``python run.py``."""

from __future__ import annotations

import logging

import uvicorn

import config


def main() -> None:
    """Run the FastAPI app with uvicorn using values from ``config.py``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    uvicorn.run(
        "app.main:app",
        host=config.HOST,
        port=config.PORT,
        log_level="info",
    )


if __name__ == "__main__":
    main()
