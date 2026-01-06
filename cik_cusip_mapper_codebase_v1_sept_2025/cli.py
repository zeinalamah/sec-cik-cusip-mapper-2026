"""Command‑line interface for the CUSIP–CIK mapping project.

This script serves as the entry point when invoking the pipeline from
the command line.  It accepts a handful of optional flags that allow
you to override configuration values at runtime without editing
`config.py`.  After processing any overrides it runs the mapping
pipeline synchronously.

Usage examples:

.. code-block:: sh

    # run with the default configuration
    python -m cik_cusip_mapper_new.cli

    # specify a custom user agent and rate limit
    python -m cik_cusip_mapper_new.cli --user-agent "Jane Doe (jane@example.com)" --rate-limit 5

    # run only for 13D filings starting in 2023 Q4
    python -m cik_cusip_mapper_new.cli --forms 13D --start-year 2023 --start-quarter 4
"""
from __future__ import annotations

import argparse
import sys

"""Command‑line interface for the CUSIP–CIK mapping project.

This script can be invoked in two ways:

1. **As a package** – When run via ``python -m cik_cusip_mapper_new.cli`` it
   relies on relative imports into the ``cik_cusip_mapper_new`` package.
2. **As a standalone script** – When executed directly (e.g. by clicking
   "Run" in VS Code), it detects that it is not part of a package and
   dynamically adjusts ``sys.path`` to locate the ``cik_cusip_mapper_new``
   package in the parent directory.  This allows you to run
   ``python cli.py`` from within the ``cik_cusip_mapper_new`` folder
   without import errors.

Run ``python cli.py --help`` for available options.
"""

import argparse
import sys
import os

if __package__:
    # When executed via ``python -m``, absolute imports within the
    # package resolve correctly using the ``.`` prefix.  This branch
    # simply brings the relevant symbols into the local namespace.
    from . import config  # type: ignore
    from .logger import get_logger  # type: ignore
    from .pipeline import run_sync  # type: ignore
else:
    # When run as a standalone script (e.g. ``python cli.py``), there
    # is no package context and absolute imports will fail unless
    # ``sys.path`` is updated.  We insert the parent directory of this
    # script into ``sys.path`` so that the project package can be
    # located.  We then attempt to import the configuration, logger and
    # pipeline modules from a sequence of possible package names.
    parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    import importlib
    package_candidates = [
        'cik_cusip_mapper_new',          # canonical name
        'cik_cusip_mapper_new_updated',  # updated name (fallback)
        os.path.basename(os.path.dirname(__file__)),  # current directory name
    ]
    for pkg in package_candidates:
        try:
            config = importlib.import_module(f'{pkg}.config')  # type: ignore
            logger_module = importlib.import_module(f'{pkg}.logger')  # type: ignore
            pipeline_module = importlib.import_module(f'{pkg}.pipeline')  # type: ignore
            get_logger = logger_module.get_logger  # type: ignore
            run_sync = pipeline_module.run_sync  # type: ignore
            break
        except ModuleNotFoundError:
            continue
    else:
        raise ModuleNotFoundError(
            "Could not locate the CUSIP–CIK mapper package. "
            "Please ensure the project directory is named correctly."
        )


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command‑line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate a mapping between CUSIP codes and CIK identifiers from SEC filings."
    )
    parser.add_argument(
        "--forms",
        nargs="+",
        help="One or more filing form codes to include (e.g. 13D 13G)",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        help=f"Year to begin downloading master indexes from (default {config.START_YEAR})",
    )
    parser.add_argument(
        "--start-quarter",
        type=int,
        choices=range(1, 5),
        help=f"Quarter (1–4) within the start year (default {config.START_QUARTER})",
    )
    parser.add_argument(
        "--rate-limit",
        type=int,
        help=f"Maximum number of requests per second (default {config.RATE_LIMIT})",
    )
    parser.add_argument(
        "--user-agent",
        type=str,
        help="Custom User-Agent header to send with each request.  Should include your name and email address.",
    )
    return parser.parse_args(argv)


def apply_overrides(args: argparse.Namespace) -> None:
    """Apply command‑line overrides to the configuration module."""
    if args.forms:
        config.FILING_TYPES[:] = [f.upper() for f in args.forms]
    if args.start_year:
        config.START_YEAR = args.start_year
    if args.start_quarter:
        config.START_QUARTER = args.start_quarter
    if args.rate_limit:
        # Do not allow the rate limit to exceed 8 (80 % of SEC's cap)
        if args.rate_limit > 8:
            get_logger("cli").warning(
                "Requested rate limit exceeds 8 requests/s; capping at 8 to remain within SEC guidelines."
            )
            config.RATE_LIMIT = 8
        else:
            config.RATE_LIMIT = args.rate_limit
    if args.user_agent:
        # update the User-Agent header; preserve other headers
        config.USER_AGENT["User-Agent"] = args.user_agent
    # regenerate master index URLs if start date changed
    # (do not assign back if not changed to avoid clobbering the list)
    config.MASTER_INDEX_URLS[:] = config.generate_master_index_urls(
        start_year=config.START_YEAR, start_quarter=config.START_QUARTER
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point for the CLI.  Returns an exit code."""
    logger = get_logger("cli")
    args = parse_args(argv or sys.argv[1:])
    try:
        apply_overrides(args)
        run_sync()
        return 0
    except Exception as exc:
        logger.exception(f"Pipeline failed with exception: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

__all__ = ["main"]