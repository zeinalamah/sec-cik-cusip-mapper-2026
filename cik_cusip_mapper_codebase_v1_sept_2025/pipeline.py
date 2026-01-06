"""Orchestrate the CUSIP–CIK mapping pipeline.

This module ties together the individual components of the project into
a coherent pipeline.  When `run()` is called it will:

1. Download any missing master index files;
2. Filter the indexes to include only the selected filing types;
3. Download any missing filings referenced in the filtered index;
4. Parse the downloaded filings to extract CUSIP/CIK pairs;
5. Clean and consolidate the intermediate results into final outputs.

Any exceptions raised during the pipeline will be logged and
propagated back to the caller.  A convenience synchronous wrapper
`run_sync()` is provided for use from non‑async contexts.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Dict, Iterable, List

from . import config
from .logger import get_logger
from .download.index_downloader import IndexDownloader
from .download.filings_downloader import FilingDownloader
from .parse.cusip_parser import CusipParser
from .parse.postprocessor import PostProcessor


async def run() -> None:
    """Run the entire mapping pipeline asynchronously."""
    logger = get_logger("pipeline")  # pipeline start
    # 1. download master index files
    idx_downloader = IndexDownloader()
    # Always refresh master indexes for the current year so that the latest
    # updates are captured.  Older years are downloaded only if missing.
    await idx_downloader.download_missing(force_current_year=True)
    # 2. filter index to CSV
    filtered_csv: Path = config.PROCESSED_DATA_DIR / "master_index_filtered.csv"
    idx_downloader.filter_to_csv(filtered_csv)
    # 3. download filings
    f_downloader = FilingDownloader(filtered_csv)
    all_filing_paths: Dict[str, List[Path]] = await f_downloader.download_all()
    # 4. parse filings
    parser = CusipParser()
    # `parse_all` is a synchronous method, therefore we should not `await` it.
    intermediate_csvs: List[Path] = parser.parse_all(all_filing_paths)
    # 5. post‑process
    post = PostProcessor()
    post.run(intermediate_csvs)
    logger.info("CUSIP/CIK mapping pipeline completed successfully.")


def run_sync() -> None:
    """Synchronous wrapper around the asynchronous pipeline.

    This helper starts the asyncio event loop and runs the pipeline
    coroutine.  It is provided for convenience when invoking the
    pipeline from scripts or unit tests.
    """
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass

__all__ = ["run", "run_sync"]