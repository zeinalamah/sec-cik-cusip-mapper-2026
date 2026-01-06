"""Central configuration and helper functions.

This module defines all of the configurable parameters used throughout
the CUSIP–CIK mapping pipeline.  Keeping configuration in one place
makes it easy to adjust behaviour without modifying any of the
downloader, parser or post–processing code.  In addition to simple
constants, this module provides helper functions for generating the
quarterly EDGAR master index URLs and determining where to store
downloaded filings on disk.
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

###############################################################################
# User customisable parameters
###############################################################################

#: Types of SEC filings to scrape for CUSIP/CIK mappings.  Ownership
# reports (13D/13G) typically contain the subject company’s CIK and
# the securities’ CUSIPs.  Add additional form codes here to extend
# the mapping.
FILING_TYPES: List[str] = ["13D", "13G"]

#: Starting year for generating master index URLs.  Filings will be
# downloaded beginning with this year.  The SEC publishes master index
# files back to Q1 1994; selecting an earlier year will dramatically
# increase the volume of downloaded data.
START_YEAR: int = 2007 # 2012

#: Starting quarter (1–4) within `START_YEAR`.  Quarters are
# inclusive; for example `(2024, 3)` begins at Q3 2024.
START_QUARTER: int = 1

#: Maximum number of HTTP requests per second.  Respect the SEC’s
# guidance to avoid being temporarily blocked from EDGAR.  Do not set
# this value above 10 without explicit permission.
# We intentionally set the default rate limit below the official SEC limit
# (10 requests/sec) to keep our traffic within 70–80 % of the allowed
# throughput.  Staying under this threshold reduces the likelihood of
# being throttled or blocked by SEC servers.  Users can override this
# value via the CLI, but it should never exceed 8.
RATE_LIMIT: int = 9

#: HTTP headers used for every request.  You **must** customise the
# `User-Agent` field to include your name and email address so that the
# SEC can contact you if necessary.
USER_AGENT: Dict[str, str] = {
    "User-Agent": "CUSIPMapper (contact@example.com)",
    "Accept-Encoding": "gzip, deflate",
    "Host": "www.sec.gov",
}

###############################################################################
# Derived paths
###############################################################################

# Determine the root of the project relative to this file.  The data and
# logs directories live alongside the code under the repository root.
PROJECT_ROOT: Path = Path(r"D:\Large Data Collection Projects\cik_cusip_mapper")

# The `data` directory contains raw downloads, intermediate outputs and
# final cleaned mappings.  The subdirectories are created on import so
# that downstream code can assume they exist.
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
FINAL_DATA_DIR: Path = DATA_DIR / "final"

# The `logs` directory stores rotating log files for each module.  Each
# logger writes to a separate file named after the module.
LOG_DIR: Path = PROJECT_ROOT / "logs"

# Ensure all directories exist at import time.  This has the side effect
# of creating the structure on disk when the package is first imported.
for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, FINAL_DATA_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

###############################################################################
# URL templates
###############################################################################

#: Template for quarterly master index files.  Filled by
# `generate_master_index_urls()`.
MASTER_INDEX_TEMPLATE: str = (
    "https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{quarter}/master.idx"
)

#: Template for individual filing URLs.  The `{filename}` placeholder
# should be replaced with the relative path provided in the master
# index file.
FILING_URL_TEMPLATE: str = "https://www.sec.gov/Archives/{filename}"

###############################################################################
# Helper functions
###############################################################################

def generate_master_index_urls(
    start_year: int = START_YEAR, start_quarter: int = START_QUARTER
) -> List[str]:
    """Construct a chronological list of EDGAR master index URLs.

    The SEC publishes a master index file for each quarter containing
    metadata about all filings submitted during that period.  This
    function generates the URLs for each quarter between a given
    starting year/quarter and the most recently completed quarter.

    Args:
        start_year: The year to begin generating URLs from.
        start_quarter: The starting quarter within `start_year`.

    Returns:
        A list of URL strings sorted from oldest to newest.
    """
    now = datetime.now()
    current_year = now.year
    current_quarter = (now.month - 1) // 3 + 1
    urls: List[str] = []
    for year in range(start_year, current_year + 1):
        q_start = start_quarter if year == start_year else 1
        for quarter in range(q_start, 5):
            # stop once we have passed the current quarter of the current year
            if year == current_year and quarter > current_quarter:
                break
            urls.append(
                MASTER_INDEX_TEMPLATE.format(year=year, quarter=quarter)
            )
    return urls

def filings_directory_for_type(filing_type: str) -> Path:
    """Return the base directory for a given filing type.

    Filings are stored in separate subdirectories under `RAW_DATA_DIR`
    keyed by the form code.  Each of these directories is further
    subdivided by year and month when files are downloaded.

    Args:
        filing_type: The EDGAR form code (e.g. "13D").

    Returns:
        A Path pointing to the base directory for the filing type.
    """
    directory = RAW_DATA_DIR / f"{filing_type}_filings"
    directory.mkdir(parents=True, exist_ok=True)
    return directory

# Precompute the list of master index URLs at import time using the
# default start date.  If you change `START_YEAR` or `START_QUARTER`
# after import you should call `generate_master_index_urls()` yourself.
MASTER_INDEX_URLS: List[str] = generate_master_index_urls()

__all__ = [
    "FILING_TYPES",
    "START_YEAR",
    "START_QUARTER",
    "RATE_LIMIT",
    "USER_AGENT",
    "PROJECT_ROOT",
    "DATA_DIR",
    "RAW_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "FINAL_DATA_DIR",
    "LOG_DIR",
    "MASTER_INDEX_TEMPLATE",
    "FILING_URL_TEMPLATE",
    "generate_master_index_urls",
    "filings_directory_for_type",
    "MASTER_INDEX_URLS",
]