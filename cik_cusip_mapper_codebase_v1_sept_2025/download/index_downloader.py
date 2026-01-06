"""Download and filter EDGAR master index files.

The SEC EDGAR system publishes a plain text index of all filings
submitted each quarter.  These files contain one row per filing with
columns for CIK, company name, form type, date and the relative path
to the filing.  This module handles retrieving any missing index
files and filtering them to include only the filing types relevant to
the CUSIP mapping.  The filtered result is written as a CSV under
`data/processed/` and forms the input to the filings downloader.
"""
from __future__ import annotations

import csv
import logging
import re
from pathlib import Path
from typing import Iterable, List

from .. import config
from ..logger import get_logger
from .network import Downloader


class IndexDownloader:
    """Handles downloading and filtering SEC master index files."""

    def __init__(self, filing_types: Iterable[str] = config.FILING_TYPES) -> None:
        self.filing_types: List[str] = [ftype.upper() for ftype in filing_types]
        self.urls: List[str] = list(config.MASTER_INDEX_URLS)
        self.output_paths: List[Path] = [self._index_path_from_url(u) for u in self.urls]
        self.logger: logging.Logger = get_logger(self.__class__.__name__)

    @staticmethod
    def _index_path_from_url(url: str) -> Path:
        """Derive a local filename for a master index URL.

        The filename encodes the year and quarter extracted from the URL.
        For example, `.../2024/QTR3/master.idx` becomes
        `<RAW_DATA_DIR>/master_index_2024_Q3.idx`.  If the pattern
        cannot be extracted a `ValueError` is raised.

        Args:
            url: The master index URL.

        Returns:
            A Path indicating where the file should be saved.
        """
        match = re.search(r"(?P<year>\d{4})/QTR(?P<quarter>[1-4])", url)
        if not match:
            raise ValueError(f"Cannot extract year/quarter from {url}")
        year = match.group("year")
        quarter = match.group("quarter")
        filename = f"master_index_{year}_Q{quarter}.idx"
        return config.RAW_DATA_DIR / filename

    async def download_missing(self, *, force_current_year: bool = True) -> None:
        """Download any master index files that are not cached locally.

        If ``force_current_year`` is true, index files for the current
        calendar year will always be re‑downloaded even if a cached
        version exists.  This ensures that recently updated index
        files (which the SEC may republish) are refreshed on each run.
        """
        from datetime import datetime
        current_year = datetime.now().year
        missing_urls: List[str] = []
        missing_paths: List[Path] = []
        for url, path in zip(self.urls, self.output_paths):
            # Determine the year associated with this index file
            match = re.search(r"(?P<year>\d{4})/QTR(?P<quarter>[1-4])", url)
            year = int(match.group("year")) if match else None
            # Force download if file is missing or belongs to the current year
            if (force_current_year and year == current_year) or not path.exists():
                missing_urls.append(url)
                missing_paths.append(path)
        if not missing_urls:
            self.logger.info("All master index files already present and up to date; skipping download.")
            return
        self.logger.info(f"Downloading {len(missing_urls)} master index files (including updates for current year)...")
        downloader = Downloader(
            urls=missing_urls,
            output_paths=missing_paths,
            process_func=lambda b: b,
            user_agent=config.USER_AGENT,
            rate_limit=config.RATE_LIMIT,
            logger=self.logger,
        )
        await downloader.download()
        downloader.log_summary()

    def filter_to_csv(self, output_csv: Path) -> None:
        """Filter downloaded indexes to include only selected filing types.

        Reads each cached index file line by line, selects rows whose
        third column (form code) matches any of the configured filing
        types (case‑insensitive) and writes those rows into a single
        CSV file.  A header row is added.  Missing index files are
        skipped with a warning.

        Args:
            output_csv: The path of the CSV to write filtered rows to.
        """
        pattern = re.compile("|".join(self.filing_types), re.IGNORECASE)
        headers = ["cik", "company_name", "form", "date", "filename"]
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="") as out_f:
            writer = csv.writer(out_f)
            writer.writerow(headers)
            for idx_path in self.output_paths:
                if not idx_path.exists():
                    self.logger.warning(f"Index file {idx_path} not found; skipping.")
                    continue
                with idx_path.open("r", errors="ignore") as f:
                    for line in f:
                        # the master index uses pipe separators and the relative path
                        # always ends with `.txt`.  Skip header lines and blank lines.
                        if ".txt" not in line:
                            continue
                        fields = line.strip().split("|")
                        if len(fields) < 5:
                            continue
                        form = fields[2]
                        if pattern.search(form):
                            writer.writerow(fields[:5])
        self.logger.info(f"Filtered index written to {output_csv}")

__all__ = ["IndexDownloader"]