"""Download individual SEC filings referenced in the filtered master index.

The filtered index produced by `IndexDownloader` contains the CIK,
company name, form code, filing date and the relative EDGAR path for
each filing of interest.  This module reads that CSV and retrieves
each referenced filing into a structured directory tree under
`data/raw/`.  Filings are organised by form code/year/month to aid
navigation and incremental updates.  Files that already exist on
disk are skipped.
"""
from __future__ import annotations

import asyncio
import csv
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .. import config
from ..logger import get_logger
from .network import Downloader


def _derive_output(row: Dict[str, str], base_dir: Path) -> Tuple[str, Path]:
    """Construct the remote filename and local output path for a filing.

    The master index provides a relative filename such as
    `edgar/data/1000694/0000093751-24-000650.txt`.  We derive a local
    filename that encodes the CIK, filing date and accession stub to
    make the resulting directory tree easy to navigate.  For example:

    .. code-block:: python

       row = {
           'cik': '1000694',
           'form': '13D',
           'date': '2024-07-15',
           'filename': 'edgar/data/1000694/0000093751-24-000650.txt'
       }
       remote_file, local_path = _derive_output(row, base_dir)

    `remote_file` will be `'edgar/data/1000694/0000093751-24-000650.txt'`
    and `local_path` something like
    `<base_dir>/2024_07/1000694_2024-07-15_000650.txt`.

    Args:
        row: A dictionary from the CSV with keys `cik`, `date`, `form`,
            `filename`.
        base_dir: The base directory for this filing type.

    Returns:
        A tuple of `(remote_filename, local_path)`.
    """
    cik = row["cik"].strip()
    date = row["date"].strip()
    year, month = date.split("-")[:2]
    filename = row["filename"].strip()
    accession_stub = filename.split(".")[0].split("-")[-1]
    local_dir = base_dir / f"{year}_{month}"
    local_path = local_dir / f"{cik}_{date}_{accession_stub}.txt"
    return filename, local_path


class FilingDownloader:
    """Download all filings referenced in a filtered master index."""

    def __init__(self, filtered_csv: Path) -> None:
        self.filtered_csv = filtered_csv
        self.logger: logging.Logger = get_logger(self.__class__.__name__)

    async def download_all(self) -> Dict[str, List[Path]]:
        """Download filings for each configured form type.

        The filtered CSV is read into memory and grouped by form code.
        For each form the list of remote URLs and local paths is built
        while skipping any files already present on disk.  Downloads
        proceed sequentially per form type to respect the global rate
        limit.
        """
        all_filing_paths: Dict[str, List[Path]] = {form: [] for form in config.FILING_TYPES}

        # load CSV into memory once
        with self.filtered_csv.open("r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        for form in config.FILING_TYPES:
            base_dir = config.filings_directory_for_type(form)
            form_files: List[Path] = []
            urls_to_download: List[str] = []
            output_paths: List[Path] = []
            for row in rows:
                # Filter by form code, case insensitive
                if form.lower() not in row["form"].lower():
                    continue
                remote_file, local_path = _derive_output(row, base_dir)
                form_files.append(local_path)
                if not local_path.exists():
                    url = config.FILING_URL_TEMPLATE.format(filename=remote_file)
                    urls_to_download.append(url)
                    output_paths.append(local_path)
            all_filing_paths[form] = form_files
            existing_count = len(form_files) - len(urls_to_download)

            # Log summary of existing vs missing files
            if form_files:
                self.logger.info(
                    f"{form}: {existing_count} existing filings, {len(urls_to_download)} new filings (total {len(form_files)})"
                )
            
            if not urls_to_download:
                self.logger.info(f"No new {form} filings to download.")
                continue

            self.logger.info(f"Downloading {len(urls_to_download)} {form} filings...")
            downloader = Downloader(
                urls=urls_to_download,
                output_paths=output_paths,
                process_func=lambda b: b,
                user_agent=config.USER_AGENT,
                rate_limit=config.RATE_LIMIT,
                logger=self.logger,
            )
            await downloader.download()
            downloader.log_summary()

        return all_filing_paths

        return all_filing_paths

__all__ = ["FilingDownloader"]