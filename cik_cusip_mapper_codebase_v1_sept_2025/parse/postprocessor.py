"""postprocessor.py

Clean and consolidate issuer–CUSIP mapping data.

Pipeline context
================
Upstream parsers scan Schedule 13D/13G and related EDGAR filings and emit an
*intermediate* CSV for every filing.  Each row contains:

* ``filename``     – the filing’s EDGAR filename (used only for logging / tie‑back)
* ``issuer_name``  – raw issuer (entity) name
* ``issuer_cik``   – Central Index Key extracted from the filing header
* ``issuer_irs``   – issuer’s IRS Employer Identification Number (when present)
* ``cusip``        – CUSIP captured from the security title section

Those raw tables inevitably include blanks, typos, duplicate rows and sometimes
plainly invalid CUSIPs.  This module provides :class:`PostProcessor`, whose job
is to **clean, validate and consolidate** the intermediate CSVs into two
machine‑readable artifacts under ``data/final``:

1. ``issuer_cik_cusip_map.csv/json`` – **issuer‑level** mapping with exactly one
   *base* CUSIP (first six characters) per CIK.  This is what you join against
   issuer‑centric datasets.
2. ``issuer_cik_cusip_variants.csv/json`` – a wider table that keeps *all*
   retained securities for each issuer after de‑duplication, exposing:

   * ``base_cusip``  – first 6 chars (issuer identifier)
   * ``issue_cusip`` – first 8 chars (issuer + issue number)
   * ``full_cusip``  – full 9‑char CUSIP with check digit

Design principles
-----------------
* **Checksum first.**  Only CUSIPs that pass the Mod‑10 double‑add‑double test
  survive – everything else is blanked out.
* **Frequency beats recency.**  When an issuer has several conflicting CUSIPs,
  we prefer the one that shows up most often across filings (proxy for
  correctness) instead of the latest filename.
* **One CIK → one base CUSIP** in the primary export.  Edge cases with multiple
  valid issues still appear in the *variants* file for full transparency.
* **No blank CUSIPs** reach the final outputs.

External helpers assumed to exist in the same package:
* :func:`validate_cusip_checksum` – returns ``True`` when a 9‑character CUSIP
  passes the official checksum algorithm.
* :func:`normalize_cik` – left‑pads a numeric CIK to 10 digits; returns "" if
  the value is clearly invalid.

"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, List

import pandas as pd
from tqdm import tqdm

from .. import config
from ..logger import get_logger
from .cusip_parser import normalize_cik, validate_cusip_checksum

__all__ = ["PostProcessor"]


class PostProcessor:
    """Clean and consolidate parsed issuer mapping CSVs."""

    #: filenames for the primary export (one row per CIK) – base‑level mapping
    PRIMARY_CSV = "issuer_cik_cusip_map.csv"
    PRIMARY_JSON = "issuer_cik_cusip_map.json"

    #: filenames for the auxiliary export (all retained securities per CIK)
    VARIANT_CSV = "issuer_cik_cusip_variants.csv"
    VARIANT_JSON = "issuer_cik_cusip_variants.json"

    def __init__(self) -> None:
        self.logger = get_logger(self.__class__.__name__)
        self._variant_df: pd.DataFrame | None = None  # populated in _clean()

    # ---------------------------------------------------------------------
    # Core helpers
    # ---------------------------------------------------------------------
    def _load_csvs(self, csv_paths: Iterable[Path]) -> pd.DataFrame:
        """Concatenate any number of intermediate CSVs into one DataFrame."""
        dfs: List[pd.DataFrame] = []
        # Progress bar over intermediate CSVs
        for path in tqdm(csv_paths, desc="Loading intermediate CSVs"):
            if not path.exists():
                self.logger.warning("Intermediate mapping file %s is missing; skipping.", path)
                continue
            df = pd.read_csv(path)
            if df.empty:
                continue
            dfs.append(df)
            self.logger.info("Loaded %d rows from %s", len(df), path.name)

        if not dfs:
            self.logger.warning("No intermediate data found – returning empty frame.")
            return pd.DataFrame(columns=[
                "filename", "issuer_name", "issuer_cik", "issuer_irs", "cusip",
            ])

        total = pd.concat(dfs, ignore_index=True)
        self.logger.info("Total raw rows loaded: %d", len(total))
        return total

    # .................................................................
    # CUSIP sanitisation helpers
    # .................................................................
    @staticmethod
    def _strip_to_alnum(series: pd.Series) -> pd.Series:
        """Upper‑case and remove everything except digits and ascii letters."""
        return (
            series.astype(str)
            .str.replace(r"[^0-9A-Za-z]", "", regex=True)
            .str.upper()
            .str.strip()
        )

    def _clean_and_validate_cusip(self, raw: pd.Series) -> pd.Series:
        """Return a series with *only* valid 9‑char CUSIPs; else blank."""
        cleaned = (
            self._strip_to_alnum(raw)
            .where(~raw.isna(), "")  # normalise NaN/None → ""
        )

        # Keep 8 or 9‑char candidates only
        valid_len = cleaned.str.len().isin([8, 9])
        cleaned = cleaned.where(valid_len, "")

        # Pad 8‑char to length‑9 with trailing zero for checksum calc
        cleaned = cleaned.apply(lambda x: x.ljust(9, "0") if len(x) == 8 else x)

        # Validate checksum
        cleaned = cleaned.where(cleaned.apply(lambda c: validate_cusip_checksum(c) if c else False), "")
        return cleaned

    # .................................................................
    # Frequency + quality analysis
    # .................................................................
    @staticmethod
    def _annotate_cusip_frequency(df: pd.DataFrame) -> pd.DataFrame:
        """Add ``cusip_frequency`` column (per CIK+fullCUSIP) to *df*."""
        if df.empty:
            df["cusip_frequency"] = 0
            return df

        freq = (
            df[df["cusip_clean"] != ""]
            .groupby(["issuer_cik", "cusip_clean"])
            .size()
            .to_dict()
        )
        df["cusip_frequency"] = df.apply(
            lambda r: freq.get((r["issuer_cik"], r["cusip_clean"]), 0), axis=1
        )
        return df

    # .................................................................
    # Duplicate resolution & priority scoring
    # .................................................................
    def _prioritise(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attach a *priority_score* for later dedup logic."""
        if df.empty:
            df["priority_score"] = 0
            return df

        df = self._annotate_cusip_frequency(df.copy())

        # Base score
        df["priority_score"] = 0

        # Valid CUSIP – huge boost
        df.loc[df["cusip_clean"] != "", "priority_score"] += 1_000

        # Frequency ×100 to keep integer but still out‑weigh other features
        df["priority_score"] += df["cusip_frequency"] * 100

        # Non‑empty issuer name
        df.loc[df["issuer_name"].str.strip() != "", "priority_score"] += 10

        # Non‑empty IRS number
        df.loc[df["issuer_irs"].str.strip() != "", "priority_score"] += 1

        # Finally, sort
        return df.sort_values([
            "issuer_cik", "priority_score", "filename"  # filename desc (latest) via ascending=False
        ], ascending=[True, False, False])

    # ------------------------------------------------------------------
    # Main cleaning pipeline
    # ------------------------------------------------------------------
    def _clean(self, raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            self.logger.warning("No raw data supplied – nothing to clean.")
            return pd.DataFrame(columns=["issuer_name", "issuer_cik", "issuer_irs", "issuer_cusip"])

        self.logger.info("Cleaning %d raw rows…", len(raw))

        # 1️⃣ Drop rows with missing CIK
        df = raw.dropna(subset=["issuer_cik"]).copy()
        df = df[df["issuer_cik"].astype(str).str.strip() != ""]

        # 2️⃣ Normalise CIK to 10 digits
        df["issuer_cik"] = df["issuer_cik"].astype(str).apply(normalize_cik)
        df = df[df["issuer_cik"] != ""]

        # 3️⃣ Clean names + IRS
        # Only clean whitespace and handle null values for names
        df["issuer_name"] = df["issuer_name"].astype(str).str.strip()
        df["issuer_name"] = df["issuer_name"].replace(["nan", "none", "NaN", "None"], "")
        
        # Clean IRS number (keep only digits)
        df["issuer_irs"] = df["issuer_irs"].astype(str).str.replace(r"\D", "", regex=True)
        df["issuer_irs"] = df["issuer_irs"].replace(["", "nan", "none", "NaN", "None"], "")

        # 4️⃣ Clean / validate CUSIPs
        df["cusip_clean"] = self._clean_and_validate_cusip(df["cusip"])

        # 5️⃣ Apply priority scoring
        df = self._prioritise(df)

        # 6️⃣ Split valid CUSIP into slices and dedupe
        valid = df[df["cusip_clean"] != ""].copy()
        if valid.empty:
            self.logger.error("All CUSIPs invalid – aborting.")
            return pd.DataFrame(columns=["issuer_name", "issuer_cik", "issuer_irs", "issuer_cusip"])

        valid["full_cusip"] = valid["cusip_clean"]
        valid["issue_cusip"] = valid["full_cusip"].str[:8]
        valid["base_cusip"] = valid["full_cusip"].str[:6]

        # De‑duplicate at issue‑level first to keep at most one row per security
        valid = valid.drop_duplicates(subset=["issuer_cik", "issue_cusip"], keep="first")

        # Save variant view (one row per kept security, w/ 6/8/9) for later export
        self._variant_df = valid[[
            "issuer_name", "issuer_cik", "issuer_irs", "base_cusip", "issue_cusip", "full_cusip",
        ]].reset_index(drop=True)

        # Now reduce to **one row per issuer** by selecting the first (highest‑priority)
        issuer_level = (
            valid.sort_values(["issuer_cik", "priority_score"], ascending=[True, False])
            .drop_duplicates(subset=["issuer_cik"], keep="first")
        )

        # Final output columns – issuer_cusip is **base (6) **
        final = issuer_level[[
            "issuer_name", "issuer_cik", "issuer_irs", "base_cusip"
        ]].rename(columns={"base_cusip": "issuer_cusip"}).reset_index(drop=True)

        self.logger.info("Final cleaned result: %d rows (unique CIKs)", len(final))
        return final

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def consolidate(self, csv_paths: Iterable[Path]) -> pd.DataFrame:
        """Load, clean and combine intermediate CSVs – **no disk write**."""
        paths = list(csv_paths)
        self.logger.info("Consolidating %d intermediate CSVs", len(paths))
        raw_df = self._load_csvs(paths)
        return self._clean(raw_df)

    def export(self, df: pd.DataFrame) -> None:
        """Write *df* (issuer‑level) **and** variant view (if present) to disk."""
        if df.empty:
            self.logger.warning("No data to export – skipping file write.")
            return

        final_dir = config.FINAL_DATA_DIR
        final_dir.mkdir(parents=True, exist_ok=True)

        # Primary export – base CUSIP per issuer
        primary_csv = final_dir / self.PRIMARY_CSV
        primary_json = final_dir / self.PRIMARY_JSON
        df.to_csv(primary_csv, index=False)
        primary_json.write_text(json.dumps(df.to_dict(orient="records"), indent=2))
        self.logger.info("Written primary issuer map → %s", primary_csv)

        # Variant export – 6/8/9 per retained security
        if self._variant_df is not None and not self._variant_df.empty:
            variant_csv = final_dir / self.VARIANT_CSV
            variant_json = final_dir / self.VARIANT_JSON
            self._variant_df.to_csv(variant_csv, index=False)
            variant_json.write_text(json.dumps(self._variant_df.to_dict(orient="records"), indent=2))
            self.logger.info("Written CUSIP variants → %s", variant_csv)
        else:
            self.logger.info("No variant data to export.")

        # Summary stats
        self.logger.info("Export summary – issuers: %d  |  base CUSIPs: %d", df["issuer_cik"].nunique(), df["issuer_cusip"].nunique())

    def run(self, csv_paths: Iterable[Path]) -> pd.DataFrame:
        """End‑to‑end helper: consolidate → export → return cleaned DataFrame."""
        cleaned = self.consolidate(csv_paths)
        if not cleaned.empty:
            self.export(cleaned)
        else:
            self.logger.error("No cleaned data available – nothing exported.")
        return cleaned
