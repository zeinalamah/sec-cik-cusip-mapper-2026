# CUSIP–CIK Mapping Project

This repository contains a fully‐modular Python package for constructing a
mapping between **Central Index Key (CIK)** identifiers and the **CUSIP**
codes associated with publicly traded securities.  The project is a
clean re–architecture of the original `cik_cusip_mapper` example with
special attention paid to organisation, reusability and reliability.  All
logic is split across small, well‐named modules; configuration lives in
a single place; logging is consistent across the entire pipeline; and
incremental updates are supported so that subsequent runs download only
new files.

## Project overview

The pipeline proceeds through the following stages:

1. **Generate master index URLs** – Each quarter the U.S. Securities and
   Exchange Commission (SEC) publishes a `master.idx` file listing all
   filings submitted during that quarter.  The helper
   `config.generate_master_index_urls()` builds a chronological list of
   these URLs from a configurable start date up to the present.

2. **Download master index files** – The `download.IndexDownloader` class
   retrieves any missing index files and caches them under
   `data/raw/`.  Each file is saved with a descriptive name such as
   `master_index_2024_Q3.idx` to make it obvious which quarters have
   already been fetched.

3. **Filter the indexes** – Not every filing contains useful CUSIP
   information.  The `filter_to_csv()` method scans the downloaded
   indexes and writes a single CSV containing only the filing types of
   interest (e.g. 13D and 13G).  The resulting CSV is stored under
   `data/processed/` and becomes the input to the filings downloader.

4. **Download individual filings** – The `download.FilingDownloader` class
   reads the filtered CSV and retrieves the referenced filings from
   EDGAR.  Files are stored in a directory tree keyed by filing
   type/year/month to aid navigation.  Existing files are skipped so
   subsequent runs only fetch new data.

5. **Parse filings for CUSIP codes** – The `parse.CusipParser` module
   iterates over the downloaded filings and extracts pairs of CIK and
   CUSIP values.  Parsing is run in parallel using a small process pool
   to utilise multiple CPU cores.  One intermediate CSV per filing type
   is written to `data/processed/`.

6. **Clean and consolidate** – The `parse.PostProcessor` class
   consolidates the intermediate CSVs into a single DataFrame, removes
   obvious noise (invalid CUSIPs, duplicate rows, missing CIKs) and
   exports both CSV and JSON versions of the mapping under
   `data/final/`.

An orchestrator module, `pipeline.py`, ties these steps together and
provides a simple synchronous entry point for running the end–to–end
mapping.

## Installation

Python 3.9 or higher is required.  All third–party dependencies are
listed in `requirements.txt`.  Install them into a virtual environment
before running the pipeline:

```sh
python3 -m venv venv
. venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The main external libraries used are:

* **aiohttp** – asynchronous HTTP client for efficient concurrent
  downloads;
* **tqdm** – progress bars for long‐running operations;
* **pandas** – data manipulation for the post–processing stage.

## Usage

There are two ways to run the pipeline:

* **Using the package entry point** – From the root of the repository run:

  ```sh
  python -m cik_cusip_mapper_new.cli
  ```

  This instructs Python to treat the folder as a package and resolves
  relative imports correctly.

* **As a standalone script** – If you prefer to run the CLI file
  directly (for example by pressing “Run” in VS Code), open the
  `cik_cusip_mapper_new` folder and execute:

  ```sh
  python cik_cusip_mapper_new/cli.py
  ```

  The script detects that it is not part of a package and adjusts
  `sys.path` so that the package modules can be found.  You can also
  click the run icon in VS Code to start the pipeline.

Both approaches will:

1. Create the directory structure specified in `config.py` if it does
   not already exist;
2. Download any missing master index files for the configured date
   range;
3. Filter the indexes to the filing types defined in
   `config.FILING_TYPES`;
4. Download any missing individual filings;
5. Parse those filings for CUSIP codes and CIKs;
6. Produce a final mapping in both CSV and JSON formats.

### Customising behaviour

All user‐tunable parameters live in `cik_cusip_mapper_new/config.py`:

* **`FILING_TYPES`** – a list of filing codes (e.g. `["13D", "13G"]`).
  Modify this if you need to include additional forms.
* **`START_YEAR`** and **`START_QUARTER`** – control how far back in
  time the pipeline searches for filings.  Setting an earlier start
  date will significantly increase download volumes.
* **`RATE_LIMIT`** – the maximum number of HTTP requests per second to
  EDGAR.  The SEC requests that users never exceed ten requests per
  second per IP address.  To provide a safety margin this project
  defaults to **eight** requests per second (about 80 % of the cap)
  and you should not raise `RATE_LIMIT` above eight.  The downloader
  enforces this limit globally across all concurrent downloads,
  inserts a 10‑second pause every two minutes to curb sustained
  traffic, and automatically sleeps for ten minutes if a “You’ve
  Exceeded the SEC’s Traffic Limit” page is detected.  These
  safeguards reduce the risk of your IP being temporarily blocked by
  the SEC.
* **`USER_AGENT`** – a dictionary of HTTP headers to send with each
  request.  You **must** specify your own name and email address here
  so that the SEC can contact you in case of issues.

Whenever you change any of these values, subsequent runs of the
pipeline will pick up the new settings without needing to modify any
other code.

### Updating the mapping

The data folder is structured to facilitate incremental updates.  The
pipeline writes downloaded master indexes into `data/raw/` and
individual filings into per–form subdirectories.  When you run the
pipeline again it will only download new quarters and new filings.

If you wish to reset the cache completely you can delete the
`data/` directory.  Otherwise, to update your mapping simply run the
pipeline again.  It will fetch any new data published since the last
run and merge it with existing data.

## Testing

A simple smoke test lives in `tests/test_postprocessor.py`.  It
constructs a small synthetic dataset and verifies that the
`PostProcessor` behaves correctly (deduplicating rows, dropping
invalid values and normalising CUSIPs to eight characters).  To run
the tests:

```sh
python -m pytest tests
```

## Project structure

```
├── cik_cusip_mapper_new/
│   ├── config.py              # Central configuration values and helpers
│   ├── logger.py              # Consistent logging configuration
│   ├── download/
│   │   ├── __init__.py
│   │   ├── network.py         # Generic rate limiting and downloader logic
│   │   ├── index_downloader.py  # Download and filter master indexes
│   │   └── filings_downloader.py # Download individual filings
│   ├── parse/
│   │   ├── __init__.py
│   │   ├── cusip_parser.py    # Extract CUSIP/CIK pairs from filings
│   │   └── postprocessor.py   # Clean and consolidate mapping CSVs
│   ├── pipeline.py            # Orchestrate the end‑to‑end mapping
│   └── cli.py                 # Command‑line interface entry point
├── data/
│   ├── raw/                   # Downloaded master indexes and filings
│   ├── processed/             # Intermediate outputs (filtered indexes, parse results)
│   └── final/                 # Cleaned mapping outputs (CSV/JSON)
├── logs/                      # Rolling log files for each module
├── tests/
│   └── test_postprocessor.py   # Unit test for the postprocessor
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation (this file)
```

## License

This project is distributed under the MIT License.  See `LICENSE`
for details.