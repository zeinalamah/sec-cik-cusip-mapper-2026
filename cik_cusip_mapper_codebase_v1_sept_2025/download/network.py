"""Asynchronous downloading utilities.

This module encapsulates the networking and concurrency primitives used
throughout the mapping project.  It provides a simple API for
downloading many small files in parallel while respecting a global
rate limit and optionally processing the downloaded bytes on worker
threads.  Progress is reported via a `tqdm` progress bar, and
statistics about the operation are recorded on the associated logger.
"""
from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

# Module‑level registry of global rate limiters.  When using the same
# limit across multiple downloaders it is beneficial to share a
# single :class:`RateLimiter` instance so that requests are coordinated
# globally rather than per downloader.  Keys are the numerical limit
# values; values are the corresponding rate limiter.
_GLOBAL_RATE_LIMITERS: Dict[int, "RateLimiter"] = {}

def get_global_rate_limiter(limit: int) -> "RateLimiter":
    """Return a shared :class:`RateLimiter` for the given limit.

    If no rate limiter exists for ``limit`` a new one is created.  All
    subsequent calls with the same ``limit`` will return the same
    instance.  This allows multiple :class:`Downloader` objects to
    coordinate their request rate.

    Args:
        limit: The maximum number of requests per second.

    Returns:
        A shared :class:`RateLimiter` configured with ``limit``.
    """
    limiter = _GLOBAL_RATE_LIMITERS.get(limit)
    if limiter is None:
        limiter = RateLimiter(limit)
        _GLOBAL_RATE_LIMITERS[limit] = limiter
    return limiter

import aiohttp
from tqdm import tqdm

from .. import config
from ..logger import get_logger

import os  # used to determine CPU count
import time  # for pause scheduling


class RateLimiter:
    """Asynchronous rate limiter enforcing a maximum number of requests per second.

    The SEC asks that users moderate their traffic to EDGAR.  This
    limiter maintains a timestamp of the last request and uses an
    asyncio lock to ensure that no more than ``limit`` requests are
    issued per second across all concurrent coroutines.  By making
    ``wait`` asynchronous, we avoid blocking the event loop and
    guarantee that individual download tasks cooperate fairly.
    """

    def __init__(self, limit: int) -> None:
        # Never allow a zero or negative limit; fall back to one request per second.
        self.limit = max(1, limit)
        # Use an asyncio.Lock so multiple coroutines can synchronise without
        # blocking the thread.  The lock ensures that only one coroutine at
        # a time updates the timestamp, preserving the inter‑request interval.
        self._async_lock = asyncio.Lock()
        self.last_request: float = 0.0

    async def wait(self) -> None:
        """Wait asynchronously until it is permissible to send another request.

        This method should be awaited before issuing each HTTP request.  It
        computes the elapsed time since the last recorded request and
        suspends the coroutine if the minimum inter‑request interval has not
        yet elapsed.  By yielding back to the event loop rather than
        sleeping in a thread, we prevent blocking other asynchronous tasks.
        """
        async with self._async_lock:
            now = time.monotonic()
            elapsed = now - self.last_request
            min_interval = 1.0 / float(self.limit)
            if elapsed < min_interval:
                await asyncio.sleep(min_interval - elapsed)
            # Update the timestamp using monotonic time to avoid issues with
            # system clock adjustments.
            self.last_request = time.monotonic()


class ProgressTracker:
    """Render a progress bar for concurrent downloads and processing.

    When downloading many files concurrently it's useful to have a
    single progress bar that reflects the state of both the download
    queue and the processing queue.  This helper class periodically
    updates a `tqdm` bar based on the queue sizes supplied to it.  It
    should be run as an asyncio task and will complete once all
    items have been processed.
    """

    def __init__(self, total: int) -> None:
        self.total = total
        self.downloaded = 0
        self.processed = 0
        self._pbar = tqdm(total=total, desc="Files processed", unit="file")

    async def update(self, download_q: asyncio.Queue, process_q: queue.Queue) -> None:
        """Periodically refresh the progress bar based on queue sizes."""
        while self.processed < self.total:
            # number of items downloaded so far = total minus items left in download queue
            self.downloaded = self.total - download_q.qsize()
            # number of items processed so far = total minus items left in process queue
            self.processed = self.total - process_q.qsize()
            self._pbar.n = self.processed
            self._pbar.set_postfix(downloaded=self.downloaded, processed=self.processed)
            self._pbar.refresh()
            await asyncio.sleep(0.1)
        self._pbar.close()


class Downloader:
    """Concurrent downloader with optional post‑download processing.

    This class coordinates asynchronous downloading of a set of URLs and
    writing their contents to disk.  Downloading is performed using
    `aiohttp` for concurrency and a shared `RateLimiter` to respect the
    global request rate.  Optionally a processing function can be
    supplied to transform the bytes (e.g. decompressing or parsing) on
    a background thread before writing to disk.
    """

    def __init__(
        self,
        urls: List[str],
        output_paths: List[Path],
        *,
        process_func: Optional[Callable[[bytes], bytes]] = None,
        user_agent: Optional[Dict[str, str]] = None,
        rate_limit: int = config.RATE_LIMIT,
        batch_size: int = 10,
        logger: Optional[logging.Logger] = None,
        use_global_rate_limiter: bool = True,
    ) -> None:
        if len(urls) != len(output_paths):
            raise ValueError("urls and output_paths must be the same length")
        self.urls = urls
        self.output_paths = output_paths
        self.process_func = process_func or (lambda x: x)
        self.user_agent = user_agent or config.USER_AGENT
        # Use a shared rate limiter when requested; this helps to
        # coordinate request rates across multiple downloader instances.
        if use_global_rate_limiter:
            self.rate_limiter = get_global_rate_limiter(rate_limit)
        else:
            self.rate_limiter = RateLimiter(rate_limit)
        self.batch_size = max(1, batch_size)
        self.logger = logger or get_logger(self.__class__.__name__)
        # stats for logging
        self.failed: List[Tuple[str, str]] = []
        self.stats: Dict[str, float] = {
            "total": len(urls),
            "downloaded": 0,
            "processed": 0,
            "bytes_downloaded": 0.0,
            "bytes_processed": 0.0,
            "elapsed": 0.0,
        }

        # Pause handling
        # To ensure we remain well below the SEC's published limits we insert
        # a 10‑second pause every two minutes (120 s).  These values can be
        # adjusted if needed.  We track the next pause time using a
        # monotonic clock so that changes to system time do not affect
        # scheduling.  A lock protects updates to this state across
        # concurrent download workers.
        self.pause_interval: float = 120.0  # seconds between pauses
        self.pause_duration: float = 10.0   # length of each pause in seconds
        self.next_pause_time: float = time.monotonic() + self.pause_interval
        self.pause_lock: asyncio.Lock = asyncio.Lock()

    async def _fetch(self, session: aiohttp.ClientSession, url: str) -> bytes:
        """Retrieve bytes from a URL with retry logic and rate limiting."""
        retries = 0
        max_retries = 3
        while True:
            try:
                # Periodically pause to keep sustained request rate well below
                # the SEC's limit.  This will sleep for self.pause_duration
                # seconds every self.pause_interval seconds of elapsed time.
                await self._maybe_pause()
                # Enforce per‑request rate limiting.  This call is
                # awaited so that the coroutine yields back to the event loop
                # while waiting for the next permissible request slot.
                await self.rate_limiter.wait()
                async with session.get(url, headers=self.user_agent) as resp:
                    content = await resp.read()
                # Detect the SEC traffic limit page and back off.  The
                # EDGAR system returns a human‑readable message when a
                # client exceeds its allowable request rate.  The
                # wording and use of typographic quotes varies slightly
                # across versions.  To make detection more robust we
                # normalise the response to lower case and search for
                # the substrings "traffic limit" and "sec".  If both
                # appear we assume that our IP has been throttled and
                # pause for ten minutes before retrying.  After the
                # pause we reset the long‑term pause timer so that we
                # don't immediately pause again.
                try:
                    text = content.decode("utf-8", "ignore").lower()
                except Exception:
                    text = ""
                if "traffic limit" in text and "sec" in text:
                    self.logger.warning(
                        "SEC traffic limit page detected; pausing for 10 minutes before retrying..."
                    )
                    # The SEC will block further requests for about 10 minutes.
                    await asyncio.sleep(600)
                    # Reset the long‑term pause timer after a hard block
                    async with self.pause_lock:
                        self.next_pause_time = time.monotonic() + self.pause_interval
                    continue
                return content
            except Exception as exc:
                retries += 1
                if retries >= max_retries:
                    self.logger.error(f"Failed to download {url}: {exc}")
                    raise
                await asyncio.sleep(2 ** retries)

    async def _download_worker(
        self, session: aiohttp.ClientSession, idxs: Iterable[int], download_q: asyncio.Queue
    ) -> None:
        """Download a batch of files and push the results into a queue."""
        for i in idxs:
            url = self.urls[i]
            try:
                content = await self._fetch(session, url)
                await download_q.put((i, content))
                self.stats["downloaded"] += 1
                self.stats["bytes_downloaded"] += len(content)
                self.logger.info(f"Downloaded {url}")
            except Exception as exc:
                self.failed.append((url, str(exc)))
        # worker returns when its range is exhausted

    def _process_worker(self, process_q: queue.Queue) -> None:
        """Worker that processes downloaded bytes and writes them to disk."""
        while True:
            item = process_q.get()
            if item is None:
                process_q.task_done()
                break
            idx, content = item
            processed = self.process_func(content)
            out_path = self.output_paths[idx]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("wb") as f:
                f.write(processed)
            self.stats["processed"] += 1
            self.stats["bytes_processed"] += len(processed)
            self.logger.info(f"Processed {out_path}")
            process_q.task_done()

    async def download(self) -> None:
        """Download all files concurrently and optionally process them."""
        total = len(self.urls)
        download_q: asyncio.Queue = asyncio.Queue()
        process_q: queue.Queue = queue.Queue()
        start_time = time.time()
        progress = ProgressTracker(total)
        progress_task = asyncio.create_task(progress.update(download_q, process_q))
        async with aiohttp.ClientSession() as session:
            # start processor in a separate thread
            with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as executor:
                processor_future = executor.submit(self._process_worker, process_q)
                # schedule download workers
                tasks: List[asyncio.Task] = []
                for i in range(0, total, self.batch_size):
                    batch_range = range(i, min(i + self.batch_size, total))
                    tasks.append(
                        asyncio.create_task(
                            self._download_worker(session, batch_range, download_q)
                        )
                    )
                # move items from async queue to sync queue
                async def transfer_items() -> None:
                    while True:
                        item = await download_q.get()
                        if item is None:
                            break
                        process_q.put(item)
                        download_q.task_done()
                transfer_task = asyncio.create_task(transfer_items())
                # wait for download tasks to complete
                await asyncio.gather(*tasks)
                # signal the end of downloads
                await download_q.put(None)
                # wait for transfer to finish
                await transfer_task
                # signal end of processing
                process_q.put(None)
                # wait for processor to complete
                processor_future.result()
        await progress_task
        self.stats["elapsed"] = time.time() - start_time

    def log_summary(self) -> None:
        """Log a human‑readable summary of the download operation."""
        total = self.stats["total"]
        self.logger.info(
            f"Downloaded {self.stats['downloaded']} / {total} files successfully; "
            f"processed {self.stats['processed']} files."
        )
        if self.stats["bytes_downloaded"] and self.stats["elapsed"]:
            speed = self.stats["bytes_downloaded"] / max(1.0, self.stats["elapsed"]) / 1024 / 1024
            self.logger.info(f"Average download speed: {speed:.2f} MB/s")
        if self.failed:
            self.logger.warning(
                f"{len(self.failed)} files failed to download.  See logs for details."
            )

    async def _maybe_pause(self) -> None:
        """Pause all download tasks periodically to reduce sustained request rate.

        The SEC permits up to 10 requests per second, but to stay within
        70–80 % of that limit we insert a pause every few minutes.  This
        method is protected by a lock to ensure that only one coroutine
        initiates the sleep at a time.  The caller should await this
        method before making an HTTP request.
        """
        now = time.monotonic()
        async with self.pause_lock:
            if now >= self.next_pause_time:
                # Compute the next pause time relative to the start of this pause
                self.logger.info(
                    f"Pausing downloads for {self.pause_duration} seconds to respect long‑term rate limits..."
                )
                await asyncio.sleep(self.pause_duration)
                self.next_pause_time = now + self.pause_interval

__all__ = ["RateLimiter", "ProgressTracker", "Downloader"]