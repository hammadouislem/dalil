"""Shared HTTP session with retries, back-off and polite rate limiting."""

from __future__ import annotations

import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from dalil.config import HTTP_MAX_RETRIES, HTTP_TIMEOUT_S, USER_AGENT


def make_session() -> requests.Session:
    """Session that retries transient errors (429/5xx) with exponential back-off."""
    retry = Retry(
        total=HTTP_MAX_RETRIES,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class RateLimiter:
    """Blocks so that at most ``per_minute`` calls are issued per minute."""

    def __init__(self, per_minute: int) -> None:
        if per_minute <= 0:
            raise ValueError("per_minute must be positive")
        self._interval = 60.0 / per_minute
        self._last = 0.0

    def wait(self) -> None:
        delay = self._last + self._interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()


def get_json(session: requests.Session, url: str, limiter: RateLimiter | None = None,
             **params: Any) -> Any:
    """GET ``url`` and decode JSON, raising on HTTP errors."""
    if limiter is not None:
        limiter.wait()
    resp = session.get(url, params=params or None, timeout=HTTP_TIMEOUT_S)
    resp.raise_for_status()
    return resp.json()
