"""Generic async SoQL client for NYC Open Data (Socrata)."""

from __future__ import annotations

import logging

import httpx

from dob_chatbot.config import get_settings

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_BACKOFF = [1.0, 2.0, 4.0]

# Module-level shared client. Lazily initialized, reused across all queries.
_shared_client: httpx.AsyncClient | None = None
_shared_client_token: str | None = None


def _get_shared_client(app_token: str) -> httpx.AsyncClient:
    """Return a shared AsyncClient, creating it on first use.

    Connection pooling and concurrency limits are handled at the
    transport layer via httpx.Limits rather than an external semaphore.
    """
    global _shared_client, _shared_client_token

    if _shared_client is None or _shared_client.is_closed or _shared_client_token != app_token:
        settings = get_settings()
        max_conn = settings.socrata_max_concurrent

        headers = {}
        if app_token:
            headers["X-App-Token"] = app_token

        _shared_client = httpx.AsyncClient(
            timeout=30.0,
            limits=httpx.Limits(
                max_connections=max_conn,
                max_keepalive_connections=max_conn,
            ),
            headers=headers,
        )
        _shared_client_token = app_token

    return _shared_client


class SocrataClient:
    """Async client for querying NYC Open Data via SoQL.

    Uses a shared httpx.AsyncClient for connection reuse and transport-level
    concurrency limiting. Retries on 429 (rate limit) and 5xx errors with
    exponential backoff.
    """

    def __init__(
        self,
        base_url: str | None = None,
        app_token: str | None = None,
    ):
        settings = get_settings()
        self.base_url = base_url or settings.socrata_base_url
        self.app_token = app_token if app_token is not None else settings.socrata_app_token

    async def query(
        self,
        dataset_id: str,
        *,
        where: str | None = None,
        select: str | None = None,
        order: str | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        """Execute a SoQL query and return the parsed JSON rows."""
        url = f"{self.base_url}/{dataset_id}.json"

        params: dict[str, str | int] = {}
        if where:
            params["$where"] = where
        if select:
            params["$select"] = select
        if order:
            params["$order"] = order
        if limit is not None:
            params["$limit"] = limit

        logger.debug("SoQL query: %s params=%s", url, params)

        client = _get_shared_client(self.app_token)
        return await self._request_with_retry(client, url, params)

    async def _request_with_retry(
        self,
        client: httpx.AsyncClient,
        url: str,
        params: dict,
    ) -> list[dict]:
        """Make the HTTP request, retrying on 429 and 5xx with backoff."""
        import asyncio

        last_exc: Exception | None = None

        for attempt in range(_MAX_RETRIES):
            try:
                resp = await client.get(url, params=params)

                if resp.status_code == 429 or resp.status_code >= 500:
                    delay = _RETRY_BACKOFF[attempt] if attempt < len(_RETRY_BACKOFF) else _RETRY_BACKOFF[-1]
                    logger.warning(
                        "Socrata returned %d, retrying in %.1fs (attempt %d/%d)",
                        resp.status_code, delay, attempt + 1, _MAX_RETRIES,
                    )
                    await asyncio.sleep(delay)
                    continue

                resp.raise_for_status()
                return resp.json()

            except httpx.HTTPStatusError:
                raise
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < _MAX_RETRIES - 1:
                    delay = _RETRY_BACKOFF[attempt]
                    logger.warning(
                        "Socrata request failed: %s, retrying in %.1fs (attempt %d/%d)",
                        exc, delay, attempt + 1, _MAX_RETRIES,
                    )
                    await asyncio.sleep(delay)

        # Exhausted retries
        if last_exc:
            raise last_exc
        raise httpx.HTTPStatusError(
            f"Socrata returned error after {_MAX_RETRIES} retries",
            request=httpx.Request("GET", url),
            response=resp,
        )
