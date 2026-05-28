"""NYC GeoSearch wrapper — geocode addresses to BIN/BBL."""

from __future__ import annotations

import logging

import httpx

from dob_chatbot.config import get_settings
from dob_chatbot.models import Address

logger = logging.getLogger(__name__)


async def geocode_address(address: str) -> Address | None:
    """Geocode a street address using NYC GeoSearch.

    Returns an Address with BIN/BBL on success, or None if the address
    cannot be resolved or is ambiguous (multiple buildings).
    """
    settings = get_settings()
    url = settings.geosearch_url
    params = {"text": address}

    logger.debug("GeoSearch query: %s %s", url, params)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        logger.error("GeoSearch request failed: %s", exc)
        return None

    data = resp.json()
    features = data.get("features", [])

    if not features:
        logger.info("GeoSearch returned no results for: %s", address)
        return None

    # Check for ambiguity: multiple features with different BINs
    bins = set()
    for f in features:
        pad = f.get("properties", {}).get("addendum", {}).get("pad", {})
        b = pad.get("bin")
        if b:
            bins.add(b)

    if len(bins) > 1:
        logger.info(
            "GeoSearch returned ambiguous results (%d distinct BINs) for: %s",
            len(bins),
            address,
        )
        return None

    # Use the first feature
    feature = features[0]
    props = feature.get("properties", {})
    pad = props.get("addendum", {}).get("pad", {})
    bin_val = pad.get("bin")
    bbl_val = pad.get("bbl")

    if not bin_val:
        logger.warning("GeoSearch result missing BIN for: %s", address)
        return None

    coords = feature.get("geometry", {}).get("coordinates", [None, None])
    longitude = coords[0] if len(coords) > 0 else None
    latitude = coords[1] if len(coords) > 1 else None

    return Address(
        raw_input=address,
        normalized=props.get("label", address),
        bin=bin_val,
        bbl=bbl_val or "",
        latitude=latitude,
        longitude=longitude,
    )
