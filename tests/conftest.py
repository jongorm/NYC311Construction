import os

import pytest


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "live: tests that hit live APIs (require API keys)")


def pytest_collection_modifyitems(config, items):
    """Skip live tests when required API keys are not set."""
    has_socrata = bool(os.environ.get("SOCRATA_APP_TOKEN"))
    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))

    if has_socrata and has_anthropic:
        return

    reasons = []
    if not has_socrata:
        reasons.append("SOCRATA_APP_TOKEN not set")
    if not has_anthropic:
        reasons.append("ANTHROPIC_API_KEY not set")

    skip_live = pytest.mark.skip(reason=", ".join(reasons))
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
