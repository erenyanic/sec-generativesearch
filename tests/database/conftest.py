"""Shared fixtures for the database test package.

The PostgreSQL fixtures (``postgres_database``, ``migrated_database``,
``app_pool`` and the rest) live in ``tests/conftest.py``: tests outside this
package use the server too.
"""

from __future__ import annotations

from datetime import date

import pytest

from sec_generative_search.core.types import FilingIdentifier


@pytest.fixture
def sample_filing_id() -> FilingIdentifier:
    """A realistic AAPL 10-K :class:`FilingIdentifier` with a synthetic accession.

    Ticker and form type are upper-cased by ``FilingIdentifier.__post_init__``
    — tests rely on that invariant, so the literal strings here mirror the
    canonical form.
    """
    return FilingIdentifier(
        ticker="AAPL",
        form_type="10-K",
        filing_date=date(2023, 11, 3),
        accession_number="0000320193-23-000077",
    )
