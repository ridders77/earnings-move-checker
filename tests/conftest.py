"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from emc.data.sec_edgar import SecClient


@pytest.fixture(autouse=True)
def reset_sec_circuit_breaker():
    """The SEC refusal breaker is process-wide: reset it around every test."""
    SecClient._refused_until = None
    yield
    SecClient._refused_until = None
