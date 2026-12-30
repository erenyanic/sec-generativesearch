"""Tests for the admin-gated metrics exposition route.

Single endpoint under test: ``GET /api/metrics``.

Coverage focuses on:

    - the OpenMetrics exposition body + ``text/plain`` content type +
      ``Cache-Control: no-store``;
    - the **admin gate**: nobody → 401, a user → 403, an admin → 200;
    - the **503 fallback** when the ``[metrics]`` extra is absent;
    - the route reflects no request input (it takes none) and the body
      carries only the content-free series the facade admits;
    - rate-limit / body-cap classification (``general`` bucket, 1 KiB).
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from sec_generative_search.core.metrics import get_metrics, reset_metrics

pytestmark = pytest.mark.usefixtures("_reset_metrics_singleton")


@pytest.fixture
def _reset_metrics_singleton() -> Iterator[None]:
    reset_metrics()
    yield
    reset_metrics()


# ---------------------------------------------------------------------------
# Exposition body
# ---------------------------------------------------------------------------


class TestExposition:
    def test_returns_openmetrics_body(self, admin_client: TestClient) -> None:
        pytest.importorskip("prometheus_client")
        # Record a sample so the body is non-trivial.
        get_metrics().observe_ingestion(2.5)

        response = admin_client.get("/api/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
        # Operator-only snapshot — never cached by a shared proxy.
        assert response.headers["cache-control"] == "no-store"
        assert "sec_ingestion_duration_seconds" in response.text

    def test_503_when_extra_absent(
        self, admin_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Simulate a deployment without ``prometheus-client``: the facade
        # renders ``None`` and the route MUST 503 with an install hint
        # rather than an empty 200 a scraper would treat as "no samples".
        class _InertMetrics:
            def render_latest(self) -> None:
                return None

        monkeypatch.setattr(
            "sec_generative_search.api.routes.metrics.get_metrics",
            lambda: _InertMetrics(),
        )

        response = admin_client.get("/api/metrics")
        assert response.status_code == 503
        body = response.json()
        assert body["error"] == "metrics_unavailable"
        assert "metrics" in body["hint"].lower()


# ---------------------------------------------------------------------------
# Admin gate
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestMetricsAuthGate:
    @pytest.mark.decision("D28")
    def test_without_shared_keys_the_role_still_decides(
        self, api_client: TestClient, user_client: TestClient, admin_client: TestClient
    ) -> None:
        pytest.importorskip("prometheus_client")
        assert [
            c.get("/api/metrics").status_code for c in (api_client, user_client, admin_client)
        ] == [
            401,
            403,
            200,
        ]


# ---------------------------------------------------------------------------
# Content-free contract + classification
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestMetricsPrivacy:
    def test_body_carries_no_request_input(self, admin_client: TestClient) -> None:
        pytest.importorskip("prometheus_client")
        # The route takes no input; a query string MUST NOT appear in the
        # exposition body (the endpoint never reflects request data).
        get_metrics().observe_retrieval(0.1)
        response = admin_client.get("/api/metrics?ticker=AAPL&q=secret-query")
        assert response.status_code == 200
        assert "AAPL" not in response.text
        assert "secret-query" not in response.text

    def test_path_classifies_as_general_with_1kib_cap(self) -> None:
        from sec_generative_search.api.policies import resolve_policy

        policy = resolve_policy("/api/metrics/", "GET")
        assert policy.rate_category == "general"
        assert policy.max_body_bytes == 1024
