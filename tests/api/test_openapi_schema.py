"""The API's schema and the file the frontend's types come from (D34, D129; WI-0.11).

``tests/openapi_schema.py`` exports the schema from the app object into
``frontend/openapi.json``; CI's ``test`` job runs its ``check``. The other link, types
against file, is ``frontend/tests/functional/api-types.test.ts``.
"""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from sec_generative_search.api.routes import rag
from sec_generative_search.api.schemas import RagQueryResponse
from sec_generative_search.config.settings import reload_settings
from sec_generative_search.core.types import TokenUsage

_HELPER = Path(__file__).resolve().parents[1] / "openapi_schema.py"

pytestmark = pytest.mark.decision("D34", "D129")


@pytest.fixture(scope="module")
def helper() -> ModuleType:
    spec = importlib.util.spec_from_file_location("openapi_schema", _HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def schema(helper: ModuleType) -> dict[str, Any]:
    return helper.export()


def test_the_tracked_schema_matches_the_app(helper: ModuleType) -> None:
    assert helper.SCHEMA.name == "openapi.json" and helper.SCHEMA.parent.name == "frontend"
    assert helper.main(["openapi_schema.py", "check"]) == 0, (
        "the API's schema changed: run `python tests/openapi_schema.py write` and "
        "`pnpm generate:api-types` in frontend/, then review both diffs"
    )


def test_a_renamed_response_field_makes_the_tracked_schema_stale(
    helper: ModuleType, schema: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # G-2.15's reproduction: rename a field in a response; both suites used to pass.
    renamed = copy.deepcopy(schema)
    properties = renamed["components"]["schemas"]["StatusResponse"]["properties"]
    properties["storage_filing_count"] = properties.pop("storage_filings")
    tracked = tmp_path / "openapi.json"
    tracked.write_text(helper.render(renamed), encoding="utf-8")
    assert helper.main(["openapi_schema.py", "check"], tracked) == 1
    assert "stale" in capsys.readouterr().err


def test_a_missing_schema_fails_and_write_creates_it(helper: ModuleType, tmp_path: Path) -> None:
    tracked = tmp_path / "openapi.json"
    assert helper.main(["openapi_schema.py", "check"], tracked) == 1
    assert helper.main(["openapi_schema.py", "write"], tracked) == 0
    assert helper.main(["openapi_schema.py", "check"], tracked) == 0


@pytest.mark.parametrize("argv", [[], ["update"], ["check", "write"]])
def test_the_helper_refuses_unknown_arguments(helper: ModuleType, argv: list[str]) -> None:
    assert helper.main(["openapi_schema.py", *argv]) == 2


def test_the_export_does_not_depend_on_the_protected_mode_switch(
    helper: ModuleType, schema: dict[str, Any], clean_env: pytest.MonkeyPatch
) -> None:
    # With a key set the /openapi.json route is off; the app object still answers.
    clean_env.setenv("API_KEY", "a-key-for-this-test-only")
    clean_env.setenv("SEARCH_TOP_K", "17")
    reload_settings()
    assert helper.export() == schema


def test_defaulted_fields_are_required_in_responses_and_optional_in_requests(
    schema: dict[str, Any],
) -> None:
    models = schema["components"]["schemas"]
    # Every response carries them, so the frontend must not see them as optional.
    assert "filings_done" in models["TaskProgressSchema"]["required"]
    assert "estimated_cost_usd" in models["RagQueryResponse"]["required"]
    # A caller may still leave a defaulted request field out.
    assert models["SearchRequest"]["required"] == ["query"]


def test_the_stream_final_event_is_the_query_response_without_citations() -> None:
    # The schema does not describe event bodies. The frontend derives this event's type
    # as RagQueryResponse without citations (frontend/src/lib/api.ts).
    result = SimpleNamespace(
        answer="a",
        provider="p",
        model="m",
        prompt_version="v",
        token_usage=TokenUsage(input_tokens=1, output_tokens=2),
        latency_seconds=0.1,
    )
    capability = SimpleNamespace(input_cost_per_mtok=None, output_cost_per_mtok=None)
    payload = rag._final_payload(result, refused=False, capability=capability)  # type: ignore[arg-type]
    assert payload.keys() == RagQueryResponse.model_fields.keys() - {"citations"}
    RagQueryResponse.model_validate({**payload, "citations": []})
