"""The API's OpenAPI schema as a tracked file (D34, D129; WI-0.11).

    python tests/openapi_schema.py write  # after a change to the API
    python tests/openapi_schema.py check  # CI job "test"

``frontend/openapi.json`` is the contract between the API and the frontend. This script
exports it from the app object, never over HTTP: the ``/openapi.json`` route is off
whenever ``API_KEY`` is set. The frontend's types are generated from the file
(``pnpm generate:api-types``), and CI checks both links: file against app here, types
against file in the ``frontend`` job. So neither job needs the other's toolchain, and a
change to the API shows up as a reviewed diff.

The export starts no server and opens no store: the app's lifespan never runs. The
schema does not depend on the settings, and a local ``.env`` is not read.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
SCHEMA = REPO / "frontend" / "openapi.json"

_REGENERATE = (
    "python tests/openapi_schema.py write && (cd frontend && pnpm generate:api-types), "
    "then review both diffs"
)


def export() -> dict[str, Any]:
    """The schema of the app object, whatever the protected-mode switch says."""
    from sec_generative_search.api.app import create_app

    return create_app().openapi()


def render(schema: dict[str, Any]) -> str:
    """*schema* as the tracked file holds it: stable key order, one final newline."""
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def check(path: Path, rendered: str) -> str | None:
    """Why the file at *path* is not *rendered*; ``None`` when it is."""
    if not path.is_file():
        return f"{path.name} is missing"
    if path.read_text(encoding="utf-8") != rendered:
        return f"{path.name} is stale: the API's schema has changed"
    return None


def main(argv: list[str], path: Path = SCHEMA) -> int:
    if argv[1:] not in (["check"], ["write"]):
        print("usage: python tests/openapi_schema.py check|write", file=sys.stderr)
        return 2
    rendered = render(export())
    if argv[1] == "write":
        path.write_text(rendered, encoding="utf-8")
        print(f"Wrote {path}.")
        return 0
    problem = check(path, rendered)
    if problem is not None:
        print(f"error: {problem}. Run: {_REGENERATE}.", file=sys.stderr)
        return 1
    print(f"{path.name} matches the app.")
    return 0


if __name__ == "__main__":
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"  # before the settings module is imported
    sys.exit(main(sys.argv))
