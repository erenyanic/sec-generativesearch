"""mypy as a blocking check, strict on the security-critical modules (D115 d; WI-0.5).

The configuration is ``[tool.mypy]`` in ``pyproject.toml``; CI's ``mypy`` job runs
``mypy`` with no arguments. These tests lock the strict list and its flags, and run
mypy on a throwaway tree under the project's configuration: a type error in a strict
module fails, while the same code in a gradual module passes.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

_REPO = Path(__file__).resolve().parents[2]
_PYPROJECT = _REPO / "pyproject.toml"
_PACKAGE = _REPO / "src" / "sec_generative_search"

# The security-critical modules that exist at step 0 (WI-0.5). Each later work item
# that adds one (identity, keys, vault server side, ledger, audit, queue lease, the
# settings catalogue) adds it here and to pyproject.toml.
STRICT_MODULES = {
    "sec_generative_search.core.security",
    "sec_generative_search.core.user_auth",
    "sec_generative_search.core.credentials",
    "sec_generative_search.core.envelope",
    "sec_generative_search.core.vault_formats",
    "sec_generative_search.config.settings",
    "sec_generative_search.config.settings_catalogue",
    "sec_generative_search.database.chats",
    "sec_generative_search.database.column_keys",
    "sec_generative_search.database.credentials",
    "sec_generative_search.database.machine_tokens",
    "sec_generative_search.database.migrate",
    "sec_generative_search.database.postgres",
    "sec_generative_search.database.rate_counters",
    "sec_generative_search.database.schema",
    "sec_generative_search.database.sessions",
    "sec_generative_search.database.users",
}
# mypy's --strict, as per-module flags (`strict` itself is global-only).
STRICT_FLAGS = {
    "disallow_untyped_defs": True,
    "disallow_incomplete_defs": True,
    "disallow_untyped_calls": True,
    "disallow_untyped_decorators": True,
    "disallow_any_generics": True,
    "disallow_subclassing_any": True,
    "check_untyped_defs": True,
    "warn_return_any": True,
    "implicit_reexport": False,
    "strict_equality": True,
    "extra_checks": True,
}

pytestmark = pytest.mark.decision("D115")


def _mypy_config() -> dict[str, Any]:
    return tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["tool"]["mypy"]


def _strict_override() -> dict[str, Any]:
    overrides = [o for o in _mypy_config().get("overrides", []) if "disallow_untyped_defs" in o]
    assert len(overrides) == 1, "pyproject.toml must hold exactly one strict override"
    return overrides[0]


@pytest.mark.security
def test_the_strict_list_is_the_security_critical_modules() -> None:
    override = _strict_override()
    assert set(override["module"]) == STRICT_MODULES
    for module in STRICT_MODULES:
        relative = module.removeprefix("sec_generative_search.").replace(".", "/") + ".py"
        assert (_PACKAGE / relative).is_file(), f"{module} is listed but does not exist"


@pytest.mark.security
def test_the_strict_modules_carry_every_strict_flag() -> None:
    override = _strict_override()
    assert {k: v for k, v in override.items() if k != "module"} == STRICT_FLAGS


@pytest.mark.security
def test_ignores_name_their_code_and_go_when_unused() -> None:
    # A bare `# type: ignore` would hide every error on its line, and a stale one
    # would hide the next error to land there.
    config = _mypy_config()
    assert config["files"] == ["src/sec_generative_search"]
    assert config["warn_unused_ignores"] is True
    assert "ignore-without-code" in config["enable_error_code"]
    assert "ignore_errors" not in str(config), "no module is exempt from checking"
    for override in config.get("overrides", []):
        assert "ignore_errors" not in override and "follow_imports" not in override


def _run_mypy(tmp_path: Path, modules: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """mypy under the project's configuration, on a tree holding only *modules*."""
    shutil.copy(_PYPROJECT, tmp_path / "pyproject.toml")
    root = tmp_path / "src" / "sec_generative_search"
    for package in ("", "core", "config", "database"):
        (root / package).mkdir(parents=True, exist_ok=True)
        (root / package / "__init__.py").write_text("", encoding="utf-8")
    for relative, source in modules.items():
        (root / relative).write_text(source, encoding="utf-8")
    return subprocess.run(  # noqa: S603 — fixed argv (this interpreter), no shell
        [sys.executable, "-m", "mypy", "--cache-dir", str(tmp_path / ".mypy_cache")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


_UNTYPED = "def compare(a, b):\n    return a == b\n"
_WRONG_TYPE = "def length(value: str) -> int:\n    return value\n"


@pytest.mark.security
def test_an_untyped_function_in_a_strict_module_fails(tmp_path: Path) -> None:
    result = _run_mypy(tmp_path, {"core/security.py": _UNTYPED})
    assert result.returncode == 1, result.stdout + result.stderr
    assert "core/security.py" in result.stdout
    assert "[no-untyped-def]" in result.stdout


@pytest.mark.security
def test_a_type_error_in_a_strict_module_fails(tmp_path: Path) -> None:
    result = _run_mypy(tmp_path, {"database/users.py": _WRONG_TYPE})
    assert result.returncode == 1, result.stdout + result.stderr
    assert "[return-value]" in result.stdout


def test_the_same_untyped_function_in_a_gradual_module_passes(tmp_path: Path) -> None:
    result = _run_mypy(tmp_path, {"core/other.py": _UNTYPED})
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_type_error_in_a_gradual_module_still_fails(tmp_path: Path) -> None:
    # Gradual is not unchecked: annotated code is checked everywhere.
    result = _run_mypy(tmp_path, {"core/other.py": _WRONG_TYPE})
    assert result.returncode == 1, result.stdout + result.stderr


def test_a_bare_or_unused_ignore_fails(tmp_path: Path) -> None:
    bare = 'x: int = "one"  # type: ignore\n'
    unused = "y: int = 1  # type: ignore[assignment]\n"
    result = _run_mypy(tmp_path, {"core/other.py": bare + unused})
    assert result.returncode == 1, result.stdout + result.stderr
    assert "[ignore-without-code]" in result.stdout
    assert "[unused-ignore]" in result.stdout
