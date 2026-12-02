"""tests/locked_env.py: CI and development run on the image lock's versions (D46)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "locked_env.py"

pytestmark = [pytest.mark.security, pytest.mark.decision("D46")]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("locked_env", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


le = _load()

LOCK = (
    "# header\n"
    "aaa==1.0 \\\n    --hash=sha256:00\n    # via x\n"
    "pysqlcipher3==1.2.0 \\\n    --hash=sha256:11\n"
    "zzz==2.0 \\\n    --hash=sha256:22\n"
)
DOCKERFILE = 'RUN pip install "torch==2.14.1" --index-url x\n'


def test_the_only_exception_is_pysqlcipher3() -> None:
    # Owner, 2026-12-02: until WI-1.5. Another exception is a new decision.
    assert sorted(le.NOT_INSTALLED) == ["pysqlcipher3"]


def test_filter_drops_the_exception_and_keeps_every_other_hash() -> None:
    out = le.filter_lock(LOCK)
    assert "pysqlcipher3" not in out and "sha256:11" not in out
    assert "sha256:00" in out and "sha256:22" in out
    real = le.IMAGE_LOCK.read_text(encoding="utf-8")
    assert le.pins(le.filter_lock(real)).keys() == le.pins(real).keys() - le.NOT_INSTALLED


def test_a_stale_exception_is_refused() -> None:
    with pytest.raises(ValueError, match="drop the exception"):
        le.filter_lock("aaa==1.0\n")


def test_expected_packages_come_from_both_locks_and_the_dockerfile() -> None:
    assert le.expected_packages(LOCK, "tool==3.0\n", DOCKERFILE) == {
        "aaa": "1.0",
        "zzz": "2.0",
        "tool": "3.0",
        "torch": "2.14.1",
    }


def test_disagreeing_locks_and_an_unpinned_torch_are_refused() -> None:
    with pytest.raises(ValueError, match="different versions"):
        le.expected_packages(LOCK, "aaa==9\n", DOCKERFILE)
    with pytest.raises(ValueError, match="pin torch"):
        le.expected_packages(LOCK, "", 'RUN pip install "torch>=2.2"\n')


def test_every_kind_of_difference_is_reported() -> None:
    expected = {"aaa": "1.0", "bbb": "1.0", "torch": "2.14.1"}
    same = {**expected, "torch": "2.14.1+cpu", "pip": "26", "sec-generative-search": "0.1"}
    assert le.differences(expected, same) == []
    assert le.differences(expected, {"aaa": "1.1", "torch": "2.14.1+cu126", "extra": "5"}) == [
        "aaa: locked 1.0, installed 1.1",
        "bbb==1.0 is locked but not installed",
        "extra==5 is installed but in no lock",
        "torch: locked 2.14.1, installed 2.14.1+cu126",
    ]


def test_runner_bootstrap_packages_are_ignored_only_while_unlocked() -> None:
    assert le.differences({}, {"setuptools": "80", "wheel": "0.45"}) == []
    assert le.differences({"setuptools": "84"}, {"setuptools": "80"}) == [
        "setuptools: locked 84, installed 80"
    ]


def test_the_tracked_locks_load() -> None:
    expected = le.expected_packages(
        le.IMAGE_LOCK.read_text(encoding="utf-8"),
        le.DEV_LOCK.read_text(encoding="utf-8"),
        le.DOCKERFILE.read_text(encoding="utf-8"),
    )
    assert {"edgartools", "torch", "pytest", "ruff"} <= expected.keys()
