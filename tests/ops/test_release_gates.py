"""The tracked 1.0 gates file: exactly E1 to E17, three statuses (D118; WI-0.9).

``.github/release-gates.toml`` holds each 1.0 gate's short name, its status (open,
passed or waived), a link to its evidence and a date. The ``v1.0.0`` tag run reads
it (WI-7.8): it refuses while any gate is open and copies each waiver and its
reason into the release notes. These static tests keep the file in the shape that
run reads: exactly E1 to E17, in order, one entry each, each under its own name;
only the known keys; only the three statuses; a date on every gate; evidence on a
passed or waived gate; a reason on a waived gate and on no other. One validator
checks the real file and every tampered copy, so a negative test cannot pass
against a different check.
"""

from __future__ import annotations

import copy
import datetime
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GATES_FILE = _REPO_ROOT / ".github" / "release-gates.toml"

_EXPECTED_IDS = [f"E{n}" for n in range(1, 18)]
# Each ID's short name, so that no gate is renumbered or swapped for another.
_EXPECTED_NAMES = {
    "E1": "Load test on T4 and L4",
    "E2": "Calibration on T4, L4 and G4",
    "E3": "Evaluation kit, retrieval half",
    "E4": "Evaluation kit, answer half",
    "E5": "Fault suite",
    "E6": "Restore drill",
    "E7": "Upgrade matrix",
    "E8": "PostgreSQL version",
    "E9": "Podman matrix",
    "E10": "Signing drill",
    "E11": "Prompt review",
    "E12": "Documentation review",
    "E13": "Licences",
    "E14": "Monitoring wording",
    "E15": "The checkpoint",
    "E16": "Agent security review",
    "E17": "AWS and Azure",
}
_STATUSES = ("open", "passed", "waived")
_REQUIRED_KEYS = frozenset({"id", "name", "status", "evidence", "date"})
_KEYS = _REQUIRED_KEYS | {"reason"}

pytestmark = [pytest.mark.security, pytest.mark.decision("D118")]


def gate_errors(document: dict[str, Any]) -> list[str]:
    """Return every reason the parsed gates file is malformed; empty when valid."""
    errors: list[str] = []
    unknown_top = sorted(set(document) - {"gate"})
    if unknown_top:
        errors.append(f"unknown top-level key(s) {unknown_top}")
    gates = document.get("gate")
    if not isinstance(gates, list) or not all(isinstance(gate, dict) for gate in gates):
        return [*errors, "the file needs one [[gate]] table per gate"]

    ids = [gate.get("id") for gate in gates]
    if ids != _EXPECTED_IDS:
        errors.append(f"gate IDs must be exactly E1 to E17, in order, once each; found {ids}")

    for position, gate in enumerate(gates, start=1):
        label = gate["id"] if isinstance(gate.get("id"), str) else f"entry {position}"
        unknown = sorted(set(gate) - _KEYS)
        if unknown:
            errors.append(f"{label}: unknown key(s) {unknown}")
        missing = sorted(_REQUIRED_KEYS - set(gate))
        if missing:
            errors.append(f"{label}: missing key(s) {missing}")

        name = gate.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{label}: a gate needs a short name")

        status = gate.get("status")
        if status not in _STATUSES:
            errors.append(f"{label}: status {status!r} is not open, passed or waived")

        date = gate.get("date")
        # tomllib reads an offset or local date-time as ``datetime``, a subclass of ``date``.
        if not isinstance(date, datetime.date) or isinstance(date, datetime.datetime):
            errors.append(f"{label}: date must be a TOML date (YYYY-MM-DD)")

        evidence = gate.get("evidence")
        if not isinstance(evidence, str):
            errors.append(f"{label}: evidence must be a string")
        elif status in ("passed", "waived") and not evidence.strip():
            errors.append(f"{label}: a {status} gate needs a link to its evidence")

        if status == "waived":
            reason = gate.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                errors.append(f"{label}: a waived gate needs a written reason")
        elif "reason" in gate:
            errors.append(f"{label}: only a waived gate carries a reason")
    return errors


def _load() -> dict[str, Any]:
    with _GATES_FILE.open("rb") as handle:
        return tomllib.load(handle)


def _gate(document: dict[str, Any], gate_id: str) -> dict[str, Any]:
    return next(gate for gate in document["gate"] if gate.get("id") == gate_id)


# ---------------------------------------------------------------------------
# The real file
# ---------------------------------------------------------------------------


def test_the_gates_file_is_valid() -> None:
    assert gate_errors(_load()) == []


def test_the_gates_file_lists_exactly_e1_to_e17() -> None:
    assert [gate["id"] for gate in _load()["gate"]] == _EXPECTED_IDS


def test_every_gate_keeps_its_own_name() -> None:
    assert {gate["id"]: gate["name"] for gate in _load()["gate"]} == _EXPECTED_NAMES


def test_every_gate_status_is_open_passed_or_waived() -> None:
    statuses = {gate["id"]: gate["status"] for gate in _load()["gate"]}
    assert set(statuses.values()) <= set(_STATUSES), statuses


# ---------------------------------------------------------------------------
# Tampered copies: each must be refused for its own reason
# ---------------------------------------------------------------------------


def _drop_e17(doc: dict[str, Any]) -> None:
    doc["gate"].pop()


def _add_e18(doc: dict[str, Any]) -> None:
    doc["gate"].append({**doc["gate"][-1], "id": "E18"})


def _duplicate_e3(doc: dict[str, Any]) -> None:
    doc["gate"].insert(3, copy.deepcopy(_gate(doc, "E3")))


def _swap_e1_e2(doc: dict[str, Any]) -> None:
    doc["gate"][0], doc["gate"][1] = doc["gate"][1], doc["gate"][0]


def _status_done(doc: dict[str, Any]) -> None:
    _gate(doc, "E5")["status"] = "done"


def _status_capitalised(doc: dict[str, Any]) -> None:
    _gate(doc, "E5")["status"] = "Passed"


def _status_missing(doc: dict[str, Any]) -> None:
    del _gate(doc, "E5")["status"]


def _waived_with_empty_reason(doc: dict[str, Any]) -> None:
    _gate(doc, "E9").update(status="waived", evidence="https://example.invalid/e9", reason=" ")


def _waived_without_reason(doc: dict[str, Any]) -> None:
    _gate(doc, "E9").update(status="waived", evidence="https://example.invalid/e9")


def _passed_without_evidence(doc: dict[str, Any]) -> None:
    _gate(doc, "E10").update(status="passed", evidence="")


def _reason_on_an_open_gate(doc: dict[str, Any]) -> None:
    _gate(doc, "E11")["reason"] = "not needed"


def _unknown_gate_key(doc: dict[str, Any]) -> None:
    _gate(doc, "E16")["skip"] = True


def _unknown_top_level_key(doc: dict[str, Any]) -> None:
    doc["waivers"] = ["E16"]


def _name_missing(doc: dict[str, Any]) -> None:
    del _gate(doc, "E6")["name"]


def _name_blank(doc: dict[str, Any]) -> None:
    _gate(doc, "E6")["name"] = ""


def _date_as_a_string(doc: dict[str, Any]) -> None:
    _gate(doc, "E2")["date"] = "2026-12-11"


def _date_as_a_datetime(doc: dict[str, Any]) -> None:
    _gate(doc, "E2")["date"] = datetime.datetime(2026, 12, 11, 9, 0, tzinfo=datetime.UTC)


def _no_gate_tables(doc: dict[str, Any]) -> None:
    del doc["gate"]


_TAMPERED: list[tuple[str, Callable[[dict[str, Any]], None], str]] = [
    ("E17 dropped", _drop_e17, "exactly E1 to E17"),
    ("E18 added", _add_e18, "exactly E1 to E17"),
    ("E3 duplicated", _duplicate_e3, "exactly E1 to E17"),
    ("E1 and E2 swapped", _swap_e1_e2, "exactly E1 to E17"),
    ("status done", _status_done, "E5: status 'done' is not open, passed or waived"),
    ("status Passed", _status_capitalised, "E5: status 'Passed' is not open, passed or waived"),
    ("status missing", _status_missing, "E5: missing key(s) ['status']"),
    ("waived, blank reason", _waived_with_empty_reason, "E9: a waived gate needs a written reason"),
    ("waived, no reason", _waived_without_reason, "E9: a waived gate needs a written reason"),
    ("passed, no evidence", _passed_without_evidence, "E10: a passed gate needs a link"),
    ("reason on an open gate", _reason_on_an_open_gate, "E11: only a waived gate carries a reason"),
    ("unknown gate key", _unknown_gate_key, "E16: unknown key(s) ['skip']"),
    ("unknown top-level key", _unknown_top_level_key, "unknown top-level key(s) ['waivers']"),
    ("name missing", _name_missing, "E6: missing key(s) ['name']"),
    ("name blank", _name_blank, "E6: a gate needs a short name"),
    ("date as a string", _date_as_a_string, "E2: date must be a TOML date"),
    ("date as a date-time", _date_as_a_datetime, "E2: date must be a TOML date"),
    ("no gate tables", _no_gate_tables, "the file needs one [[gate]] table per gate"),
]


@pytest.mark.parametrize(
    ("tamper", "expected"),
    [pytest.param(tamper, expected, id=name) for name, tamper, expected in _TAMPERED],
)
def test_a_tampered_gates_file_is_refused_for_its_reason(
    tamper: Callable[[dict[str, Any]], None], expected: str
) -> None:
    document = _load()
    tamper(document)
    errors = gate_errors(document)
    assert any(expected in error for error in errors), errors


# ---------------------------------------------------------------------------
# What the owner will record: a pass and a waiver are accepted
# ---------------------------------------------------------------------------


def test_a_passed_gate_and_a_waived_gate_with_their_records_are_accepted() -> None:
    document = _load()
    _gate(document, "E10").update(
        status="passed", evidence="https://example.invalid/e10", date=datetime.date(2027, 3, 1)
    )
    _gate(document, "E17").update(
        status="waived",
        evidence="https://example.invalid/e17",
        date=datetime.date(2027, 3, 2),
        reason="A written reason from the owner.",
    )
    assert gate_errors(document) == []
