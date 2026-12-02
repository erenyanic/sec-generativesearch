"""Check the tracked test lists (D106, D125; WI-0.2).

Run from the repository root:

    python tests/check_test_lists.py                     # Python side (CI job "test")
    python tests/check_test_lists.py --vitest list.json  # Vitest side (CI job "frontend")
    python tests/check_test_lists.py --update [...]      # add new security tests to the inventory
    python tests/check_test_lists.py --base-ref SHA      # also check that commit's inventory (CI)

The Vitest JSON comes from ``pnpm exec vitest list --json=<file>`` in ``frontend/``.

Fails when:
- a security test in ``tests/security_inventory.toml`` is no longer collected as a
  security test (deleted, renamed or relabelled) and no ``tests/retire.toml`` entry
  covers it: a ``[[retire]]`` row (its design is removed) or a ``[[moved]]`` row whose
  ``to`` is collected as a security test now;
- with ``--base-ref``, the same holds for every test that commit's inventory lists, so
  deleting a test together with its inventory line fails too;
- a collected security test is missing from the inventory (``--update`` adds it);
- a test file has no ``tests/triage.toml`` entry, or an entry names a missing file;
- a list or a ``decision`` marker names an unknown decision ID.

Reports, without failing, the decisions in ``tests/decision_ids.toml`` that have a
test layer but no test carrying their marker (``@pytest.mark.decision("D71")`` in
Python, a ``[D71]`` prefix in a Vitest test name).

The Vitest mode uses the standard library only: the frontend job has no pytest.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TRIAGE = REPO / "tests" / "triage.toml"
RETIRE = REPO / "tests" / "retire.toml"
DECISIONS = REPO / "tests" / "decision_ids.toml"
INVENTORY = REPO / "tests" / "security_inventory.toml"

PYTHON_TESTS = "tests"
FRONTEND_TESTS = "frontend/tests"
FRONTEND_SECURITY = "frontend/tests/security/"
CLASSES = frozenset({"keep", "rewrite", "retire"})
NO_TEST = "no test"

# Python IDs nest with "::", Vitest keys with " > " (file > describe > name).
PY_SEP = "::"
VT_SEP = " > "

_DECISION_ID = re.compile(r"^D(\d{1,3})$")
_VITEST_MARKER = re.compile(r"\[D(\d{1,3})\]")
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
_NO_COMMIT = "0" * 40  # GitHub's `before` on the first push of a branch


class ListError(ValueError):
    """A tracked list is malformed."""


def normalise_decision(raw: object) -> str:
    """``D46``, ``D046`` → ``D046``; anything else raises :class:`ListError`."""
    if not isinstance(raw, str):
        raise ListError(f"decision ID must be a string, got {raw!r}")
    match = _DECISION_ID.match(raw.strip())
    if match is None:
        raise ListError(f"malformed decision ID {raw!r} (expected D<number>)")
    return f"D{int(match.group(1)):03d}"


def covered(test_id: str, entries: Iterable[str], sep: str) -> bool:
    """True when ``test_id`` equals an entry or sits below one at a ``sep`` boundary.

    Never a raw string prefix: ``a.py::TestX`` does not cover ``a.py::TestXY``, and
    ``a.test.ts`` does not cover ``a.test.tsx``.
    """
    return any(test_id == entry or test_id.startswith(entry + sep) for entry in entries)


def entry_file(entry: str) -> str:
    """The file part of a retire entry or test ID."""
    return entry.split(PY_SEP, 1)[0].split(VT_SEP, 1)[0]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _load_toml(path: Path) -> dict:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except FileNotFoundError as exc:
        raise ListError(f"{path.relative_to(REPO)} is missing") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ListError(f"{path.relative_to(REPO)} is not valid TOML: {exc}") from exc


def load_decisions(data: dict) -> dict[str, str]:
    table = data.get("decisions")
    if not isinstance(table, dict) or not table:
        raise ListError("decision_ids.toml has no [decisions] table")
    out: dict[str, str] = {}
    for key, layer in table.items():
        did = normalise_decision(key)
        if did != key:
            raise ListError(f"decision_ids.toml key {key!r} must be written {did!r}")
        if not isinstance(layer, str) or not layer.strip():
            raise ListError(f"decision_ids.toml {key}: the test layer must be a non-empty string")
        out[did] = layer.strip()
    return out


@dataclass(frozen=True)
class RetireEntry:
    test: str
    decision: str
    step: str


def load_retire(data: dict, known: set[str]) -> list[RetireEntry]:
    rows = data.get("retire", [])
    if not isinstance(rows, list):
        raise ListError("retire.toml: `retire` must be an array of tables")
    out: list[RetireEntry] = []
    seen: set[str] = set()
    for row in rows:
        test = row.get("test")
        step = row.get("step")
        if not isinstance(test, str) or not test:
            raise ListError(f"retire.toml entry without a `test`: {row!r}")
        if not test.startswith((PYTHON_TESTS + "/", FRONTEND_TESTS + "/")):
            raise ListError(f"retire.toml {test!r}: not under tests/ or frontend/tests/")
        if test in seen:
            raise ListError(f"retire.toml lists {test!r} twice")
        seen.add(test)
        did = normalise_decision(row.get("decision"))
        if did not in known:
            raise ListError(f"retire.toml {test!r}: unknown decision {did}")
        if not isinstance(step, str) or not step:
            raise ListError(f"retire.toml {test!r}: `step` is required")
        out.append(RetireEntry(test, did, step))
    return out


def load_moved(data: dict) -> dict[str, str]:
    """``[[moved]]`` rows of retire.toml: a security test that still exists elsewhere."""
    rows = data.get("moved", [])
    if not isinstance(rows, list):
        raise ListError("retire.toml: `moved` must be an array of tables")
    out: dict[str, str] = {}
    for row in rows:
        src, dst, wi = row.get("from"), row.get("to"), row.get("work_item")
        for value in (src, dst):
            if not isinstance(value, str) or not value.startswith(
                (PYTHON_TESTS + "/", FRONTEND_TESTS + "/")
            ):
                raise ListError(f"retire.toml moved {row!r}: `from` and `to` must name tests")
        if not isinstance(wi, str) or not wi:
            raise ListError(f"retire.toml moved {src!r}: `work_item` is required")
        if src in out or src == dst:
            raise ListError(f"retire.toml moved {src!r}: listed twice or moved onto itself")
        out[src] = dst
    return out


@dataclass(frozen=True)
class TriageEntry:
    path: str
    klass: str
    decisions: tuple[str, ...]


def load_triage(data: dict, known: set[str]) -> dict[str, TriageEntry]:
    files = data.get("files")
    if not isinstance(files, dict) or not files:
        raise ListError("triage.toml has no [files] table")
    out: dict[str, TriageEntry] = {}
    for path, row in files.items():
        klass = row.get("class")
        if klass not in CLASSES:
            raise ListError(f"triage.toml {path}: class must be one of {sorted(CLASSES)}")
        if klass != "keep" and not row.get("step"):
            raise ListError(f"triage.toml {path}: a {klass} entry needs `step`")
        if not isinstance(row.get("reason"), str) or not row["reason"].strip():
            raise ListError(f"triage.toml {path}: `reason` is required")
        decisions = []
        for raw in row.get("decisions", []):
            did = normalise_decision(raw)
            if did not in known:
                raise ListError(f"triage.toml {path}: unknown decision {did}")
            decisions.append(did)
        out[path] = TriageEntry(path, klass, tuple(decisions))
    return out


def parse_inventory(data: dict, name: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for kind in ("python", "vitest"):
        ids = data.get(kind, [])
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise ListError(f"{name}: `{kind}` must be a list of strings")
        out[kind] = ids
    return out


def load_inventory(path: Path) -> dict[str, list[str]]:
    return parse_inventory(_load_toml(path) if path.exists() else {}, path.name)


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 — fixed program, no shell; the SHA is shape-checked
        ["git", *args],  # noqa: S607 — git from PATH, as CI provides it
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


def load_base_inventory(sha: str) -> dict[str, list[str]] | None:
    """The inventory as committed at ``sha``, or ``None`` when there is none to compare.

    ``None`` only for a new branch (all-zero SHA) and for a commit that predates the
    inventory. A commit that cannot be read raises: an unreadable baseline never passes.
    """
    if not _COMMIT_SHA.fullmatch(sha):
        raise ListError("--base-ref must be a full 40-character commit SHA")
    if sha == _NO_COMMIT:
        print("base inventory: new branch, nothing to compare with")
        return None
    if _git("cat-file", "-e", f"{sha}^{{commit}}").returncode != 0:
        # After a force push the old tip is in no branch, so the checkout lacks it.
        _git("fetch", "--no-tags", "--quiet", "origin", sha)
        if _git("cat-file", "-e", f"{sha}^{{commit}}").returncode != 0:
            raise ListError(
                f"base commit {sha} is not available (force push, or a shallow checkout); "
                "compare its tests/security_inventory.toml by hand"
            )
    name = INVENTORY.relative_to(REPO).as_posix()
    listed = _git("ls-tree", "--name-only", sha, "--", name)
    if listed.returncode != 0:
        raise ListError(f"cannot list {name} at base commit {sha}")
    if not listed.stdout.strip():
        print(f"base inventory: {sha} has no {name}, nothing to compare with")
        return None
    shown = _git("show", f"{sha}:{name}")
    if shown.returncode != 0:
        raise ListError(f"cannot read {name} at base commit {sha}")
    try:
        data = tomllib.loads(shown.stdout)
    except tomllib.TOMLDecodeError as exc:
        raise ListError(f"{name} at base commit {sha} is not valid TOML: {exc}") from exc
    return parse_inventory(data, f"{name} at {sha}")


def write_inventory(path: Path, inventory: dict[str, list[str]]) -> None:
    lines = [
        "# Security-test inventory (D106, D125; WI-0.2). Generated; do not edit by hand.",
        "#",
        "# Every security test, by ID: Python test functions with parameters folded",
        "# (`file::Class::test`), and the Vitest tests under frontend/tests/security/",
        "# (`file > describe > name`). tests/check_test_lists.py fails when an ID here is",
        "# no longer collected as a security test and tests/retire.toml does not cover it.",
        "# `python tests/check_test_lists.py --update` (and `--vitest <json> --update`)",
        "# adds new IDs; it never removes one.",
        "",
    ]
    for kind in ("python", "vitest"):
        lines.append(f"{kind} = [")
        lines.extend(
            f"    {json.dumps(i, ensure_ascii=True)}," for i in sorted(set(inventory[kind]))
        )
        lines.append("]")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Checks (pure)
# ---------------------------------------------------------------------------


def moved_to(test_id: str, moved: dict[str, str], sep: str) -> str | None:
    """Where a moved test now lives: ``to`` plus whatever sat below ``from``."""
    for src, dst in moved.items():
        if test_id == src or test_id.startswith(src + sep):
            return dst + test_id[len(src) :]
    return None


def check_inventory(
    collected_security: set[str],
    inventory: Iterable[str],
    retire: Iterable[str],
    sep: str,
    moved: dict[str, str] | None = None,
    base: Iterable[str] = (),
) -> list[str]:
    """``base``: the IDs an earlier commit listed; a line dropped since is still checked."""
    retire = list(retire)
    moved = moved or {}
    inventory = set(inventory)
    errors: list[str] = []
    for tid in sorted((inventory | set(base)) - collected_security):
        if covered(tid, retire, sep):
            continue
        target = moved_to(tid, moved, sep)
        if target is None:
            errors.append(f"security test disappeared without a tests/retire.toml entry: {tid}")
        elif target not in collected_security:
            errors.append(
                f"security test {tid} is listed as moved to {target}, which is not collected "
                "as a security test"
            )
    errors += [
        f"security test missing from tests/security_inventory.toml (run with --update): {tid}"
        for tid in sorted(collected_security - inventory)
    ]
    return errors


def check_triage(
    files_on_disk: set[str],
    triage: dict[str, TriageEntry],
    retire: list[RetireEntry],
    scope: str,
) -> list[str]:
    in_scope = {p for p in triage if p.startswith(scope + "/")}
    errors = [
        f"test file has no tests/triage.toml entry: {p}" for p in sorted(files_on_disk - in_scope)
    ]
    errors += [
        f"tests/triage.toml names a missing file (remove the entry; tests/retire.toml keeps "
        f"the record): {p}"
        for p in sorted(in_scope - files_on_disk)
    ]
    whole_file_retired = {e.test for e in retire if entry_file(e.test) == e.test}
    for path in sorted(in_scope & files_on_disk):
        klass = triage[path].klass
        if klass == "retire" and path not in whole_file_retired:
            errors.append(
                f"{path} is classed retire but tests/retire.toml has no entry for the file"
            )
        if klass != "retire" and path in whole_file_retired:
            errors.append(f"{path} is retired whole in tests/retire.toml but classed {klass}")
    for entry in retire:
        path = entry_file(entry.test)
        if path.startswith(scope + "/") and path not in triage and path in files_on_disk:
            errors.append(f"tests/retire.toml names {entry.test} but its file has no triage entry")
    return errors


def check_markers(markers: dict[str, set[str]], known: set[str]) -> tuple[list[str], set[str]]:
    """Validate raw ``decision`` marker arguments; return errors and the IDs in use."""
    errors: list[str] = []
    used: set[str] = set()
    for tid, raws in sorted(markers.items()):
        if not raws:
            errors.append(f"{tid}: decision marker without an ID")
        for raw in raws:
            try:
                did = normalise_decision(raw)
            except ListError as exc:
                errors.append(f"{tid}: {exc}")
                continue
            if did not in known:
                errors.append(f"{tid}: decision marker names unknown decision {did}")
            used.add(did)
    return errors, used


def untested_decisions(decisions: dict[str, str], used: set[str]) -> list[str]:
    return sorted(did for did, layer in decisions.items() if layer != NO_TEST and did not in used)


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


@dataclass
class Collected:
    security: set[str] = field(default_factory=set)
    markers: dict[str, set[str]] = field(default_factory=dict)


def collect_pytest() -> Collected:
    """Collect every test (no ``-m`` filter: load tests included) through pytest's API."""
    import pytest  # imported here: the Vitest mode runs without pytest

    collected = Collected()

    class _Plugin:
        def pytest_collection_finish(self, session: pytest.Session) -> None:
            for item in session.items:
                tid = item.nodeid.split("[", 1)[0]
                if item.get_closest_marker("security") is not None:
                    collected.security.add(tid)
                raws = [
                    arg for mark in item.iter_markers("decision") for arg in (mark.args or (None,))
                ]
                if raws:
                    found = collected.markers.setdefault(tid, set())
                    found.update(r for r in raws if r is not None)

    args = [
        "--collect-only",
        "-q",
        "-o",
        "addopts=",
        "--strict-markers",
        "--strict-config",
        "-p",
        "no:cacheprovider",
        "--rootdir",
        str(REPO),
        str(REPO / PYTHON_TESTS),
    ]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = pytest.main(args, plugins=[_Plugin()])
    if rc != 0:
        sys.stdout.write(out.getvalue())
        raise ListError(f"pytest collection failed (exit {int(rc)})")
    return collected


def parse_vitest_list(data: object) -> tuple[set[str], set[str], list[str]]:
    """Return (security keys, files, errors) from ``vitest list --json`` output."""
    if not isinstance(data, list):
        raise ListError("the Vitest list must be a JSON array")
    security: set[str] = set()
    files: set[str] = set()
    errors: list[str] = []
    for row in data:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("name"), str)
            or not isinstance(row.get("file"), str)
        ):
            raise ListError(f"unexpected Vitest list entry: {row!r}")
        path = Path(row["file"])
        rel = (path.resolve().relative_to(REPO) if path.is_absolute() else path).as_posix()
        files.add(rel)
        if rel.startswith(FRONTEND_SECURITY):
            key = f"{rel}{VT_SEP}{row['name']}"
            if key in security:
                errors.append(f"duplicate Vitest security test name (IDs must be unique): {key}")
            security.add(key)
    return security, files, errors


def frontend_markers() -> set[str]:
    """``[Dnn]`` prefixes in Vitest test sources (a static scan)."""
    used: set[str] = set()
    for path in (REPO / FRONTEND_TESTS).rglob("*.test.ts*"):
        for num in _VITEST_MARKER.findall(path.read_text(encoding="utf-8")):
            used.add(f"D{int(num):03d}")
    return used


def files_on_disk(scope: str) -> set[str]:
    root = REPO / scope
    if scope == PYTHON_TESTS:
        found = root.rglob("test_*.py")
    else:
        found = (p for p in root.rglob("*.test.ts*") if p.suffix in {".ts", ".tsx"})
    return {p.relative_to(REPO).as_posix() for p in found if "node_modules" not in p.parts}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(
    vitest_json: Path | None, update: bool, inventory_path: Path, base_ref: str | None = None
) -> int:
    decisions = load_decisions(_load_toml(DECISIONS))
    known = set(decisions)
    retire_data = _load_toml(RETIRE)
    retire = load_retire(retire_data, known)
    moved = load_moved(retire_data)
    triage = load_triage(_load_toml(TRIAGE), known)
    inventory = load_inventory(inventory_path)
    retire_ids = [e.test for e in retire]
    base = load_base_inventory(base_ref) if base_ref is not None else None

    errors: list[str] = []
    if vitest_json is None:
        kind, sep, scope = "python", PY_SEP, PYTHON_TESTS
        collected = collect_pytest()
        security = collected.security
        marker_errors, used = check_markers(collected.markers, known)
        errors += marker_errors
        disk = files_on_disk(scope)
    else:
        kind, sep, scope = "vitest", VT_SEP, FRONTEND_TESTS
        security, listed_files, parse_errors = parse_vitest_list(
            json.loads(vitest_json.read_text(encoding="utf-8"))
        )
        errors += parse_errors
        disk = files_on_disk(scope) | listed_files
        used = set()

    errors += check_triage(disk, triage, retire, scope)
    if update:
        inventory[kind] = sorted(set(inventory[kind]) | security)
        write_inventory(inventory_path, inventory)
        print(f"{inventory_path.name}: {kind} now lists {len(inventory[kind])} IDs")
    errors += check_inventory(
        security, inventory[kind], retire_ids, sep, moved, base[kind] if base else ()
    )

    if kind == "python":
        missing = untested_decisions(decisions, used | frontend_markers())
        print(
            f"report: {len(missing)} of {sum(1 for v in decisions.values() if v != NO_TEST)} "
            f"decisions with a test layer have no marked test yet: {', '.join(missing) or 'none'}"
        )

    for err in errors:
        print(f"error: {err}", file=sys.stderr)
    print(
        f"{kind}: {len(security)} security tests, {len(disk)} test files, "
        f"{len(retire)} retire entries, {len(errors)} error(s)"
    )
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--vitest",
        type=Path,
        metavar="JSON",
        help="check the Vitest side from `vitest list --json`",
    )
    parser.add_argument(
        "--update", action="store_true", help="add new security tests to the inventory"
    )
    parser.add_argument(
        "--base-ref",
        metavar="SHA",
        help="also check every test listed in the inventory of this commit",
    )
    parser.add_argument("--inventory", type=Path, default=INVENTORY, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.update and args.base_ref is not None:
        parser.error("--update and --base-ref exclude each other")
    try:
        return run(args.vitest, args.update, args.inventory, args.base_ref)
    except ListError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
