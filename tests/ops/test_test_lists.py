"""The tracked test lists and their check (D106, D125; WI-0.2).

``tests/check_test_lists.py`` fails CI when a security-marked test disappears
without a retire-list entry. These tests prove the check's logic on synthetic
inputs (including the negative cases), that the tracked lists are well formed,
and, end to end, that the script exits non-zero on a deleted security test.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "tests" / "check_test_lists.py"

pytestmark = [pytest.mark.security, pytest.mark.decision("D106", "D125")]


def _load_checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_test_lists", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ctl = _load_checker()


def _toml(name: str) -> dict:
    with (_REPO / "tests" / name).open("rb") as fh:
        return tomllib.load(fh)


# ---------------------------------------------------------------------------
# Pure logic
# ---------------------------------------------------------------------------


class TestDecisionIds:
    @pytest.mark.parametrize("raw", ["D46", "D046", " D46 "])
    def test_short_and_padded_forms_are_one_id(self, raw: str) -> None:
        assert ctl.normalise_decision(raw) == "D046"

    @pytest.mark.parametrize("raw", ["46", "D", "D1234", "d46", "D4a", 46, None])
    def test_malformed_ids_are_refused(self, raw: object) -> None:
        with pytest.raises(ctl.ListError):
            ctl.normalise_decision(raw)


class TestCoverage:
    def test_exact_file_class_and_test_entries_cover(self) -> None:
        tid = "tests/a/test_x.py::TestX::test_y"
        for entry in ("tests/a/test_x.py", "tests/a/test_x.py::TestX", tid):
            assert ctl.covered(tid, [entry], ctl.PY_SEP)

    def test_a_raw_string_prefix_never_covers(self) -> None:
        assert not ctl.covered(
            "tests/a/test_x.py::TestXY::test_y", ["tests/a/test_x.py::TestX"], ctl.PY_SEP
        )
        assert not ctl.covered(
            "tests/a/test_x.py::TestX::test_yz", ["tests/a/test_x.py::TestX::test_y"], ctl.PY_SEP
        )
        assert not ctl.covered("tests/a/test_xy.py::test_z", ["tests/a/test_x"], ctl.PY_SEP)

    def test_vitest_file_entry_does_not_cover_a_tsx_sibling(self) -> None:
        sep = ctl.VT_SEP
        assert ctl.covered(
            "frontend/tests/security/a.test.ts > A > b", ["frontend/tests/security/a.test.ts"], sep
        )
        assert not ctl.covered(
            "frontend/tests/security/a.test.tsx > A > b", ["frontend/tests/security/a.test.ts"], sep
        )


class TestInventoryCheck:
    INV = ("tests/t/test_a.py::test_one", "tests/t/test_a.py::TestK::test_two")

    def test_unchanged_collection_passes(self) -> None:
        assert ctl.check_inventory(set(self.INV), self.INV, [], ctl.PY_SEP) == []

    def test_deleted_security_test_without_entry_fails(self) -> None:
        errors = ctl.check_inventory({self.INV[1]}, self.INV, [], ctl.PY_SEP)
        assert len(errors) == 1 and "disappeared" in errors[0] and self.INV[0] in errors[0]

    def test_deleted_security_test_with_entry_passes(self) -> None:
        assert ctl.check_inventory({self.INV[1]}, self.INV, [self.INV[0]], ctl.PY_SEP) == []
        assert ctl.check_inventory(set(), self.INV, ["tests/t/test_a.py"], ctl.PY_SEP) == []

    def test_relabelled_security_test_fails(self) -> None:
        # Dropping the `security` marker removes the ID from the security set,
        # exactly as a deletion does.
        errors = ctl.check_inventory({self.INV[0]}, self.INV, [], ctl.PY_SEP)
        assert errors and self.INV[1] in errors[0]

    def test_new_security_test_must_be_inventoried(self) -> None:
        errors = ctl.check_inventory(
            {*self.INV, "tests/t/test_a.py::test_new"}, self.INV, [], ctl.PY_SEP
        )
        assert len(errors) == 1 and "--update" in errors[0]


class TestBaseInventory:
    """A test deleted together with its inventory line is caught by the base commit's list."""

    KEPT = "tests/t/test_a.py::test_one"
    GONE = "tests/t/test_a.py::TestK::test_two"

    def _check(
        self,
        *,
        collected: set[str] | None = None,
        retire: tuple[str, ...] = (),
        moved: dict[str, str] | None = None,
    ) -> list[str]:
        return ctl.check_inventory(
            collected or {self.KEPT},
            {self.KEPT},
            retire,
            ctl.PY_SEP,
            moved,
            base=(self.KEPT, self.GONE),
        )

    def test_test_and_line_deleted_together_fails(self) -> None:
        # Without the base the same input passes: the gap this closes.
        assert ctl.check_inventory({self.KEPT}, {self.KEPT}, [], ctl.PY_SEP) == []
        errors = self._check()
        assert len(errors) == 1 and "disappeared" in errors[0] and self.GONE in errors[0]

    def test_a_retire_entry_covers_the_dropped_line(self) -> None:
        assert self._check(retire=(self.GONE,)) == []

    def test_a_moved_row_must_still_point_at_a_collected_test(self) -> None:
        errors = self._check(moved={self.GONE: "tests/t/test_b.py::test_two"})
        assert len(errors) == 1 and "not collected as a security test" in errors[0]

    def test_a_dropped_line_whose_test_still_exists_fails(self) -> None:
        errors = self._check(collected={self.KEPT, self.GONE})
        assert len(errors) == 1 and "--update" in errors[0] and self.GONE in errors[0]


class TestBaseInventoryFromGit:
    @pytest.fixture
    def repo(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        # Ignore the caller's git environment, configuration and hooks.
        for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
        monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
        monkeypatch.setattr(ctl, "REPO", tmp_path)
        monkeypatch.setattr(ctl, "INVENTORY", tmp_path / "tests" / "security_inventory.toml")
        assert ctl._git("init", "--quiet").returncode == 0
        return tmp_path

    @staticmethod
    def _commit() -> str:
        assert ctl._git("add", "-A").returncode == 0
        identity = ("-c", "user.name=test", "-c", "user.email=test@example.invalid")
        done = ctl._git(*identity, "commit", "--quiet", "--allow-empty", "-m", "x")
        assert done.returncode == 0, done.stderr
        return ctl._git("rev-parse", "HEAD").stdout.strip()

    def test_reads_the_committed_inventory_not_the_working_tree(self, repo: Path) -> None:
        (repo / "tests").mkdir()
        ctl.write_inventory(ctl.INVENTORY, {"python": ["tests/a.py::test_x"], "vitest": []})
        sha = self._commit()
        ctl.write_inventory(ctl.INVENTORY, {"python": [], "vitest": []})
        assert ctl.load_base_inventory(sha) == {"python": ["tests/a.py::test_x"], "vitest": []}

    def test_a_commit_before_the_inventory_has_nothing_to_compare(self, repo: Path) -> None:
        assert ctl.load_base_inventory(self._commit()) is None

    def test_a_new_branch_has_nothing_to_compare(self, repo: Path) -> None:
        assert ctl.load_base_inventory("0" * 40) is None

    def test_an_unavailable_commit_fails_closed(self, repo: Path) -> None:
        with pytest.raises(ctl.ListError, match="not available"):
            ctl.load_base_inventory("1" * 40)

    def test_a_malformed_base_inventory_fails_closed(self, repo: Path) -> None:
        (repo / "tests").mkdir()
        ctl.INVENTORY.write_text("python = [", encoding="utf-8")
        with pytest.raises(ctl.ListError, match="not valid TOML"):
            ctl.load_base_inventory(self._commit())

    @pytest.mark.parametrize("raw", ["", "HEAD", "--output=x", "a" * 39, "a" * 40 + "\n"])
    def test_anything_but_a_full_sha_is_refused(self, raw: str) -> None:
        with pytest.raises(ctl.ListError, match="40-character"):
            ctl.load_base_inventory(raw)

    def test_update_and_base_ref_exclude_each_other(self) -> None:
        with pytest.raises(SystemExit) as caught:
            ctl.main(["--update", "--base-ref", "0" * 40])
        assert caught.value.code == 2


class TestMovedSecurityTests:
    OLD = "tests/api/test_a.py::TestK"
    NEW = "tests/core/test_b.py::TestK"
    INV = ("tests/api/test_a.py::TestK::test_one", "tests/api/test_a.py::TestK::test_two")

    def test_a_valid_move_passes(self) -> None:
        collected = {f"{self.NEW}::test_one", f"{self.NEW}::test_two"}
        moved = {self.OLD: self.NEW}
        assert ctl.check_inventory(collected, self.INV, [], ctl.PY_SEP, moved) == [
            f"security test missing from tests/security_inventory.toml (run with --update): {t}"
            for t in sorted(collected)
        ]
        assert ctl.check_inventory(collected, [*self.INV, *collected], [], ctl.PY_SEP, moved) == []

    def test_a_move_whose_target_is_not_collected_fails(self) -> None:
        errors = ctl.check_inventory(set(), self.INV, [], ctl.PY_SEP, {self.OLD: self.NEW})
        assert len(errors) == 2 and all("not collected as a security test" in e for e in errors)

    def test_a_move_whose_target_lost_its_security_marker_fails(self) -> None:
        # Only `test_one` is still security-marked at its new home.
        collected = {f"{self.NEW}::test_one"}
        errors = ctl.check_inventory(
            collected, [*self.INV, *collected], [], ctl.PY_SEP, {self.OLD: self.NEW}
        )
        assert errors == [
            f"security test {self.OLD}::test_two is listed as moved to {self.NEW}::test_two, "
            "which is not collected as a security test"
        ]

    def test_a_move_matches_at_a_boundary_only(self) -> None:
        assert (
            ctl.moved_to("tests/api/test_a.py::TestKX::t", {self.OLD: self.NEW}, ctl.PY_SEP) is None
        )

    def test_moved_rows_are_validated(self) -> None:
        with pytest.raises(ctl.ListError):
            ctl.load_moved({"moved": [{"from": self.OLD, "to": self.NEW}]})  # no work_item
        with pytest.raises(ctl.ListError):
            ctl.load_moved({"moved": [{"from": "x", "to": self.NEW, "work_item": "WI-2.9"}]})
        assert ctl.load_moved(
            {"moved": [{"from": self.OLD, "to": self.NEW, "work_item": "WI-2.9"}]}
        ) == {self.OLD: self.NEW}


class TestTriageCheck:
    def _triage(self, **classes: str) -> dict:
        return {p: ctl.TriageEntry(p, c, ()) for p, c in classes.items()}

    def test_every_file_needs_an_entry(self) -> None:
        errors = ctl.check_triage(
            {"tests/test_a.py", "tests/test_b.py"},
            self._triage(**{"tests/test_a.py": "keep"}),
            [],
            "tests",
        )
        assert errors == ["test file has no tests/triage.toml entry: tests/test_b.py"]

    def test_entry_for_a_missing_file_fails(self) -> None:
        errors = ctl.check_triage(set(), self._triage(**{"tests/test_a.py": "keep"}), [], "tests")
        assert len(errors) == 1 and "missing file" in errors[0]

    def test_retire_class_and_retire_list_agree(self) -> None:
        entry = ctl.RetireEntry("tests/test_a.py", "D126", "1")
        assert (
            ctl.check_triage(
                {"tests/test_a.py"}, self._triage(**{"tests/test_a.py": "retire"}), [entry], "tests"
            )
            == []
        )
        assert ctl.check_triage(
            {"tests/test_a.py"}, self._triage(**{"tests/test_a.py": "retire"}), [], "tests"
        )
        assert ctl.check_triage(
            {"tests/test_a.py"}, self._triage(**{"tests/test_a.py": "rewrite"}), [entry], "tests"
        )

    def test_partial_retirement_keeps_the_file_classed_rewrite(self) -> None:
        entry = ctl.RetireEntry("tests/test_a.py::TestOld", "D126", "1")
        assert (
            ctl.check_triage(
                {"tests/test_a.py"},
                self._triage(**{"tests/test_a.py": "rewrite"}),
                [entry],
                "tests",
            )
            == []
        )


class TestMarkerCheck:
    def test_known_ids_pass_in_either_form(self) -> None:
        errors, used = ctl.check_markers(
            {"t::a": {"D46"}, "t::b": {"D046", "D106"}}, {"D046", "D106"}
        )
        assert errors == [] and used == {"D046", "D106"}

    def test_unknown_malformed_and_empty_markers_fail(self) -> None:
        errors, _ = ctl.check_markers({"t::a": {"D999"}, "t::b": {"46"}, "t::c": set()}, {"D046"})
        assert len(errors) == 3

    def test_report_skips_decisions_with_no_test_layer(self) -> None:
        assert ctl.untested_decisions(
            {"D041": "no test", "D046": "pipeline", "D106": "pipeline"}, {"D106"}
        ) == ["D046"]


# ---------------------------------------------------------------------------
# The tracked lists themselves
# ---------------------------------------------------------------------------


class TestTrackedLists:
    def test_decision_list_has_every_decision_and_only_ids_and_layers(self) -> None:
        decisions = ctl.load_decisions(_toml("decision_ids.toml"))
        assert len(decisions) == 130
        assert set(_toml("decision_ids.toml")) == {"decisions"}

    def test_lists_load_and_every_test_file_is_triaged(self) -> None:
        known = set(ctl.load_decisions(_toml("decision_ids.toml")))
        retire = ctl.load_retire(_toml("retire.toml"), known)
        triage = ctl.load_triage(_toml("triage.toml"), known)
        for scope in (ctl.PYTHON_TESTS, ctl.FRONTEND_TESTS):
            assert ctl.check_triage(ctl.files_on_disk(scope), triage, retire, scope) == []

    def test_rule_a_locks_are_rewritten_at_step_2(self) -> None:
        # D28: today's rule-A locks are rewritten around roles at step 2, not retired.
        entry = _toml("triage.toml")["files"]["tests/api/test_security_route_inventory.py"]
        assert entry["class"] == "rewrite"
        assert "2" in [s.strip() for s in entry["step"].split(",")]
        retired = [r["test"] for r in _toml("retire.toml")["retire"]]
        assert not any(t.startswith("tests/api/test_security_route_inventory.py") for t in retired)

    def test_inventory_round_trips_through_the_writer(self, tmp_path: Path) -> None:
        inventory = ctl.load_inventory(ctl.INVENTORY)
        assert inventory["python"] and inventory["vitest"]
        copy = tmp_path / "inventory.toml"
        ctl.write_inventory(copy, inventory)
        assert ctl.load_inventory(copy) == {k: sorted(set(v)) for k, v in inventory.items()}


# ---------------------------------------------------------------------------
# End to end: the script exits non-zero on a deleted security test
# ---------------------------------------------------------------------------


def _vitest_rows(keys: list[str]) -> list[dict[str, str]]:
    rows = []
    for key in keys:
        file, _, name = key.partition(ctl.VT_SEP)
        rows.append({"name": name, "file": str(_REPO / file)})
    return rows


class TestScriptEndToEnd:
    def test_vitest_side_fails_on_a_deleted_security_test(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        keys = ctl.load_inventory(ctl.INVENTORY)["vitest"]
        kept = [k for k in keys if not k.startswith("frontend/tests/security/csp.test.ts > ")]
        assert len(kept) < len(keys)
        listing = tmp_path / "vitest.json"
        listing.write_text(json.dumps(_vitest_rows(kept)), encoding="utf-8")
        assert ctl.main(["--vitest", str(listing)]) == 1
        assert (
            "disappeared without a tests/retire.toml entry: frontend/tests/security/csp.test.ts"
            in capsys.readouterr().err
        )

    def test_vitest_side_passes_when_a_retired_file_is_deleted(self, tmp_path: Path) -> None:
        keys = ctl.load_inventory(ctl.INVENTORY)["vitest"]
        kept = [
            k for k in keys if not k.startswith("frontend/tests/security/welcome-gate.test.tsx > ")
        ]
        assert len(kept) < len(keys)
        listing = tmp_path / "vitest.json"
        listing.write_text(json.dumps(_vitest_rows(kept)), encoding="utf-8")
        # The file is still on disk, so its triage entry stays valid; only the
        # inventory side is exercised here.
        assert ctl.main(["--vitest", str(listing)]) == 0

    def test_vitest_side_fails_when_the_inventory_line_is_deleted_too(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inventory = ctl.load_inventory(ctl.INVENTORY)
        kept = [
            k
            for k in inventory["vitest"]
            if not k.startswith("frontend/tests/security/csp.test.ts > ")
        ]
        listing = tmp_path / "vitest.json"
        listing.write_text(json.dumps(_vitest_rows(kept)), encoding="utf-8")
        trimmed = tmp_path / "inventory.toml"
        ctl.write_inventory(trimmed, {**inventory, "vitest": kept})
        argv = ["--vitest", str(listing), "--inventory", str(trimmed)]
        assert ctl.main(argv) == 0  # the gap, without a base
        monkeypatch.setattr(ctl, "load_base_inventory", lambda sha: inventory)
        assert ctl.main([*argv, "--base-ref", "a" * 40]) == 1
        assert "disappeared" in capsys.readouterr().err

    def test_python_side_fails_on_a_deleted_security_test(self, tmp_path: Path) -> None:
        inventory = ctl.load_inventory(ctl.INVENTORY)
        fake = "tests/ops/test_deployment_artifacts.py::test_a_deleted_security_lock"
        inventory["python"] = [*inventory["python"], fake]
        copy = tmp_path / "inventory.toml"
        ctl.write_inventory(copy, inventory)
        proc = subprocess.run(  # noqa: S603 — fixed argv (this interpreter), no shell
            [sys.executable, str(_SCRIPT), "--inventory", str(copy)],
            cwd=_REPO,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert proc.returncode == 1, proc.stdout + proc.stderr
        assert f"disappeared without a tests/retire.toml entry: {fake}" in proc.stderr
