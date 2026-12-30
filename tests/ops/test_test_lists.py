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


class TestHistoryInventory:
    """A test deleted together with its inventory line is caught by the inventory's history."""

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
            history=(self.KEPT, self.GONE),
        )

    def test_test_and_line_deleted_together_fails(self) -> None:
        # Against the current inventory alone the same input passes: the gap this closes.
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


class TestHistoryFromGit:
    """``load_history_inventory`` on temporary repositories with real commits."""

    @pytest.fixture
    def repo(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        # Ignore the caller's git environment, configuration and hooks.
        for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
        monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
        work = tmp_path / "repo"
        (work / "tests").mkdir(parents=True)
        self._point_at(monkeypatch, work)
        assert ctl._git("init", "--quiet").returncode == 0
        return work

    @staticmethod
    def _point_at(monkeypatch: pytest.MonkeyPatch, work: Path) -> None:
        monkeypatch.setattr(ctl, "REPO", work)
        monkeypatch.setattr(ctl, "INVENTORY", work / "tests" / "security_inventory.toml")

    @staticmethod
    def _git_ok(*args: str) -> str:
        done = ctl._git(*args)
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def _commit(self, python: list[str] | None = None, vitest: list[str] | None = None) -> str:
        """Commit the inventory with these IDs (``None``: leave the file as it is)."""
        if python is not None or vitest is not None:
            ctl.write_inventory(ctl.INVENTORY, {"python": python or [], "vitest": vitest or []})
        self._git_ok("add", "-A")
        identity = ("-c", "user.name=test", "-c", "user.email=test@example.invalid")
        self._git_ok(*identity, "commit", "--quiet", "--allow-empty", "-m", "x")
        return self._git_ok("rev-parse", "HEAD")

    def test_reads_the_committed_inventory_not_the_working_tree(self, repo: Path) -> None:
        self._commit(["tests/a.py::test_x"])
        ctl.write_inventory(ctl.INVENTORY, {"python": ["tests/a.py::test_y"], "vitest": []})
        assert ctl.load_history_inventory() == {"python": {"tests/a.py::test_x"}, "vitest": set()}

    def test_a_commit_before_the_inventory_has_nothing_to_compare(self, repo: Path) -> None:
        self._commit()
        assert ctl.load_history_inventory() == {"python": set(), "vitest": set()}

    def test_a_malformed_base_inventory_fails_closed(self, repo: Path) -> None:
        # A historical version that does not parse is an error naming its commit.
        ctl.INVENTORY.write_text("python = [", encoding="utf-8")
        bad = self._commit()
        self._commit(["tests/a.py::test_x"])
        with pytest.raises(ctl.ListError, match=f"at commit {bad} is not valid TOML"):
            ctl.load_history_inventory()

    @pytest.mark.parametrize("kind", ["python", "vitest"])
    def test_deleted_together_then_an_empty_commit_fails(self, repo: Path, kind: str) -> None:
        sep = ctl.PY_SEP if kind == "python" else ctl.VT_SEP
        kept, gone = f"tests/a{sep}keep", f"tests/a{sep}gone"
        self._commit(**{kind: [kept, gone]})
        self._commit(**{kind: [kept]})  # the test and its line go in one commit
        self._commit()  # and a later commit, as a second push would add
        history = ctl.load_history_inventory()[kind]
        assert ctl.check_inventory({kept}, {kept}, [], sep, history=history) == [
            f"security test disappeared without a tests/retire.toml entry: {gone}"
        ]
        assert ctl.check_inventory({kept}, {kept}, [gone], sep, history=history) == []

    def test_a_line_listed_only_in_an_earlier_version_counts(self, repo: Path) -> None:
        self._commit(["tests/a.py::test_old"])
        self._commit(["tests/a.py::test_new"])
        self._commit(["tests/a.py::test_newer"])
        assert ctl.load_history_inventory()["python"] == {
            "tests/a.py::test_old",
            "tests/a.py::test_new",
            "tests/a.py::test_newer",
        }

    def test_a_version_that_lived_only_on_a_merged_branch_counts(self, repo: Path) -> None:
        self._commit(["tests/a.py::test_base"])
        trunk = self._git_ok("rev-parse", "--abbrev-ref", "HEAD")
        self._git_ok("checkout", "--quiet", "-b", "side")
        self._commit(["tests/a.py::test_base", "tests/a.py::test_side"])
        self._commit(["tests/a.py::test_base"])  # gone again before the merge
        self._git_ok("checkout", "--quiet", trunk)
        identity = ("-c", "user.name=test", "-c", "user.email=test@example.invalid")
        self._git_ok(*identity, "merge", "--quiet", "--no-ff", "-m", "merge", "side")
        # The merge's tree equals the trunk's, so a simplified history would skip the side
        # branch; `--full-history` keeps it.
        assert "tests/a.py::test_side" in ctl.load_history_inventory()["python"]

    def test_a_deletion_arriving_through_a_merge_still_counts(self, repo: Path) -> None:
        self._commit(["tests/a.py::test_keep", "tests/a.py::test_gone"])
        trunk = self._git_ok("rev-parse", "--abbrev-ref", "HEAD")
        self._git_ok("checkout", "--quiet", "-b", "side")
        self._commit(["tests/a.py::test_keep"])
        self._git_ok("checkout", "--quiet", trunk)
        identity = ("-c", "user.name=test", "-c", "user.email=test@example.invalid")
        self._git_ok(*identity, "merge", "--quiet", "--no-ff", "-m", "merge", "side")
        assert "tests/a.py::test_gone" in ctl.load_history_inventory()["python"]

    def test_a_commit_that_deleted_the_file_loses_nothing(self, repo: Path) -> None:
        self._commit(["tests/a.py::test_x"])
        ctl.INVENTORY.unlink()
        self._commit()
        assert ctl.load_history_inventory()["python"] == {"tests/a.py::test_x"}

    def test_a_shallow_clone_is_refused(
        self, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._commit(["tests/a.py::test_x"])
        self._commit(["tests/a.py::test_y"])
        clone = tmp_path / "shallow"
        self._git_ok("clone", "--quiet", "--depth", "1", repo.as_uri(), str(clone))
        self._point_at(monkeypatch, clone)
        with pytest.raises(ctl.ListError, match="shallow clone"):
            ctl.load_history_inventory()

    def test_outside_a_git_work_tree_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
        self._point_at(monkeypatch, tmp_path)
        with pytest.raises(ctl.ListError, match="not a git work tree"):
            ctl.load_history_inventory()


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

    def test_a_playwright_spec_needs_triage_and_its_marker_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # WI-0.11: Vitest collects *.test.ts(x) only, so the list check finds specs itself.
        spec = tmp_path / "frontend" / "tests" / "e2e" / "smoke.spec.ts"
        spec.parent.mkdir(parents=True)
        spec.write_text('test("[D34] opens the app", async () => {});', encoding="utf-8")
        monkeypatch.setattr(ctl, "REPO", tmp_path)
        assert ctl.files_on_disk(ctl.FRONTEND_TESTS) == {"frontend/tests/e2e/smoke.spec.ts"}
        assert ctl.frontend_markers() == {"D034"}

    def test_rule_a_locks_were_rewritten_and_not_retired(self) -> None:
        # D28: WI-2.3 rewrote the rule-A locks around roles; from now on they stay.
        entry = _toml("triage.toml")["files"]["tests/api/test_security_route_inventory.py"]
        assert entry["class"] == "keep"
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


def _vitest_keys_on_disk() -> list[str]:
    """The inventory without the tests of files that a work item has deleted."""
    keys = ctl.load_inventory(ctl.INVENTORY)["vitest"]
    return [k for k in keys if (_REPO / k.partition(ctl.VT_SEP)[0]).is_file()]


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
        gone = "frontend/tests/security/welcome-gate.test.tsx"  # retired and deleted at WI-2.9
        assert any(k.startswith(f"{gone} > ") for k in ctl.load_inventory(ctl.INVENTORY)["vitest"])
        kept = _vitest_keys_on_disk()
        assert not any(k.startswith(gone) for k in kept)
        listing = tmp_path / "vitest.json"
        listing.write_text(json.dumps(_vitest_rows(kept)), encoding="utf-8")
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
            for k in _vitest_keys_on_disk()
            if not k.startswith("frontend/tests/security/csp.test.ts > ")
        ]
        listing = tmp_path / "vitest.json"
        listing.write_text(json.dumps(_vitest_rows(kept)), encoding="utf-8")
        trimmed = tmp_path / "inventory.toml"
        trimmed_ids = {**inventory, "vitest": kept}
        ctl.write_inventory(trimmed, trimmed_ids)
        argv = ["--vitest", str(listing), "--inventory", str(trimmed)]
        # Against the current inventory alone this passes: the gap the history closes.
        monkeypatch.setattr(
            ctl, "load_history_inventory", lambda: {k: set(v) for k, v in trimmed_ids.items()}
        )
        assert ctl.main(argv) == 0
        monkeypatch.setattr(
            ctl, "load_history_inventory", lambda: {k: set(v) for k, v in inventory.items()}
        )
        assert ctl.main(argv) == 1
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
