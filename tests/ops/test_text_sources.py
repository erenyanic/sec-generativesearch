"""No tracked text source holds a NUL byte (D38; WI-0.10).

Git and grep call a file with a NUL byte binary: its diff reads "Binary files
differ" and a search skips it, so a change to it passes review unseen. Source code
that needs the character writes the escape (``\\u0000``), never the byte.

The check reads the bytes of every tracked file. It never asks git or grep which
files are text, because a NUL byte is what makes them answer "binary". A genuine
binary file (an icon, a font) needs its path in ``_BINARY_FILES``.
"""

from __future__ import annotations

import subprocess
from collections.abc import Collection
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Tracked files that are binary by nature, by exact path. None today.
_BINARY_FILES: frozenset[str] = frozenset()

pytestmark = [pytest.mark.security, pytest.mark.decision("D38")]


@pytest.fixture(autouse=True)
def _git_finds_the_repository_from_the_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    # Under a git hook these name the real repository, and a fixture's ``git add``
    # would write to its index.
    for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(var, raising=False)


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(  # noqa: S603 — fixed program, no shell
        ["git", *args],  # noqa: S607 — git from PATH, as CI provides it
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout


def tracked_files(root: Path) -> list[str]:
    """Return every path git tracks under ``root``; raises when git cannot answer."""
    return [name.decode() for name in _git(root, "ls-files", "-z").split(b"\0") if name]


def nul_errors(root: Path, binary_files: Collection[str] = _BINARY_FILES) -> list[str]:
    """Return one message per NUL byte in a tracked text file; empty when clean."""
    errors: list[str] = []
    for name in tracked_files(root):
        path = root / name
        # A symlink's target is checked under its own name. A file deleted but not yet
        # staged has no bytes to read; a CI checkout holds every tracked file.
        if name in binary_files or path.is_symlink() or not path.exists():
            continue
        for number, line in enumerate(path.read_bytes().split(b"\n"), start=1):
            errors.extend([f"{name}:{number}: NUL byte"] * line.count(b"\0"))
    return errors


def _repo_with(root: Path, files: dict[str, bytes]) -> Path:
    _git(root, "init", "--quiet")
    for name, content in files.items():
        (root / name).write_bytes(content)
    _git(root, "add", "--force", "--", *files)
    return root


# ---------------------------------------------------------------------------
# The real tree
# ---------------------------------------------------------------------------


def test_no_tracked_text_source_holds_a_nul_byte() -> None:
    assert nul_errors(_REPO_ROOT) == []


def test_the_check_reads_the_real_sources() -> None:
    tracked = set(tracked_files(_REPO_ROOT))
    assert "frontend/src/components/edgar-identity-card.tsx" in tracked
    assert "src/sec_generative_search/config/settings.py" in tracked
    assert tracked >= _BINARY_FILES, "a path in _BINARY_FILES is no longer tracked"


# ---------------------------------------------------------------------------
# Fixture repositories: the same check must refuse a NUL byte
# ---------------------------------------------------------------------------


def test_a_nul_byte_in_a_text_file_is_refused_with_its_place(tmp_path: Path) -> None:
    root = _repo_with(
        tmp_path, {"clean.py": b"x = 1\n", "card.tsx": b"// one\nconst k = `a\0b`;\n"}
    )
    assert nul_errors(root) == ["card.tsx:2: NUL byte"]


def test_a_text_file_git_calls_binary_is_still_refused(tmp_path: Path) -> None:
    # UTF-16 text holds NUL bytes, and the attribute tells git to treat it as binary.
    root = _repo_with(
        tmp_path, {".gitattributes": b"*.md binary\n", "notes.md": "hi".encode("utf-16-le")}
    )
    assert nul_errors(root) == ["notes.md:1: NUL byte"] * 2


def test_the_written_escape_is_accepted(tmp_path: Path) -> None:
    root = _repo_with(tmp_path, {"card.tsx": b"const k = `a\\u0000b`;\n"})
    assert nul_errors(root) == []


def test_only_the_listed_binary_path_is_exempt(tmp_path: Path) -> None:
    root = _repo_with(tmp_path, {"icon.png": b"\x89PNG\0", "other.png": b"\x89PNG\0"})
    assert nul_errors(root, binary_files={"icon.png"}) == ["other.png:1: NUL byte"]


def test_outside_a_git_work_tree_the_check_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(subprocess.CalledProcessError):
        nul_errors(tmp_path)
