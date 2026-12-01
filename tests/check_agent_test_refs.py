"""Check that every test named in docs/AGENT.md exists (D106; WI-0.2).

Local only: ``docs/`` is a private repository, git-ignored here, so CI cannot run
this. Listed in ``docs/AGENT.md`` "Validation before finishing a work item".

    python tests/check_agent_test_refs.py [docs/AGENT.md ...]

It resolves every backticked reference that names a test:
- a path under ``tests/`` or ``frontend/tests/`` (file or directory), optionally
  followed by ``::Name`` parts (``tests/conftest.py::_restore_settings_singleton``);
- a test-file basename, optionally with ``::Name`` parts
  (``test_metadata.py::TestConnectionPragmas``);
- a bare test class or function (``TestBaselineInvariant``, ``test_x``).

Exits 1 and lists each reference it cannot find.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DOCS = [REPO / "docs" / "AGENT.md"]
TEST_ROOTS = [REPO / "tests", REPO / "frontend" / "tests"]

_BACKTICK = re.compile(r"`([^`\n]+)`")
_BARE_NAME = re.compile(r"^(Test[A-Z]\w*|test_\w+)$")
_TEST_BASENAME = re.compile(r"^(test_\w+\.py|[\w.-]+\.test\.tsx?)$")
_DEF = "(?:class|def|async def)"


def _test_files() -> list[Path]:
    files: list[Path] = []
    for root in TEST_ROOTS:
        files += [
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix in {".py", ".ts", ".tsx"} and "node_modules" not in p.parts
        ]
    return files


def _defines(path: Path, name: str) -> bool:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        return re.search(rf"^\s*{_DEF}\s+{re.escape(name)}\b", text, re.MULTILINE) is not None
    return name in text


def _imports(path: Path, name: str) -> bool:
    text = path.read_text(encoding="utf-8")
    return (
        re.search(rf"^\s*from\s+\S+\s+import\s+.*\b{re.escape(name)}\b", text, re.MULTILINE)
        is not None
    )


def _resolve_parts(path: Path, parts: list[str]) -> bool:
    return all(_defines(path, part) for part in parts)


def resolve(ref: str, files: list[Path]) -> bool | None:
    """True/False when ``ref`` names a test; ``None`` when it is not a test reference."""
    head, *parts = ref.split("::")
    if head.startswith(("tests/", "frontend/tests/")) or head in {"tests", "frontend/tests"}:
        target = REPO / head.split("*", 1)[0].rstrip("/")  # a glob names its directory
        if not target.exists():
            return False
        return _resolve_parts(target, parts) if parts and target.is_file() else True
    if _TEST_BASENAME.match(head):
        matches = [p for p in files if p.name == head]
        return any(_resolve_parts(p, parts) for p in matches)
    if not parts and _BARE_NAME.match(head):
        # A bare name a test imports (FastAPI's `TestClient`) is not a test reference.
        if any(p.suffix == ".py" and _imports(p, head) for p in files):
            return None
        return any(p.suffix == ".py" and _defines(p, head) for p in files)
    return None


def main(argv: list[str]) -> int:
    docs = [Path(a) for a in argv] or DEFAULT_DOCS
    files = _test_files()
    missing: list[str] = []
    checked = 0
    for doc in docs:
        for lineno, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), start=1):
            for ref in _BACKTICK.findall(line):
                result = resolve(ref.strip(), files)
                if result is None:
                    continue
                checked += 1
                if not result:
                    missing.append(f"{doc.name}:{lineno}: `{ref}`")
    for item in missing:
        print(f"missing: {item}", file=sys.stderr)
    print(f"{checked} test references checked, {len(missing)} missing")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
