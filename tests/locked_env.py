"""Development and CI on the image lock's versions (D46; WI-0.3).

    python tests/locked_env.py filter  # print the image lock without the named exceptions
    python tests/locked_env.py check   # compare the installed packages with the locks

``deploy/requirements.txt`` is the API image's lock and ``deploy/requirements-dev.txt``
adds the test and lint tools. ``check`` fails when an installed package differs from its
pin, is missing, or is in neither lock. Standard library only: it runs before the install.

Two packages differ from the image on purpose:
- torch is outside the lock. The image and CI use the version ``deploy/Dockerfile.api``
  pins; CI takes the CPU build of it.
- pysqlcipher3 is not installed (owner, 2026-12-02): security tests for the fallback
  without the driver need it absent. WI-1.5 removes the driver and this exception.
"""

from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
IMAGE_LOCK = REPO / "deploy" / "requirements.txt"
DEV_LOCK = REPO / "deploy" / "requirements-dev.txt"
DOCKERFILE = REPO / "deploy" / "Dockerfile.api"

NOT_INSTALLED = frozenset({"pysqlcipher3"})
# The installer itself and the project under test are in no lock.
NOT_LOCKED = frozenset({"pip", "sec-generative-search"})
# GitHub's runner interpreter may carry these. Ignored only while no lock pins them.
BOOTSTRAP = frozenset({"setuptools", "wheel"})

_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+)", re.MULTILINE)
_TORCH_PIN = re.compile(r'pip install "torch==([0-9.]+)"')


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(lock: str) -> dict[str, str]:
    return {canonical(name): version for name, version in _PIN.findall(lock)}


def filter_lock(lock: str) -> str:
    """The lock without :data:`NOT_INSTALLED`, hashes and everything else untouched."""
    stale = NOT_INSTALLED - pins(lock).keys()
    if stale:
        raise ValueError(f"not in the image lock any more, drop the exception: {sorted(stale)}")
    blocks = re.split(r"^(?=[A-Za-z0-9])", lock, flags=re.MULTILINE)
    return "".join(b for b in blocks if not (pins(b).keys() & NOT_INSTALLED))


def torch_pin(dockerfile: str) -> str:
    found = _TORCH_PIN.findall(dockerfile)
    if len(found) != 1:
        raise ValueError("Dockerfile.api must pin torch by exact version, once")
    return found[0]


def expected_packages(image_lock: str, dev_lock: str, dockerfile: str) -> dict[str, str]:
    image, dev = pins(image_lock), pins(dev_lock)
    differing = sorted(n for n in image.keys() & dev.keys() if image[n] != dev[n])
    if differing:
        raise ValueError(f"the two locks pin different versions of {differing}")
    merged = {**image, **dev, "torch": torch_pin(dockerfile)}
    return {name: version for name, version in merged.items() if name not in NOT_INSTALLED}


def differences(expected: dict[str, str], installed: dict[str, str]) -> list[str]:
    out = []
    for name in sorted(expected.keys() | installed.keys()):
        want, have = expected.get(name), installed.get(name)
        if name in NOT_LOCKED or (want is None and name in BOOTSTRAP):
            continue
        if name == "torch" and have is not None:
            have = have.removesuffix("+cpu")
        if want is None:
            out.append(f"{name}=={have} is installed but in no lock")
        elif have is None:
            out.append(f"{name}=={want} is locked but not installed")
        elif want != have:
            out.append(f"{name}: locked {want}, installed {have}")
    return out


def main(argv: list[str]) -> int:
    if argv not in (["filter"], ["check"]):
        print("usage: locked_env.py filter|check", file=sys.stderr)
        return 2
    image_lock = IMAGE_LOCK.read_text(encoding="utf-8")
    try:
        if argv == ["filter"]:
            sys.stdout.write(filter_lock(image_lock))
            return 0
        expected = expected_packages(
            image_lock,
            DEV_LOCK.read_text(encoding="utf-8"),
            DOCKERFILE.read_text(encoding="utf-8"),
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    installed = {canonical(d.metadata["Name"]): d.version for d in metadata.distributions()}
    found = differences(expected, installed)
    for line in found:
        print(f"error: {line}", file=sys.stderr)
    print(f"{len(expected)} locked packages, {len(found)} difference(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
