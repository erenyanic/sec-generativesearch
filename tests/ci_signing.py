"""CI's test signing with throwaway keys (D112; WI-0.8).

    python tests/ci_signing.py install-cosign DEST
    python tests/ci_signing.py drill --cosign COSIGN --work DIR ARTEFACT [ARTEFACT ...]

D112 signs every release with a release key that an offline root key vouches for,
and verifies that chain with no network. CI rehearses the chain on every change
with keys made for the run and thrown away; the production keys are never used
outside a protected tag (step 7).

``install-cosign`` downloads the cosign release pinned below and refuses it unless
its SHA-256 equals the pin.

``drill`` refuses to start while any route other than loopback exists: CI runs it
in a fresh network namespace, so it signs and verifies with no network. It

1. makes a test root key and a test release key, under a password made in this
   process and never written down;
2. writes a key statement, "test release key K is valid for sec-generativesearch
   from today", and signs it with the test root;
3. signs every artefact with the test release key;
4. deletes every private key, so that what follows uses public keys only;
5. verifies the chain from the test root's public key: the statement's signature,
   its fields, the release key's fingerprint against the statement, then each
   artefact's signature;
6. runs the negatives. A tampered copy of each artefact, a release key the
   statement does not name, a statement signed by another root and an altered
   statement must each fail, for the expected reason.

No signature goes to a transparency log. The signing config names no log and no
timestamp authority, and verification skips the log: D112's offline check never
depends on Sigstore's log, and the run's test signatures stay out of it.

Standard library only: CI runs it with the runner's system Python under sudo.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import secrets
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

PRODUCT = "sec-generativesearch"

# cosign by version and the SHA-256 of its linux-amd64 binary, from the release's
# own cosign_checksums.txt. A bump changes both lines together. The checksum is
# public, not a secret.
COSIGN_VERSION = "v3.1.6"
COSIGN_SHA256 = (
    "318a99ade4156a0c4113aa983b46c0a0830fa7896a096c63121ee47b610a94c6"  # pragma: allowlist secret
)
COSIGN_URL = (
    f"https://github.com/sigstore/cosign/releases/download/{COSIGN_VERSION}/cosign-linux-amd64"
)

# A signing config with no transparency log and no timestamp authority: cosign
# signs with the key alone and contacts nothing.
SIGNING_CONFIG = {
    "mediaType": "application/vnd.dev.sigstore.signingconfig.v0.2+json",
    "rekorTlogConfig": {},
    "tsaConfig": {},
}

STATEMENT_KIND = "release-key-statement"
STATEMENT_VERSION = 1
STATEMENT_FIELDS = frozenset(
    {"kind", "version", "product", "release_key_sha256", "valid_from", "test_key"}
)

# Why a chain fails. The negatives expect a named reason, so that a failure for
# another cause (a missing file, a broken cosign) never counts as a pass.
STATEMENT_SIGNATURE = "the key statement's signature"
STATEMENT_CONTENT = "the key statement's content"
KEY_NOT_NAMED = "a release key the statement does not name"
ARTEFACT_SIGNATURE = "an artefact's signature"

_PEM_BEGIN = "-----BEGIN PUBLIC KEY-----"
_PEM_END = "-----END PUBLIC KEY-----"
_DOWNLOAD_CHUNK = 1 << 20


class VerificationError(Exception):
    """The chain does not verify; ``reason`` is one of the four constants above."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


# ---------------------------------------------------------------------------
# cosign
# ---------------------------------------------------------------------------


class Cosign:
    """The cosign binary, run with a minimal environment and offline flags only."""

    def __init__(self, binary: Path, home: Path, password: str) -> None:
        self.binary = binary
        self.home = home
        self._password = password
        self.last_error = ""  # cosign's last lines from the latest failed verification

    def _run(self, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
        # Nothing from the caller's environment: no token, no proxy, no TUF mirror.
        env = {"HOME": str(self.home), "PATH": "/usr/bin:/bin", "COSIGN_PASSWORD": self._password}
        return subprocess.run(  # noqa: S603 — the pinned cosign, fixed argv, no shell
            [str(self.binary), *args], env=env, capture_output=True, text=True, check=False
        )

    @staticmethod
    def _tail(result: subprocess.CompletedProcess[str]) -> str:
        return "\n".join(result.stderr.strip().splitlines()[-3:])

    def _require(self, result: subprocess.CompletedProcess[str], what: str) -> None:
        if result.returncode != 0:
            raise RuntimeError(f"cosign could not {what}: {self._tail(result)}")

    def generate_key_pair(self, directory: Path, name: str) -> tuple[Path, Path]:
        prefix = directory / name
        result = self._run(["generate-key-pair", "--output-key-prefix", str(prefix)])
        self._require(result, f"make the key pair {name}")
        return prefix.with_suffix(".key"), prefix.with_suffix(".pub")

    def sign_blob(self, key: Path, signing_config: Path, artefact: Path, bundle: Path) -> None:
        result = self._run(
            [
                "sign-blob",
                "--key",
                str(key),
                "--signing-config",
                str(signing_config),
                "--bundle",
                str(bundle),
                "--yes",
                str(artefact),
            ]
        )
        self._require(result, f"sign {artefact.name}")

    def verify_blob(self, public_key: Path, artefact: Path, bundle: Path) -> bool:
        result = self._run(
            [
                "verify-blob",
                "--key",
                str(public_key),
                "--bundle",
                str(bundle),
                "--insecure-ignore-tlog=true",
                "--offline=true",
                str(artefact),
            ]
        )
        self.last_error = self._tail(result) if result.returncode != 0 else ""
        return result.returncode == 0


# ---------------------------------------------------------------------------
# Keys, the statement and the chain
# ---------------------------------------------------------------------------


def public_key_fingerprint(pem: bytes) -> str:
    """SHA-256 (hex) of the DER public key in *pem*, which must hold exactly one."""
    lines = [line.strip() for line in pem.decode("ascii").strip().splitlines()]
    body = lines[1:-1]
    if (
        len(lines) < 3
        or lines[0] != _PEM_BEGIN
        or lines[-1] != _PEM_END
        or any(line.startswith("-----") for line in body)
    ):
        raise ValueError("not exactly one PEM public key")
    der = base64.b64decode("".join(body), validate=True)
    return hashlib.sha256(der).hexdigest()


def make_statement(release_public_key: Path, valid_from: date) -> bytes:
    """The test root's statement: this test release key is valid for this product."""
    body = {
        "kind": STATEMENT_KIND,
        "version": STATEMENT_VERSION,
        "product": PRODUCT,
        "release_key_sha256": public_key_fingerprint(release_public_key.read_bytes()),
        "valid_from": valid_from.isoformat(),
        "test_key": True,
    }
    return (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8")


def check_statement(data: bytes, release_public_key: Path, today: date) -> None:
    """Refuse a statement that is malformed, for another product, or names another key."""
    try:
        body: Any = json.loads(data)
    except ValueError:
        raise VerificationError(STATEMENT_CONTENT, "not JSON") from None
    if not isinstance(body, dict) or set(body) != STATEMENT_FIELDS:
        raise VerificationError(STATEMENT_CONTENT, "unexpected fields")
    version = body["version"]
    if (
        body["kind"] != STATEMENT_KIND
        or isinstance(version, bool)
        or version != STATEMENT_VERSION
        or body["product"] != PRODUCT
    ):
        raise VerificationError(STATEMENT_CONTENT, "another kind, version or product")
    # CI signs only with test keys; the release verifier (step 7) refuses them.
    if body["test_key"] is not True:
        raise VerificationError(STATEMENT_CONTENT, "not a test key")
    try:
        valid_from = date.fromisoformat(str(body["valid_from"]))
    except ValueError:
        raise VerificationError(STATEMENT_CONTENT, "no valid date") from None
    if valid_from > today:
        raise VerificationError(STATEMENT_CONTENT, "not valid yet")
    fingerprint = public_key_fingerprint(release_public_key.read_bytes())
    if body["release_key_sha256"] != fingerprint:
        raise VerificationError(KEY_NOT_NAMED)


@dataclass(frozen=True)
class Chain:
    """What a verifier holds: only the root's public key is trusted in advance."""

    root_public_key: Path
    statement: Path
    statement_bundle: Path
    release_public_key: Path
    artefacts: tuple[tuple[Path, Path], ...]  # (artefact, its bundle)


def verify_chain(cosign: Cosign, chain: Chain, *, scratch: Path, today: date) -> None:
    """Root → statement → release key → artefacts; raise ``VerificationError``."""
    # Verify the very bytes that are then parsed: a private copy, read once.
    data = chain.statement.read_bytes()
    scratch.mkdir(parents=True, exist_ok=True)
    verified = scratch / "statement-under-check.json"
    verified.write_bytes(data)
    try:
        if not cosign.verify_blob(chain.root_public_key, verified, chain.statement_bundle):
            raise VerificationError(STATEMENT_SIGNATURE)
    finally:
        verified.unlink(missing_ok=True)
    check_statement(data, chain.release_public_key, today)
    for artefact, bundle in chain.artefacts:
        if not cosign.verify_blob(chain.release_public_key, artefact, bundle):
            raise VerificationError(ARTEFACT_SIGNATURE, artefact.name)


def tampered_copy(artefact: Path, directory: Path) -> Path:
    """A copy of *artefact* with its last byte changed (one byte added if empty)."""
    directory.mkdir(parents=True, exist_ok=True)
    copy = directory / artefact.name
    shutil.copyfile(artefact, copy)
    data = bytearray(copy.read_bytes())
    if data:
        data[-1] ^= 0x01
    else:
        data.append(0x01)
    copy.write_bytes(bytes(data))
    return copy


# ---------------------------------------------------------------------------
# Offline
# ---------------------------------------------------------------------------


def non_loopback_routes(proc_net: Path = Path("/proc/net")) -> list[str]:
    """Every route through an interface other than loopback, in this namespace.

    An empty list means no packet can leave. Without the route tables nothing can
    be proved, which counts as a route.
    """
    ipv4, ipv6 = proc_net / "route", proc_net / "ipv6_route"
    if not ipv4.is_file() or not ipv6.is_file():
        return ["no route table to read"]
    routes: list[str] = []
    for line in ipv4.read_text(encoding="ascii").splitlines():
        fields = line.split()
        if fields and fields[0] != "Iface" and fields[0] != "lo":
            routes.append(f"IPv4 through {fields[0]}")
    for line in ipv6.read_text(encoding="ascii").splitlines():
        fields = line.split()
        if fields and fields[-1] != "lo":
            routes.append(f"IPv6 through {fields[-1]}")
    return routes


# ---------------------------------------------------------------------------
# The drill
# ---------------------------------------------------------------------------


def _delete_private_keys(directory: Path) -> None:
    for key in directory.glob("*.key"):
        key.unlink()


def drill(
    cosign_binary: Path,
    work: Path,
    artefacts: Sequence[Path],
    *,
    proc_net: Path = Path("/proc/net"),
    today: date | None = None,
    cosign_factory: Callable[[Path, Path, str], Cosign] = Cosign,
) -> int:
    routes = non_loopback_routes(proc_net)
    if routes:
        print(
            "error: the network is up (" + ", ".join(sorted(set(routes))) + "). "
            "Run the drill in a fresh network namespace (unshare --net).",
            file=sys.stderr,
        )
        return 1
    missing = [str(path) for path in artefacts if not path.is_file()]
    if not artefacts or missing:
        where = ", ".join(missing) or "(none given)"
        print(f"error: no artefact to sign at {where}", file=sys.stderr)
        return 1
    if len({path.name for path in artefacts}) != len(artefacts):
        print("error: two artefacts share a file name", file=sys.stderr)
        return 1
    if work.exists():
        print(f"error: {work} already exists; the drill starts from nothing", file=sys.stderr)
        return 1
    today = today or datetime.now(UTC).date()
    keys, signatures, negatives = work / "keys", work / "signatures", work / "negatives"
    for directory in (work, keys, signatures, negatives, work / "home"):
        directory.mkdir(mode=0o700, parents=True)
    cosign = cosign_factory(cosign_binary, work / "home", secrets.token_urlsafe(32))

    try:
        root_key, root_pub = cosign.generate_key_pair(keys, "test-root")
        release_key, release_pub = cosign.generate_key_pair(keys, "test-release")
        other_root_key, _ = cosign.generate_key_pair(keys, "other-root")
        unnamed_key, unnamed_pub = cosign.generate_key_pair(keys, "unnamed-release")

        signing_config = work / "signing-config.json"
        signing_config.write_text(json.dumps(SIGNING_CONFIG), encoding="utf-8")
        statement = work / "key-statement.json"
        statement.write_bytes(make_statement(release_pub, today))
        statement_bundle = signatures / "key-statement.json.sigstore.json"
        cosign.sign_blob(root_key, signing_config, statement, statement_bundle)

        signed: list[tuple[Path, Path]] = []
        for artefact in artefacts:
            bundle = signatures / f"{artefact.name}.sigstore.json"
            cosign.sign_blob(release_key, signing_config, artefact, bundle)
            signed.append((artefact, bundle))

        # Material for the negatives, made while the private keys still exist.
        by_other_root = negatives / "key-statement.by-other-root.sigstore.json"
        cosign.sign_blob(other_root_key, signing_config, statement, by_other_root)
        by_unnamed_key = negatives / f"{artefacts[0].name}.unnamed-key.sigstore.json"
        cosign.sign_blob(unnamed_key, signing_config, artefacts[0], by_unnamed_key)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        _delete_private_keys(keys)
    if list(keys.glob("*.key")):
        print("error: a private key survived the deletion", file=sys.stderr)
        return 1

    good = Chain(root_pub, statement, statement_bundle, release_pub, tuple(signed))
    scratch = work / "scratch"
    try:
        verify_chain(cosign, good, scratch=scratch, today=today)
    except VerificationError as exc:
        print(f"error: the chain does not verify ({exc})", file=sys.stderr)
        # The negatives stay quiet; an unexpected failure here shows cosign's reason.
        if getattr(cosign, "last_error", ""):
            print(f"cosign said: {cosign.last_error}", file=sys.stderr)
        return 1
    for artefact, _ in signed:
        print(f"verified offline: {artefact.name}")

    altered = negatives / "key-statement.altered.json"
    body = json.loads(statement.read_bytes())
    body["release_key_sha256"] = public_key_fingerprint(unnamed_pub.read_bytes())
    altered.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    cases: list[tuple[str, Chain, str]] = [
        (
            f"a tampered {artefact.name}",
            Chain(
                root_pub,
                statement,
                statement_bundle,
                release_pub,
                ((tampered_copy(artefact, negatives / "tampered"), bundle),),
            ),
            ARTEFACT_SIGNATURE,
        )
        for artefact, bundle in signed
    ]
    cases += [
        (
            "a release key the statement does not name",
            Chain(
                root_pub,
                statement,
                statement_bundle,
                unnamed_pub,
                ((artefacts[0], by_unnamed_key),),
            ),
            KEY_NOT_NAMED,
        ),
        (
            "a statement signed by another root",
            Chain(root_pub, statement, by_other_root, release_pub, tuple(signed)),
            STATEMENT_SIGNATURE,
        ),
        (
            "a statement altered to name another key",
            Chain(
                root_pub,
                altered,
                statement_bundle,
                unnamed_pub,
                ((artefacts[0], by_unnamed_key),),
            ),
            STATEMENT_SIGNATURE,
        ),
    ]
    failed = False
    for name, chain, expected in cases:
        try:
            verify_chain(cosign, chain, scratch=scratch, today=today)
        except VerificationError as exc:
            if exc.reason == expected:
                print(f"refused, as it must be: {name} ({exc.reason})")
                continue
            print(f"error: {name} was refused for the wrong reason ({exc.reason})", file=sys.stderr)
        else:
            print(f"error: {name} verified", file=sys.stderr)
        failed = True
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# Installing cosign
# ---------------------------------------------------------------------------


def install_cosign(
    dest: Path,
    *,
    url: str = COSIGN_URL,
    sha256: str = COSIGN_SHA256,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> int:
    """Download the pinned cosign to *dest*; refuse it unless its SHA-256 matches."""
    if not url.startswith("https://"):
        print("error: cosign is fetched over HTTPS only", file=sys.stderr)
        return 1
    if dest.exists():
        print(f"error: {dest} already exists", file=sys.stderr)
        return 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    digest = hashlib.sha256()
    try:
        with opener(url, timeout=120) as response, partial.open("wb") as out:
            while chunk := response.read(_DOWNLOAD_CHUNK):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            print(
                f"error: cosign {COSIGN_VERSION} does not match its pinned SHA-256 "
                f"(got {digest.hexdigest()})",
                file=sys.stderr,
            )
            return 1
        partial.chmod(0o755)
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Installed cosign {COSIGN_VERSION}.")
    return 0


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="ci_signing.py")
    commands = parser.add_subparsers(dest="command", required=True)
    install = commands.add_parser("install-cosign")
    install.add_argument("dest", type=Path)
    run = commands.add_parser("drill")
    run.add_argument("--cosign", type=Path, required=True)
    run.add_argument("--work", type=Path, required=True)
    run.add_argument("artefacts", type=Path, nargs="+")
    try:
        args = parser.parse_args(list(argv[1:]))
    except SystemExit as exc:
        return 2 if exc.code else 0
    if args.command == "install-cosign":
        return install_cosign(args.dest)
    return drill(args.cosign, args.work, args.artefacts)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
