"""CI's test signing: the chain, the negatives, offline only, the cosign pin (D112; WI-0.8).

``tests/ci_signing.py`` runs in CI's ``signing`` job with the real cosign, inside a
fresh network namespace. These tests drive it with a fake cosign whose signatures
are plain hashes: no binary, no network. They check the drill's logic: what it
signs, what it trusts, that every negative must be refused for its own reason, and
that it goes red when a check would pass that must fail.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import re
import sys
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_HELPER = Path(__file__).resolve().parents[1] / "ci_signing.py"
_TODAY = date(2026, 12, 10)

# A throwaway ECDSA P-256 public key made by `cosign generate-key-pair`, and the key
# hint cosign wrote for it in a bundle (base64 of the SHA-256 of the DER key).
_COSIGN_PUBLIC_KEY = b"""-----BEGIN PUBLIC KEY-----
MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAExcngUNJgQDR2WVfx7Akv3yfX27ZC
BHfveDDmIiQTqApip/3jEwtXp1pJUazYiORdEuC1+bVlFT8LZANaZjpH6g==
-----END PUBLIC KEY-----
"""  # pragma: allowlist secret (a public key)
_COSIGN_KEY_HINT = "MX+sUsgemWSaztAW2qy8w7VRkJJIOMCa/sJkheaRaJ8="  # pragma: allowlist secret

pytestmark = pytest.mark.decision("D112")


@pytest.fixture(scope="module")
def helper() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ci_signing", _HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["ci_signing"] = module  # dataclasses resolve the module by name
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# A fake cosign: a "key pair" is a random secret and a public value derived from
# it; a "signature" is SHA-256 over the public value and the content.
# ---------------------------------------------------------------------------


def _pem(der: bytes) -> bytes:
    import base64

    return b"-----BEGIN PUBLIC KEY-----\n" + base64.b64encode(der) + b"\n-----END PUBLIC KEY-----\n"


def _der_from_pem(pem: bytes) -> bytes:
    import base64

    return base64.b64decode(b"".join(pem.strip().splitlines()[1:-1]))


class FakeCosign:
    always_verify: bool = False
    never_verify: bool = False
    fail_sign_on: str | None = None

    def __init__(self, binary: Path, home: Path, password: str) -> None:
        self.binary, self.home, self.password = binary, home, password
        self.signed: list[str] = []
        self.configs: list[Any] = []

    def generate_key_pair(self, directory: Path, name: str) -> tuple[Path, Path]:
        secret = hashlib.sha256(f"{name}-{id(self)}-{directory}".encode()).digest()
        key, pub = directory / f"{name}.key", directory / f"{name}.pub"
        key.write_bytes(secret)
        pub.write_bytes(_pem(b"fake-spki:" + hashlib.sha256(secret).digest()))
        return key, pub

    def sign_blob(self, key: Path, signing_config: Path, artefact: Path, bundle: Path) -> None:
        if self.fail_sign_on and artefact.name == self.fail_sign_on:
            raise RuntimeError(f"cosign could not sign {artefact.name}: boom")
        self.configs.append(json.loads(signing_config.read_text(encoding="utf-8")))
        der = b"fake-spki:" + hashlib.sha256(key.read_bytes()).digest()
        signature = hashlib.sha256(der + artefact.read_bytes()).hexdigest()
        bundle.write_text(json.dumps({"signature": signature}), encoding="utf-8")
        self.signed.append(artefact.name)

    def verify_blob(self, public_key: Path, artefact: Path, bundle: Path) -> bool:
        if self.always_verify:
            return True
        if self.never_verify:
            return False
        der = _der_from_pem(public_key.read_bytes())
        expected = hashlib.sha256(der + artefact.read_bytes()).hexdigest()
        return json.loads(bundle.read_text(encoding="utf-8"))["signature"] == expected


_NAMESPACE_IPV6 = (
    "00000000000000000000000000000000 00 00000000000000000000000000000000 00 "
    "00000000000000000000000000000000 ffffffff 00000001 00000000 00200200       lo\n"
)
_HOST_IPV4 = (
    "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n"
    "eth0\t00000000\t0101A8C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n"
)
_HOST_IPV6 = (
    "fe800000000000000000000000000000 40 00000000000000000000000000000000 00 "
    "00000000000000000000000000000000 00000100 00000001 00000000 00000001     eth0\n"
)


def _proc_net(root: Path, ipv4: str | None, ipv6: str | None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if ipv4 is not None:
        (root / "route").write_text(ipv4, encoding="ascii")
    if ipv6 is not None:
        (root / "ipv6_route").write_text(ipv6, encoding="ascii")
    return root


@pytest.fixture
def offline(tmp_path: Path) -> Path:
    """Route tables as a fresh network namespace shows them."""
    return _proc_net(tmp_path / "proc-net", "", _NAMESPACE_IPV6)


@pytest.fixture
def artefacts(tmp_path: Path) -> list[Path]:
    folder = tmp_path / "artefacts"
    folder.mkdir()
    wheel = folder / "sec_generative_search-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"PK\x03\x04 a wheel")
    tar = folder / "frontend-build.tar"
    tar.write_bytes(b"a frontend build")
    return [wheel, tar]


def _drill(
    helper: ModuleType,
    tmp_path: Path,
    artefacts: list[Path],
    proc_net: Path,
    fake: type[FakeCosign] = FakeCosign,
) -> tuple[int, list[FakeCosign]]:
    made: list[FakeCosign] = []

    def factory(binary: Path, home: Path, password: str) -> FakeCosign:
        made.append(fake(binary, home, password))
        return made[-1]

    code = helper.drill(
        tmp_path / "cosign",
        tmp_path / "work",
        artefacts,
        proc_net=proc_net,
        today=_TODAY,
        cosign_factory=factory,
    )
    return code, made


# ---------------------------------------------------------------------------
# The drill
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_drill_signs_verifies_and_refuses_every_negative(
    helper: ModuleType,
    tmp_path: Path,
    artefacts: list[Path],
    offline: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, (cosign,) = _drill(helper, tmp_path, artefacts, offline)
    out = capsys.readouterr().out
    assert code == 0, out
    for artefact in artefacts:
        assert f"verified offline: {artefact.name}" in out
        assert f"refused, as it must be: a tampered {artefact.name}" in out
    for name in (
        "a release key the statement does not name",
        "a statement signed by another root",
        "a statement altered to name another key",
    ):
        assert f"refused, as it must be: {name}" in out
    # Every artefact is signed once with the release key, the statement by the root.
    assert sorted(cosign.signed[:3]) == sorted(["key-statement.json", *(a.name for a in artefacts)])
    # Signing contacted no log and no timestamp authority.
    assert cosign.configs and all(c == helper.SIGNING_CONFIG for c in cosign.configs)


@pytest.mark.security
def test_drill_keeps_no_private_key(
    helper: ModuleType, tmp_path: Path, artefacts: list[Path], offline: Path
) -> None:
    code, _ = _drill(helper, tmp_path, artefacts, offline)
    assert code == 0
    work = tmp_path / "work"
    assert not list(work.rglob("*.key"))
    assert sorted(p.name for p in (work / "keys").iterdir()) == [
        "other-root.pub",
        "test-release.pub",
        "test-root.pub",
        "unnamed-release.pub",
    ]


@pytest.mark.security
def test_drill_deletes_the_private_keys_when_signing_fails(
    helper: ModuleType, tmp_path: Path, artefacts: list[Path], offline: Path
) -> None:
    class Failing(FakeCosign):
        fail_sign_on = "frontend-build.tar"

    code, _ = _drill(helper, tmp_path, artefacts, offline, Failing)
    assert code == 1
    assert not list((tmp_path / "work").rglob("*.key"))


@pytest.mark.security
def test_drill_goes_red_when_a_negative_verifies(
    helper: ModuleType,
    tmp_path: Path,
    artefacts: list[Path],
    offline: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A verifier that accepts everything: the good chain passes, so only the
    # negatives can catch it, and they must.
    class AcceptsAnything(FakeCosign):
        always_verify = True

    code, _ = _drill(helper, tmp_path, artefacts, offline, AcceptsAnything)
    err = capsys.readouterr().err
    assert code == 1
    assert "error: a tampered frontend-build.tar verified" in err
    assert "error: a statement signed by another root verified" in err


@pytest.mark.security
def test_drill_goes_red_when_the_chain_does_not_verify(
    helper: ModuleType,
    tmp_path: Path,
    artefacts: list[Path],
    offline: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class RefusesEverything(FakeCosign):
        never_verify = True

    code, _ = _drill(helper, tmp_path, artefacts, offline, RefusesEverything)
    assert code == 1
    assert "the chain does not verify (the key statement's signature)" in capsys.readouterr().err


@pytest.mark.security
def test_drill_refuses_to_run_with_the_network_up(
    helper: ModuleType,
    tmp_path: Path,
    artefacts: list[Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    host = _proc_net(tmp_path / "host", _HOST_IPV4, _HOST_IPV6)
    code, made = _drill(helper, tmp_path, artefacts, host)
    assert code == 1
    assert "the network is up (IPv4 through eth0, IPv6 through eth0)" in capsys.readouterr().err
    assert made == [] and not (tmp_path / "work").exists(), "no key is made with the network up"


@pytest.mark.security
@pytest.mark.parametrize(
    ("ipv4", "ipv6", "routes"),
    [
        ("", _NAMESPACE_IPV6, []),
        ("Iface\tDestination\n", "", []),
        ("Iface\tDestination\nlo\t0000007F\n", _NAMESPACE_IPV6, []),
        (_HOST_IPV4, _NAMESPACE_IPV6, ["IPv4 through eth0"]),
        ("", _HOST_IPV6, ["IPv6 through eth0"]),
        (None, _NAMESPACE_IPV6, ["no route table to read"]),
        ("", None, ["no route table to read"]),
    ],
    ids=["namespace", "headers-only", "loopback", "ipv4-up", "ipv6-up", "no-ipv4", "no-ipv6"],
)
def test_only_loopback_counts_as_offline(
    helper: ModuleType, tmp_path: Path, ipv4: str | None, ipv6: str | None, routes: list[str]
) -> None:
    assert helper.non_loopback_routes(_proc_net(tmp_path / "net", ipv4, ipv6)) == routes


def test_drill_starts_from_nothing(
    helper: ModuleType, tmp_path: Path, artefacts: list[Path], offline: Path
) -> None:
    (tmp_path / "work").mkdir()
    code, made = _drill(helper, tmp_path, artefacts, offline)
    assert code == 1 and made == []


@pytest.mark.parametrize("problem", ["missing", "none", "same-name"])
def test_drill_refuses_bad_artefact_lists(
    helper: ModuleType, tmp_path: Path, artefacts: list[Path], offline: Path, problem: str
) -> None:
    if problem == "missing":
        given = [*artefacts, tmp_path / "nothing.whl"]
    elif problem == "none":
        given = []
    else:
        other = tmp_path / "other"
        other.mkdir()
        twin = other / artefacts[0].name
        twin.write_bytes(b"x")
        given = [artefacts[0], twin]
    code, made = _drill(helper, tmp_path, given, offline)
    assert code == 1 and made == []


# ---------------------------------------------------------------------------
# The statement and the chain
# ---------------------------------------------------------------------------


def test_fingerprint_matches_cosigns_own_key_hint(helper: ModuleType) -> None:
    import base64

    fingerprint = helper.public_key_fingerprint(_COSIGN_PUBLIC_KEY)
    assert base64.b64encode(bytes.fromhex(fingerprint)).decode() == _COSIGN_KEY_HINT


@pytest.mark.parametrize(
    "pem",
    [
        _COSIGN_PUBLIC_KEY + _COSIGN_PUBLIC_KEY,
        _COSIGN_PUBLIC_KEY.replace(b"PUBLIC KEY", b"CERTIFICATE"),
        b"",
        b"-----BEGIN PUBLIC KEY-----\n!!!\n-----END PUBLIC KEY-----\n",
    ],
    ids=["two-keys", "not-a-public-key", "empty", "bad-base64"],
)
def test_fingerprint_needs_exactly_one_public_key(helper: ModuleType, pem: bytes) -> None:
    with pytest.raises(ValueError):
        helper.public_key_fingerprint(pem)


@pytest.fixture
def release_pub(tmp_path: Path) -> Path:
    path = tmp_path / "release.pub"
    path.write_bytes(_COSIGN_PUBLIC_KEY)
    return path


def test_statement_names_the_key_the_product_and_a_test_key(
    helper: ModuleType, release_pub: Path
) -> None:
    body = json.loads(helper.make_statement(release_pub, _TODAY))
    assert body == {
        "kind": "release-key-statement",
        "version": 1,
        "product": "sec-generativesearch",
        "release_key_sha256": helper.public_key_fingerprint(_COSIGN_PUBLIC_KEY),
        "valid_from": "2026-12-10",
        "test_key": True,
    }
    helper.check_statement(helper.make_statement(release_pub, _TODAY), release_pub, _TODAY)


@pytest.mark.security
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"product": "another-product"}, "STATEMENT_CONTENT"),
        ({"test_key": False}, "STATEMENT_CONTENT"),
        ({"kind": "revocation"}, "STATEMENT_CONTENT"),
        ({"version": True}, "STATEMENT_CONTENT"),
        ({"version": 2}, "STATEMENT_CONTENT"),
        ({"valid_from": "2026-12-11"}, "STATEMENT_CONTENT"),
        ({"valid_from": "soon"}, "STATEMENT_CONTENT"),
        ({"extra": "field"}, "STATEMENT_CONTENT"),
        ({"release_key_sha256": "0" * 64}, "KEY_NOT_NAMED"),
    ],
    ids=[
        "other-product",
        "not-test",
        "other-kind",
        "bool-version",
        "other-version",
        "future",
        "bad-date",
        "extra-field",
        "other-key",
    ],
)
def test_statement_check_refuses(
    helper: ModuleType, release_pub: Path, change: dict[str, Any], reason: str
) -> None:
    body = json.loads(helper.make_statement(release_pub, _TODAY))
    body.update(change)
    with pytest.raises(helper.VerificationError) as caught:
        helper.check_statement(json.dumps(body).encode(), release_pub, _TODAY)
    assert caught.value.reason == getattr(helper, reason)


def test_statement_check_refuses_what_is_not_json(helper: ModuleType, release_pub: Path) -> None:
    with pytest.raises(helper.VerificationError) as caught:
        helper.check_statement(b"\x00not json", release_pub, _TODAY)
    assert caught.value.reason == helper.STATEMENT_CONTENT


def test_tampered_copy_changes_one_byte_and_leaves_the_original(
    helper: ModuleType, tmp_path: Path, artefacts: list[Path]
) -> None:
    original = artefacts[0].read_bytes()
    copy = helper.tampered_copy(artefacts[0], tmp_path / "t")
    assert artefacts[0].read_bytes() == original
    changed = copy.read_bytes()
    assert len(changed) == len(original) and changed[:-1] == original[:-1]
    assert changed[-1] != original[-1]
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert helper.tampered_copy(empty, tmp_path / "e").read_bytes() == b"\x01"


# ---------------------------------------------------------------------------
# The cosign wrapper: offline flags, no transparency log, a minimal environment
# ---------------------------------------------------------------------------


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch, helper: ModuleType) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_run(args: list[str], **kwargs: Any) -> Any:
        calls.append({"args": args, **kwargs})
        return helper.subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(helper.subprocess, "run", fake_run)
    monkeypatch.setenv("GITHUB_TOKEN", "ghs_must_not_reach_cosign")  # pragma: allowlist secret
    return calls


@pytest.mark.security
def test_cosign_runs_with_a_minimal_environment(
    helper: ModuleType, tmp_path: Path, recorded: list[dict[str, Any]]
) -> None:
    cosign = helper.Cosign(tmp_path / "cosign", tmp_path / "home", "per-run")
    cosign.generate_key_pair(tmp_path, "test-root")
    cosign.sign_blob(tmp_path / "k.key", tmp_path / "sc.json", tmp_path / "a", tmp_path / "a.b")
    cosign.verify_blob(tmp_path / "k.pub", tmp_path / "a", tmp_path / "a.b")
    assert len(recorded) == 3
    for call in recorded:
        assert call["env"] == {
            "HOME": str(tmp_path / "home"),
            "PATH": "/usr/bin:/bin",
            "COSIGN_PASSWORD": "per-run",  # pragma: allowlist secret
        }
        assert call["check"] is False and call["args"][0] == str(tmp_path / "cosign")


@pytest.mark.security
def test_cosign_signs_with_the_signing_config_and_verifies_offline(
    helper: ModuleType, tmp_path: Path, recorded: list[dict[str, Any]]
) -> None:
    cosign = helper.Cosign(tmp_path / "cosign", tmp_path / "home", "per-run")
    cosign.sign_blob(tmp_path / "k.key", tmp_path / "sc.json", tmp_path / "a", tmp_path / "a.b")
    cosign.verify_blob(tmp_path / "k.pub", tmp_path / "a", tmp_path / "a.b")
    sign, verify = (call["args"][1:] for call in recorded)
    assert sign[0] == "sign-blob"
    assert sign[sign.index("--signing-config") + 1] == str(tmp_path / "sc.json")
    assert sign[sign.index("--key") + 1] == str(tmp_path / "k.key")
    assert not any("tlog-upload" in arg or "identity-token" in arg for arg in sign)
    assert verify[0] == "verify-blob"
    assert verify[verify.index("--key") + 1] == str(tmp_path / "k.pub")
    assert "--insecure-ignore-tlog=true" in verify and "--offline=true" in verify
    # The signing config names no service: no log, no timestamp authority, no URL.
    assert helper.SIGNING_CONFIG["rekorTlogConfig"] == {}
    assert helper.SIGNING_CONFIG["tsaConfig"] == {}
    assert "url" not in json.dumps(helper.SIGNING_CONFIG).lower()


def test_cosign_failure_raises_with_its_last_lines(
    helper: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(args: list[str], **kwargs: Any) -> Any:
        return helper.subprocess.CompletedProcess(args, 1, "", "a\nb\nc\nd\n")

    monkeypatch.setattr(helper.subprocess, "run", fake_run)
    cosign = helper.Cosign(tmp_path / "cosign", tmp_path / "home", "per-run")
    with pytest.raises(RuntimeError, match=r"could not sign a: b\nc\nd$"):
        cosign.sign_blob(tmp_path / "k", tmp_path / "c", tmp_path / "a", tmp_path / "b")
    assert cosign.verify_blob(tmp_path / "k", tmp_path / "a", tmp_path / "b") is False
    assert cosign.last_error == "b\nc\nd", "kept for the drill's report of a failed chain"


# ---------------------------------------------------------------------------
# Installing cosign
# ---------------------------------------------------------------------------


def _opener(payload: bytes, seen: list[str]) -> Any:
    def opener(url: str, timeout: float) -> io.BytesIO:
        seen.append(url)
        return io.BytesIO(payload)

    return opener


@pytest.mark.security
def test_cosign_pin_has_the_right_shape(helper: ModuleType) -> None:
    assert re.fullmatch(r"v\d+\.\d+\.\d+", helper.COSIGN_VERSION)
    assert re.fullmatch(r"[0-9a-f]{64}", helper.COSIGN_SHA256)
    expected = (
        "https://github.com/sigstore/cosign/releases/download/"
        f"{helper.COSIGN_VERSION}/cosign-linux-amd64"
    )
    assert expected == helper.COSIGN_URL


@pytest.mark.security
def test_install_cosign_refuses_a_binary_that_does_not_match_the_pin(
    helper: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "bin" / "cosign"
    seen: list[str] = []
    code = helper.install_cosign(dest, opener=_opener(b"not cosign", seen))
    assert code == 1 and seen == [helper.COSIGN_URL]
    assert "does not match its pinned SHA-256" in capsys.readouterr().err
    assert not dest.exists() and not list(dest.parent.iterdir()), "nothing is left behind"


def test_install_cosign_installs_a_matching_binary(helper: ModuleType, tmp_path: Path) -> None:
    payload = b"\x7fELF pretend cosign" * 100_000
    dest = tmp_path / "bin" / "cosign"
    code = helper.install_cosign(
        dest, sha256=hashlib.sha256(payload).hexdigest(), opener=_opener(payload, [])
    )
    assert code == 0
    assert dest.read_bytes() == payload and dest.stat().st_mode & 0o111
    assert [p.name for p in dest.parent.iterdir()] == ["cosign"]


@pytest.mark.parametrize("problem", ["http", "exists"])
def test_install_cosign_refuses(helper: ModuleType, tmp_path: Path, problem: str) -> None:
    dest = tmp_path / "cosign"
    seen: list[str] = []
    if problem == "exists":
        dest.write_bytes(b"old")
        code = helper.install_cosign(dest, opener=_opener(b"", seen))
    else:
        plain = "http://example.invalid/c"
        code = helper.install_cosign(dest, url=plain, opener=_opener(b"", seen))
    assert code == 1 and seen == []


# ---------------------------------------------------------------------------
# The script itself
# ---------------------------------------------------------------------------


def test_helper_uses_the_standard_library_only() -> None:
    # CI runs it with the runner's system Python under sudo, outside any venv.
    tree = ast.parse(_HELPER.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    assert modules - {"__future__"} <= set(sys.stdlib_module_names), modules


def test_usage(helper: ModuleType) -> None:
    assert helper.main(["ci_signing.py"]) == 2
    assert helper.main(["ci_signing.py", "sign"]) == 2
    assert helper.main(["ci_signing.py", "drill", "--work", "w"]) == 2
