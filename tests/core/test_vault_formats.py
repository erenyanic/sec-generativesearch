"""The formats of the browser's encrypted blobs, and the public recovery key (WI-2.6).

The known-answer vectors are shared with the browser's tests
(``frontend/tests/security/vault-crypto.test.ts``).  They are opened here with plain
primitives, not with product code: the recovery tool of step 7 has to do the same
from the documented format alone (D115).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import UUID

import pytest
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
    load_der_private_key,
)

from sec_generative_search.core.exceptions import ConfigurationError
from sec_generative_search.core.user_auth import PBKDF2_ITERATIONS
from sec_generative_search.core.vault_formats import (
    MAX_CHAT_ANSWER_BYTES,
    MAX_CHAT_QUESTION_BYTES,
    MAX_VAULT_BYTES,
    RecoveryPublicKey,
    is_chat_answer,
    is_chat_question,
    is_locked_data_key,
    is_vault,
    load_recovery_public_key,
)

pytestmark = [pytest.mark.security, pytest.mark.decision("D8", "D11", "D61", "D115")]

_FILE = Path(__file__).resolve().parents[2] / "frontend/tests/fixtures/vault-vectors.json"
_VECTORS = json.loads(_FILE.read_text(encoding="utf-8"))


def _hex(*path: str) -> bytes:
    value = _VECTORS
    for name in path:
        value = value[name]
    return bytes.fromhex(value)


def _aad(kind: str) -> bytes:
    return _VECTORS[kind]["domain"].encode() + b"\x00\x01"


def _open(key: bytes, kind: str, *, aad: bytes | None = None) -> bytes:
    blob = _hex(kind, "blob")
    assert blob[:1] == b"\x01" and blob[1:13] == _hex(kind, "nonce")
    return AESGCM(key).decrypt(blob[1:13], blob[13:], aad or _aad(kind))


class TestKnownAnswers:
    def test_the_password_gives_the_proof_and_the_key(self) -> None:
        source = _VECTORS["password"]
        assert source["iterations"] == PBKDF2_ITERATIONS
        assert source["auth_info"] != source["kek_info"]
        stretched = PBKDF2HMAC(
            hashes.SHA256(), 32, _hex("password", "salt"), source["iterations"]
        ).derive(source["password"].encode())
        for info, expected in (("auth_info", "auth_proof"), ("kek_info", "kek")):
            derived = HKDF(hashes.SHA256(), 32, b"", source[info].encode()).derive(stretched)
            assert derived == _hex("password", expected)

    def test_every_copy_opens_to_the_same_data_key_and_that_opens_the_vault(self) -> None:
        data_key = _hex("data_key")
        assert _open(_hex("password", "kek"), "password_copy") == data_key
        assert _open(_hex("browser_copy", "piece"), "browser_copy") == data_key
        assert _open(data_key, "vault").decode() == _VECTORS["vault"]["plaintext"]

    def test_no_kind_opens_as_another(self) -> None:
        domains = [_VECTORS[kind]["domain"] for kind in ("vault", "password_copy", "browser_copy")]
        assert len({*domains, _VECTORS["escrow_copy"]["domain"]}) == 4
        with pytest.raises(InvalidTag):
            _open(_hex("password", "kek"), "password_copy", aad=_aad("browser_copy"))
        with pytest.raises(InvalidTag):
            _open(_hex("data_key"), "vault", aad=_aad("password_copy"))

    @pytest.mark.decision("D10")
    def test_the_data_key_opens_a_chat_turn_in_its_own_place_only(self) -> None:
        chat, key = _VECTORS["chat"], AESGCM(_hex("data_key"))
        conversation, turn = UUID(chat["conversation_id"]).bytes, UUID(chat["turn_id"]).bytes

        def open_as(kind: str, blob: bytes, *place: bytes) -> str:
            aad = chat[kind]["domain"].encode() + b"\x00\x01" + b"".join(place)
            return key.decrypt(blob[1:13], blob[13:], aad).decode()

        for kind, other in (("question", "answer"), ("answer", "question")):
            blob = _hex("chat", kind, "blob")
            assert blob[:13] == b"\x01" + _hex("chat", kind, "nonce")
            assert open_as(kind, blob, conversation, turn) == chat[kind]["plaintext"]
            for wrong in (
                lambda kind=other, blob=blob: open_as(kind, blob, conversation, turn),
                lambda kind=kind, blob=blob: open_as(kind, blob, conversation, bytes(16)),
                lambda kind=kind, blob=blob: open_as(kind, blob, bytes(16), turn),
                lambda kind=kind, blob=blob: open_as(kind, blob),
            ):
                with pytest.raises(InvalidTag):
                    wrong()
        domains = {_VECTORS[k]["domain"] for k in ("vault", "password_copy", "browser_copy")}
        assert len(domains | {chat["question"]["domain"], chat["answer"]["domain"]}) == 5

    @pytest.mark.decision("D10")
    def test_the_server_takes_a_chat_blob_up_to_its_size(self) -> None:
        for check, largest in (
            (is_chat_question, MAX_CHAT_QUESTION_BYTES),
            (is_chat_answer, MAX_CHAT_ANSWER_BYTES),
        ):
            assert check(b"\x01" + bytes(29)) and check(b"\x01" + bytes(largest - 1))
            for blob in (b"", b"\x01" + bytes(28), b"\x02" + bytes(29), b"\x01" + bytes(largest)):
                assert not check(blob)

    def test_only_the_private_key_opens_the_escrow_copy(self) -> None:
        private = load_der_private_key(_hex("escrow_copy", "private_key_pkcs8"), None)
        assert isinstance(private, rsa.RSAPrivateKey)
        blob, spki = _hex("escrow_copy", "blob"), _hex("escrow_copy", "public_key_spki")
        assert blob[1:33] == hashlib.sha256(spki).digest()
        oaep = padding.OAEP(padding.MGF1(hashes.SHA256()), hashes.SHA256(), _aad("escrow_copy"))
        assert private.decrypt(blob[33:], oaep) == _hex("data_key")

    def test_the_server_accepts_each_shape_as_what_it_is(self) -> None:
        key = RecoveryPublicKey(_hex("escrow_copy", "public_key_spki"), 384)
        vault, locked = _hex("vault", "blob"), _hex("password_copy", "blob")
        escrow = _hex("escrow_copy", "blob")
        assert is_vault(vault) and is_locked_data_key(locked) and key.made(escrow)
        assert not is_locked_data_key(vault) and not key.made(locked)
        for check, blob in ((is_vault, vault), (is_locked_data_key, locked), (key.made, escrow)):
            assert not check(b"\x02" + blob[1:])
            assert not check(b"")
        assert not key.made(escrow[:-1])
        assert not key.made(blob[:1] + bytes(32) + escrow[33:])
        assert is_vault(b"\x01" + bytes(MAX_VAULT_BYTES - 1))
        assert not is_vault(b"\x01" + bytes(MAX_VAULT_BYTES))


def _pem(key: rsa.RSAPublicKey | ec.EllipticCurvePublicKey) -> bytes:
    return key.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)


class TestRecoveryPublicKey:
    def test_it_reads_the_public_half(self, tmp_path: Path) -> None:
        public = rsa.generate_private_key(65537, 3072).public_key()
        path = tmp_path / "recovery.pem"
        path.write_bytes(_pem(public))
        key = load_recovery_public_key(path)
        assert key.spki == public.public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
        assert key.modulus_bytes == 384

    def test_a_private_key_is_refused_even_beside_the_public_one(self, tmp_path: Path) -> None:
        private = rsa.generate_private_key(65537, 3072)
        path = tmp_path / "recovery.pem"
        for form in (PrivateFormat.PKCS8, PrivateFormat.TraditionalOpenSSL):
            pem = private.private_bytes(Encoding.PEM, form, NoEncryption())
            for content in (pem, _pem(private.public_key()) + pem):
                path.write_bytes(content)
                with pytest.raises(ConfigurationError, match="holds a private key") as caught:
                    load_recovery_public_key(path)
                assert pem.splitlines()[1].decode() not in str(caught.value)

    def test_anything_else_is_refused_without_quoting_it(self, tmp_path: Path) -> None:
        path = tmp_path / "decoy-name.pem"
        for content in (
            b"",
            b"decoy-content",
            _pem(rsa.generate_private_key(65537, 2048).public_key()),
            _pem(ec.generate_private_key(ec.SECP256R1()).public_key()),
            b"x" * 20_000,
        ):
            path.write_bytes(content)
            with pytest.raises(ConfigurationError, match="API_RECOVERY_PUBLIC_KEY_FILE") as caught:
                load_recovery_public_key(path)
            assert "decoy" not in str(caught.value)
        for missing in (tmp_path / "decoy-missing", tmp_path):
            with pytest.raises(ConfigurationError, match="cannot be read") as caught:
                load_recovery_public_key(missing)
            assert "decoy" not in str(caught.value)
