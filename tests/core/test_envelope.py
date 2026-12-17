"""The envelope-encryption library for column values (D6, D61, D126; WI-1.3).

Every test here is security-marked: the library is the only seam between a
stored secret and its ciphertext.  The known-answer vectors were built from the
format documented in :mod:`sec_generative_search.core.envelope`, with plain
AES-256-GCM, not by the library, so they lock the format itself.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from sec_generative_search.core import envelope
from sec_generative_search.core.envelope import (
    KEY_BYTES,
    NONCE_BYTES,
    ColumnKeyRing,
    FileMasterKey,
    load_master_key,
    new_data_key,
)
from sec_generative_search.core.exceptions import ColumnEncryptionError, ConfigurationError

pytestmark = [pytest.mark.security, pytest.mark.decision("D006", "D061", "D126")]

_REPO = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Known-answer vectors
# ---------------------------------------------------------------------------

_KAT_MASTER = bytes(range(0x00, 0x20))
_KAT_DATA_KEY = bytes(range(0x20, 0x40))
_KAT_VERSION = 7
_KAT_KEY_NONCE = bytes.fromhex("000102030405060708090a0b")
_KAT_VALUE_NONCE = bytes.fromhex("a0a1a2a3a4a5a6a7a8a9aaab")
_KAT_TABLE = "provider_credentials"
_KAT_COLUMN = "api_key"
_KAT_ROW = ("__admin__", "openai")
_KAT_PLAINTEXT = b"sk-test-value"  # pragma: allowlist secret
# b"sec-gs/data-key/v1" 00 | format 01 | version 00000007
_KAT_KEY_AAD = bytes.fromhex("7365632d67732f646174612d6b65792f7631000100000007")
_KAT_LOCKED_KEY = bytes.fromhex(
    "0100000007000102030405060708090a0b6723f438e1c0e43ca568bda09d"  # pragma: allowlist secret
    "c45642b3e7b507c44e694b005edfbe21543e8d443f0cd2c789b7a5d74756"  # pragma: allowlist secret
    "3b066042dc"  # pragma: allowlist secret
)
# b"sec-gs/column-value/v1" 00 | 01 | 00000007 | 00000014 "provider_credentials"
# | 00000007 "api_key" | 0002 | 00000009 "__admin__" | 00000006 "openai"
_KAT_VALUE_AAD = bytes.fromhex(
    "7365632d67732f636f6c756d6e2d76616c75652f76310001000000070000"  # pragma: allowlist secret
    "001470726f76696465725f63726564656e7469616c73000000076170695f"  # pragma: allowlist secret
    "6b65790002000000095f5f61646d696e5f5f000000066f70656e6169"  # pragma: allowlist secret
)
_KAT_VALUE = bytes.fromhex(
    "0100000007a0a1a2a3a4a5a6a7a8a9aaab0d578940a1a4f487d749c1cf43"  # pragma: allowlist secret
    "7d6692c5edbb8856050ad0073b184b0e"  # pragma: allowlist secret
)


def _fixed(nonce: bytes) -> envelope.NonceSource:
    def source(size: int) -> bytes:
        assert size == NONCE_BYTES
        return nonce

    return source


class TestKnownAnswerVectors:
    def test_the_vectors_follow_the_documented_layout(self) -> None:
        """Plain AES-256-GCM over the documented bytes gives the vectors."""
        header = bytes([1]) + _KAT_VERSION.to_bytes(4, "big")
        sealed_key = AESGCM(_KAT_MASTER).encrypt(_KAT_KEY_NONCE, _KAT_DATA_KEY, _KAT_KEY_AAD)
        sealed_value = AESGCM(_KAT_DATA_KEY).encrypt(
            _KAT_VALUE_NONCE, _KAT_PLAINTEXT, _KAT_VALUE_AAD
        )
        assert header + _KAT_KEY_NONCE + sealed_key == _KAT_LOCKED_KEY
        assert header + _KAT_VALUE_NONCE + sealed_value == _KAT_VALUE

    def test_locking_a_data_key_gives_the_vector(self) -> None:
        master = FileMasterKey(_KAT_MASTER, nonce_source=_fixed(_KAT_KEY_NONCE))
        assert master.wrap(_KAT_DATA_KEY, _KAT_VERSION) == _KAT_LOCKED_KEY
        assert master.unwrap(_KAT_LOCKED_KEY, _KAT_VERSION) == _KAT_DATA_KEY

    def test_encrypting_a_value_gives_the_vector(self) -> None:
        ring = ColumnKeyRing(
            FileMasterKey(_KAT_MASTER),
            {_KAT_VERSION: _KAT_LOCKED_KEY},
            nonce_source=_fixed(_KAT_VALUE_NONCE),
        )
        value = ring.encrypt(_KAT_PLAINTEXT, table=_KAT_TABLE, column=_KAT_COLUMN, row_id=_KAT_ROW)
        assert value == _KAT_VALUE

    def test_the_vector_decrypts(self) -> None:
        ring = ColumnKeyRing(FileMasterKey(_KAT_MASTER), {_KAT_VERSION: _KAT_LOCKED_KEY})
        assert (
            ring.decrypt(_KAT_VALUE, table=_KAT_TABLE, column=_KAT_COLUMN, row_id=_KAT_ROW)
            == _KAT_PLAINTEXT
        )


# ---------------------------------------------------------------------------
# Bound to its table, column and row
# ---------------------------------------------------------------------------


@pytest.fixture
def ring() -> ColumnKeyRing:
    master = FileMasterKey(os.urandom(KEY_BYTES))
    return ColumnKeyRing(master, {1: new_data_key(master, 1)})


class TestBoundToItsPlace:
    def test_a_value_round_trips_in_its_own_row(self, ring: ColumnKeyRing) -> None:
        value = ring.encrypt(b"secret", table="t", column="c", row_id="1")
        assert ring.decrypt(value, table="t", column="c", row_id="1") == b"secret"

    def test_an_empty_value_round_trips(self, ring: ColumnKeyRing) -> None:
        value = ring.encrypt(b"", table="t", column="c", row_id="1")
        assert ring.decrypt(value, table="t", column="c", row_id="1") == b""

    @pytest.mark.parametrize(
        ("table", "column", "row_id"),
        [
            ("t", "c", "2"),  # another row
            ("t", "d", "1"),  # another column
            ("u", "c", "1"),  # another table
        ],
    )
    def test_a_value_copied_elsewhere_fails_to_decrypt(
        self, ring: ColumnKeyRing, table: str, column: str, row_id: str
    ) -> None:
        value = ring.encrypt(b"secret", table="t", column="c", row_id="1")
        with pytest.raises(ColumnEncryptionError):
            ring.decrypt(value, table=table, column=column, row_id=row_id)

    def test_a_value_copied_to_another_composite_row_fails(self, ring: ColumnKeyRing) -> None:
        value = ring.encrypt(b"k", table="t", column="c", row_id=("__admin__", "openai"))
        for other in [("__admin__", "anthropic"), ("alice", "openai"), ("openai", "__admin__")]:
            with pytest.raises(ColumnEncryptionError):
                ring.decrypt(value, table="t", column="c", row_id=other)

    def test_the_length_prefixes_keep_split_points_apart(self, ring: ColumnKeyRing) -> None:
        value = ring.encrypt(b"k", table="t", column="c", row_id=("ab", "c"))
        for other in [("a", "bc"), ("abc",), "abc", ("ab", "c", "")]:
            with pytest.raises(ColumnEncryptionError):
                ring.decrypt(value, table="t", column="c", row_id=other)

    def test_a_name_and_a_row_id_cannot_trade_bytes(self, ring: ColumnKeyRing) -> None:
        value = ring.encrypt(b"k", table="ab", column="c", row_id="d")
        with pytest.raises(ColumnEncryptionError):
            ring.decrypt(value, table="a", column="bc", row_id="d")

    def test_a_single_id_is_the_one_part_tuple(self, ring: ColumnKeyRing) -> None:
        value = ring.encrypt(b"k", table="t", column="c", row_id="42")
        assert ring.decrypt(value, table="t", column="c", row_id=("42",)) == b"k"

    def test_a_failure_never_names_the_row_or_the_value(self, ring: ColumnKeyRing) -> None:
        value = ring.encrypt(b"top-secret", table="users", column="vault", row_id="alice")
        with pytest.raises(ColumnEncryptionError) as caught:
            ring.decrypt(value, table="users", column="vault", row_id="mallory")
        text = str(caught.value)
        assert "users.vault" in text
        for leaked in ("alice", "mallory", "top-secret", value.hex()):
            assert leaked not in text
        assert caught.value.__cause__ is None
        assert caught.value.__suppress_context__


# ---------------------------------------------------------------------------
# Tampering
# ---------------------------------------------------------------------------


class TestTamperedValues:
    def test_every_altered_byte_fails(self, ring: ColumnKeyRing) -> None:
        value = ring.encrypt(b"secret value", table="t", column="c", row_id="1")
        for position in range(len(value)):
            altered = bytearray(value)
            altered[position] ^= 0x01
            with pytest.raises(ColumnEncryptionError):
                ring.decrypt(bytes(altered), table="t", column="c", row_id="1")

    @pytest.mark.parametrize("cut", [1, 16, 17])
    def test_a_truncated_value_fails(self, ring: ColumnKeyRing, cut: int) -> None:
        value = ring.encrypt(b"secret value", table="t", column="c", row_id="1")
        with pytest.raises(ColumnEncryptionError):
            ring.decrypt(value[:-cut], table="t", column="c", row_id="1")

    @pytest.mark.parametrize("junk", [b"", b"\x01", b"\x01\x00\x00\x00\x01" + bytes(27)])
    def test_a_value_too_short_to_hold_a_tag_fails(self, ring: ColumnKeyRing, junk: bytes) -> None:
        with pytest.raises(ColumnEncryptionError, match="malformed"):
            ring.decrypt(junk, table="t", column="c", row_id="1")

    def test_an_extended_value_fails(self, ring: ColumnKeyRing) -> None:
        value = ring.encrypt(b"secret value", table="t", column="c", row_id="1")
        with pytest.raises(ColumnEncryptionError):
            ring.decrypt(value + b"\x00", table="t", column="c", row_id="1")

    def test_an_unknown_format_fails(self, ring: ColumnKeyRing) -> None:
        value = ring.encrypt(b"secret", table="t", column="c", row_id="1")
        with pytest.raises(ColumnEncryptionError, match="unknown format"):
            ring.decrypt(b"\x02" + value[1:], table="t", column="c", row_id="1")

    def test_a_value_under_an_unknown_version_fails(self, ring: ColumnKeyRing) -> None:
        value = ring.encrypt(b"secret", table="t", column="c", row_id="1")
        relabelled = value[:1] + (2).to_bytes(4, "big") + value[5:]
        with pytest.raises(ColumnEncryptionError, match="unknown data-key version"):
            ring.decrypt(relabelled, table="t", column="c", row_id="1")


# ---------------------------------------------------------------------------
# Data keys and the master key
# ---------------------------------------------------------------------------


class TestDataKeys:
    def test_a_wrong_master_key_refuses_the_key_ring(self) -> None:
        locked = new_data_key(FileMasterKey(os.urandom(KEY_BYTES)), 1)
        with pytest.raises(ColumnEncryptionError, match="data key could not be opened"):
            ColumnKeyRing(FileMasterKey(os.urandom(KEY_BYTES)), {1: locked})

    def test_a_data_key_moved_to_another_version_fails(self) -> None:
        master = FileMasterKey(os.urandom(KEY_BYTES))
        locked = new_data_key(master, 1)
        with pytest.raises(ColumnEncryptionError, match="version mismatch"):
            ColumnKeyRing(master, {2: locked})
        relabelled = locked[:1] + (2).to_bytes(4, "big") + locked[5:]
        with pytest.raises(ColumnEncryptionError, match="wrong master key or altered"):
            ColumnKeyRing(master, {2: relabelled})

    def test_every_altered_byte_of_a_locked_key_fails(self) -> None:
        master = FileMasterKey(os.urandom(KEY_BYTES))
        locked = new_data_key(master, 1)
        for position in range(len(locked)):
            altered = bytearray(locked)
            altered[position] ^= 0x01
            with pytest.raises(ColumnEncryptionError):
                master.unwrap(bytes(altered), 1)

    @pytest.mark.parametrize("cut", [1, 48])
    def test_a_truncated_locked_key_fails(self, cut: int) -> None:
        master = FileMasterKey(os.urandom(KEY_BYTES))
        with pytest.raises(ColumnEncryptionError, match="malformed"):
            master.unwrap(new_data_key(master, 1)[:-cut], 1)

    def test_no_data_key_refuses_the_key_ring(self) -> None:
        with pytest.raises(ColumnEncryptionError):
            ColumnKeyRing(FileMasterKey(os.urandom(KEY_BYTES)), {})

    def test_the_locked_form_does_not_hold_the_data_key(self) -> None:
        data_key = os.urandom(KEY_BYTES)
        locked = FileMasterKey(os.urandom(KEY_BYTES)).wrap(data_key, 1)
        assert data_key not in locked

    def test_new_data_keys_are_fresh(self) -> None:
        master = FileMasterKey(os.urandom(KEY_BYTES))
        keys = {master.unwrap(new_data_key(master, 1), 1) for _ in range(20)}
        assert len(keys) == 20

    @pytest.mark.parametrize("version", [0, -1, 2**32, True])
    def test_a_version_out_of_range_is_refused(self, version: int) -> None:
        master = FileMasterKey(os.urandom(KEY_BYTES))
        with pytest.raises((ValueError, TypeError)):
            new_data_key(master, version)

    @pytest.mark.parametrize("size", [0, 16, 31, 33])
    def test_a_master_key_of_the_wrong_size_is_refused(self, size: int) -> None:
        with pytest.raises(ConfigurationError):
            FileMasterKey(bytes(size))

    def test_nothing_shows_a_key(self) -> None:
        master_bytes = os.urandom(KEY_BYTES)
        master = FileMasterKey(master_bytes)
        data_key = os.urandom(KEY_BYTES)
        ring = ColumnKeyRing(master, {3: master.wrap(data_key, 3)})
        for text in (repr(master), str(master), repr(ring), str(ring)):
            assert master_bytes.hex() not in text
            assert data_key.hex() not in text
        assert repr(ring) == "ColumnKeyRing(versions=[3], active=3)"
        assert not hasattr(master, "__dict__")
        assert not hasattr(ring, "__dict__")


class TestRotation:
    def test_new_values_use_the_highest_version_and_old_ones_still_open(self) -> None:
        master = FileMasterKey(os.urandom(KEY_BYTES))
        first = new_data_key(master, 1)
        old_value = ColumnKeyRing(master, {1: first}).encrypt(
            b"old", table="t", column="c", row_id="1"
        )
        ring = ColumnKeyRing(master, {1: first, 2: new_data_key(master, 2)})
        assert ring.active_version == 2
        new_value = ring.encrypt(b"new", table="t", column="c", row_id="1")
        assert new_value[1:5] == (2).to_bytes(4, "big")
        assert ring.decrypt(old_value, table="t", column="c", row_id="1") == b"old"
        assert ring.decrypt(new_value, table="t", column="c", row_id="1") == b"new"


class TestNonces:
    def test_every_write_uses_a_fresh_nonce(self, ring: ColumnKeyRing) -> None:
        values = [ring.encrypt(b"same", table="t", column="c", row_id="1") for _ in range(50)]
        assert len({value[5 : 5 + NONCE_BYTES] for value in values}) == 50
        assert len(set(values)) == 50

    def test_a_short_nonce_source_is_refused(self) -> None:
        master = FileMasterKey(os.urandom(KEY_BYTES))
        ring = ColumnKeyRing(
            master, {1: new_data_key(master, 1)}, nonce_source=lambda size: bytes(size - 1)
        )
        with pytest.raises(ColumnEncryptionError):
            ring.encrypt(b"x", table="t", column="c", row_id="1")


class TestCallerMistakes:
    @pytest.mark.parametrize("name", ["", "T", "1t", "t-c", "t c", "t;drop", "x" * 64, "tä"])
    def test_a_name_that_is_not_an_identifier_is_refused(
        self, ring: ColumnKeyRing, name: str
    ) -> None:
        with pytest.raises(ValueError):
            ring.encrypt(b"x", table=name, column="c", row_id="1")
        with pytest.raises(ValueError):
            ring.decrypt(b"x" * 40, table="t", column=name, row_id="1")

    @pytest.mark.parametrize("row_id", [(), ("a", 1), 1, b"1", ["1"]])
    def test_a_row_id_that_is_not_text_is_refused(
        self, ring: ColumnKeyRing, row_id: object
    ) -> None:
        with pytest.raises(ValueError):
            ring.encrypt(b"x", table="t", column="c", row_id=row_id)  # type: ignore[arg-type]

    def test_a_text_plaintext_is_refused(self, ring: ColumnKeyRing) -> None:
        with pytest.raises(TypeError):
            ring.encrypt("x", table="t", column="c", row_id="1")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The master-key file: a missing or bad key refuses to start
# ---------------------------------------------------------------------------

_SECRET_LOOKING = "correct-horse-battery-staple-not-a-hex-key"  # pragma: allowlist secret


class TestMasterKeyFile:
    def test_the_create_secrets_format_loads(self, tmp_path: Path) -> None:
        """``openssl rand -hex 32`` and a newline, as ``deploy/create-secrets.sh`` writes."""
        key = os.urandom(KEY_BYTES)
        path = tmp_path / "column_master_key"
        path.write_text(key.hex() + "\n")
        master = load_master_key(path)
        locked = master.wrap(bytes(KEY_BYTES), 1)
        assert FileMasterKey(key).unwrap(locked, 1) == bytes(KEY_BYTES)

    def test_upper_case_hex_and_surrounding_whitespace_load(self, tmp_path: Path) -> None:
        key = os.urandom(KEY_BYTES)
        path = tmp_path / "key"
        path.write_text("  " + key.hex().upper() + "\r\n")
        locked = load_master_key(path).wrap(bytes(KEY_BYTES), 1)
        assert FileMasterKey(key).unwrap(locked, 1) == bytes(KEY_BYTES)

    def test_a_missing_file_refuses(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match="missing"):
            load_master_key(tmp_path / "absent")

    @pytest.mark.parametrize(
        "content",
        [
            "",
            "\n",
            "   \n\t",
            "ab" * 31 + "a",  # 63 characters
            "ab" * 32 + "a",  # 65 characters
            "ab" * 33,  # 66 characters
            "zz" * 32,  # not hexadecimal
            "ab" * 16 + " " + "ab" * 16,  # a space inside
            "0x" + "ab" * 31,
            _SECRET_LOOKING,
            "ab" * 32 + "\n" + "cd" * 32,  # two keys
            "ab" * 32 + "\n" * 300,  # oversized
        ],
    )
    def test_a_malformed_file_refuses_without_quoting_it(
        self, tmp_path: Path, content: str
    ) -> None:
        path = tmp_path / "key"
        path.write_text(content)
        with pytest.raises(ConfigurationError) as caught:
            load_master_key(path)
        text = str(caught.value)
        assert _SECRET_LOOKING not in text
        assert not re.search(r"[0-9a-fA-F]{8}", text)

    def test_non_ascii_content_refuses(self, tmp_path: Path) -> None:
        path = tmp_path / "key"
        path.write_bytes(("é" * 32).encode())
        with pytest.raises(ConfigurationError, match="64 hexadecimal characters"):
            load_master_key(path)

    def test_a_directory_refuses(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match="not a regular file"):
            load_master_key(tmp_path)

    def test_a_named_pipe_refuses_without_waiting(self, tmp_path: Path) -> None:
        path = tmp_path / "fifo"
        os.mkfifo(path)
        outcome: list[BaseException] = []

        def load() -> None:
            try:
                load_master_key(path)
            except BaseException as exc:  # recorded for the assertion below
                outcome.append(exc)

        worker = threading.Thread(target=load, daemon=True)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive(), "loading the master key waited on a pipe"
        assert len(outcome) == 1
        assert isinstance(outcome[0], ConfigurationError)
        assert "not a regular file" in str(outcome[0])

    @pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
    def test_an_unreadable_file_refuses(self, tmp_path: Path) -> None:
        path = tmp_path / "key"
        path.write_text(os.urandom(KEY_BYTES).hex())
        path.chmod(0)
        with pytest.raises(ConfigurationError, match="cannot be read"):
            load_master_key(path)


# ---------------------------------------------------------------------------
# Never pgcrypto
# ---------------------------------------------------------------------------

_PGCRYPTO = re.compile(
    r"\bpgp_(?:sym|pub)_(?:en|de)crypt|\bCREATE\s+EXTENSION\s+(?:IF\s+NOT\s+EXISTS\s+)?\"?pgcrypto",
    re.IGNORECASE,
)


def test_nothing_encrypts_inside_sql() -> None:
    """Column values are encrypted in the app, never by ``pgcrypto`` (D61)."""
    roots = [_REPO / "src", _REPO / "deploy"]
    offenders = [
        str(path.relative_to(_REPO))
        for root in roots
        for path in root.rglob("*")
        if path.suffix in {".py", ".sql", ".sh"}
        and path.is_file()
        and _PGCRYPTO.search(path.read_text(errors="replace"))
    ]
    assert offenders == []
