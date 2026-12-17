"""Envelope encryption for column values (D6, D61; WI-1.3).

Each value is encrypted with AES-256-GCM under a data key, and each data key is
stored locked by the master key, which lives outside the database.  Rotating
the master key re-locks a few small data keys, not every row.

- The master key is a secret file (D5) holding 64 hexadecimal characters, as
  ``deploy/create-secrets.sh`` writes them.  On the customer's own servers it
  stays a file.  From step 3, an installation in a public cloud may choose that
  cloud's key service instead, by the key-storage setting (D47, D121); the
  adapters implement :class:`MasterKey`.
- Every value carries its data key's version, so new writes can move to a new
  version while old rows still open (``installer keys rotate``, step 7).
- Every value is bound to its table, column and row id as associated data, so a
  value copied into another row, column or table fails to decrypt.
- This module writes no SQL and reads no environment.  The caller stores the
  locked data keys and the values (``bytea``); never ``pgcrypto``, never a key
  in SQL text.

Formats, all integers big-endian (the known-answer vectors in
``tests/core/test_envelope.py`` lock them):

- A locked data key: ``format (1 byte, 1) ‖ version (4 bytes) ‖ nonce (12) ‖
  AES-256-GCM(master key, data key) (32 + 16-byte tag)``, with associated data
  ``b"sec-gs/data-key/v1" ‖ 0x00 ‖ format ‖ version``.
- A value: ``format (1 byte, 1) ‖ data-key version (4 bytes) ‖ nonce (12) ‖
  AES-256-GCM(data key, plaintext) (+ 16-byte tag)``, with associated data
  ``b"sec-gs/column-value/v1" ‖ 0x00 ‖ format ‖ version ‖ field(table) ‖
  field(column) ‖ part count (2 bytes) ‖ field(part) …``, where
  ``field(x) = length (4 bytes) ‖ UTF-8 bytes of x``.  The length prefixes keep
  ``("ab", "c")`` and ``("a", "bc")`` apart.

Errors name the table and column at most, never the row id, the value or a
key (rule C).  Nonces are random, 12 bytes, fresh for every write.
"""

from __future__ import annotations

import os
import re
import stat
import struct
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, Protocol

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from sec_generative_search.core.exceptions import ColumnEncryptionError, ConfigurationError

__all__ = [
    "DATA_KEY_DOMAIN",
    "FORMAT_VERSION",
    "KEY_BYTES",
    "MAX_KEY_VERSION",
    "NONCE_BYTES",
    "VALUE_DOMAIN",
    "ColumnKeyRing",
    "FileMasterKey",
    "MasterKey",
    "NonceSource",
    "RowId",
    "load_master_key",
    "new_data_key",
]

FORMAT_VERSION: Final = 1
KEY_BYTES: Final = 32
NONCE_BYTES: Final = 12
MAX_KEY_VERSION: Final = 0xFFFF_FFFF
DATA_KEY_DOMAIN: Final = b"sec-gs/data-key/v1"
VALUE_DOMAIN: Final = b"sec-gs/column-value/v1"

_TAG_BYTES: Final = 16
_HEADER: Final = struct.Struct(">BI")
_PREFIX_BYTES: Final = _HEADER.size + NONCE_BYTES
_LOCKED_KEY_BYTES: Final = _PREFIX_BYTES + KEY_BYTES + _TAG_BYTES
_MAX_PARTS: Final = 0xFFFF
# The file holds 64 hexadecimal characters and a newline; anything much
# longer is not a master key.
_MASTER_KEY_FILE_LIMIT: Final = 256
_HEX_KEY: Final = re.compile(rb"[0-9a-fA-F]{64}")
# Table and column names come from the code, never from a request.
_NAME: Final = re.compile(r"[a-z_][a-z0-9_]{0,62}")

NonceSource = Callable[[int], bytes]
"""Returns that many random bytes; :func:`os.urandom` unless a test pins it."""

RowId = str | tuple[str, ...]
"""A row's id as text; a composite key is a tuple of its parts, in key order."""


class MasterKey(Protocol):
    """Locks and opens data keys: the file master key now, a cloud key service from step 3."""

    def wrap(self, data_key: bytes, version: int) -> bytes:
        """Lock *data_key*, bound to *version*."""
        ...

    def unwrap(self, locked: bytes, version: int) -> bytes:
        """Open a data key locked for *version*; raise :class:`ColumnEncryptionError`."""
        ...


def _check_version(version: int) -> None:
    if isinstance(version, bool) or not isinstance(version, int):
        raise TypeError("a data key's version is an int")
    if not 1 <= version <= MAX_KEY_VERSION:
        raise ValueError(f"a data key's version is between 1 and {MAX_KEY_VERSION}")


def _nonce(source: NonceSource) -> bytes:
    nonce = source(NONCE_BYTES)
    if len(nonce) != NONCE_BYTES:
        raise ColumnEncryptionError("the nonce source returned the wrong number of bytes")
    return nonce


class FileMasterKey:
    """The master key from a secret file (D5): AES-256-GCM over each data key."""

    __slots__ = ("_aead", "_nonce_source")

    def __init__(self, key: bytes, *, nonce_source: NonceSource = os.urandom) -> None:
        if len(key) != KEY_BYTES:
            raise ConfigurationError(f"The column master key must be {KEY_BYTES} bytes.")
        self._aead = AESGCM(key)
        self._nonce_source = nonce_source

    def __repr__(self) -> str:
        return "FileMasterKey(<redacted>)"

    @staticmethod
    def _associated_data(version: int) -> bytes:
        return DATA_KEY_DOMAIN + b"\x00" + _HEADER.pack(FORMAT_VERSION, version)

    def wrap(self, data_key: bytes, version: int) -> bytes:
        _check_version(version)
        if len(data_key) != KEY_BYTES:
            raise ValueError(f"a data key is {KEY_BYTES} bytes")
        nonce = _nonce(self._nonce_source)
        sealed = self._aead.encrypt(nonce, data_key, self._associated_data(version))
        return _HEADER.pack(FORMAT_VERSION, version) + nonce + sealed

    def unwrap(self, locked: bytes, version: int) -> bytes:
        _check_version(version)
        if len(locked) != _LOCKED_KEY_BYTES:
            raise ColumnEncryptionError("A data key could not be opened.", "malformed")
        form, stored_version = _HEADER.unpack_from(locked)
        if form != FORMAT_VERSION:
            raise ColumnEncryptionError("A data key could not be opened.", "unknown format")
        if stored_version != version:
            raise ColumnEncryptionError("A data key could not be opened.", "version mismatch")
        nonce = locked[_HEADER.size : _PREFIX_BYTES]
        try:
            return self._aead.decrypt(nonce, locked[_PREFIX_BYTES:], self._associated_data(version))
        except InvalidTag:
            raise ColumnEncryptionError(
                "A data key could not be opened.", "wrong master key or altered"
            ) from None


def load_master_key(path: Path) -> FileMasterKey:
    """Read the master key from its secret file, or refuse.

    The file holds 64 hexadecimal characters; surrounding whitespace (the
    newline ``create-secrets.sh`` writes) is ignored.  A missing, unreadable,
    empty or malformed file raises :class:`ConfigurationError`, whose message
    never quotes the file's content.
    """
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        raise ConfigurationError("The column master key file is missing.") from None
    except OSError as exc:
        raise ConfigurationError(
            "The column master key file cannot be read.", type(exc).__name__
        ) from None
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ConfigurationError("The column master key file is not a regular file.")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            raw = handle.read(_MASTER_KEY_FILE_LIMIT + 1)
    except OSError as exc:
        raise ConfigurationError(
            "The column master key file cannot be read.", type(exc).__name__
        ) from None
    finally:
        os.close(descriptor)
    text = raw.strip()
    if not text:
        raise ConfigurationError("The column master key file is empty.")
    if len(raw) > _MASTER_KEY_FILE_LIMIT or not _HEX_KEY.fullmatch(text):
        raise ConfigurationError("The column master key file must hold 64 hexadecimal characters.")
    return FileMasterKey(bytes.fromhex(text.decode("ascii")))


def new_data_key(master: MasterKey, version: int) -> bytes:
    """A fresh random data key for *version*, returned only in its locked form."""
    _check_version(version)
    return master.wrap(os.urandom(KEY_BYTES), version)


def _field(value: bytes) -> bytes:
    return struct.pack(">I", len(value)) + value


def _place(table: str, column: str, row_id: RowId) -> bytes:
    """The value's table, column and row id, encoded for its associated data."""
    for name in (table, column):
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError("a table or column name is a lower-case SQL identifier")
    parts = (row_id,) if isinstance(row_id, str) else row_id
    if (
        not isinstance(parts, tuple)
        or not 1 <= len(parts) <= _MAX_PARTS
        or not all(isinstance(part, str) for part in parts)
    ):
        raise ValueError("a row id is a string or a non-empty tuple of strings")
    return b"".join(
        (
            _field(table.encode()),
            _field(column.encode()),
            struct.pack(">H", len(parts)),
            *(_field(part.encode()) for part in parts),
        )
    )


def _value_associated_data(version: int, place: bytes) -> bytes:
    return VALUE_DOMAIN + b"\x00" + _HEADER.pack(FORMAT_VERSION, version) + place


class ColumnKeyRing:
    """The opened data keys: encrypts under the highest version, decrypts under any.

    Built from every locked data key the caller holds, keyed by version.  Each
    key is opened here, so a wrong or missing master key refuses at start, not
    at the first read.
    """

    __slots__ = ("_active", "_keys", "_nonce_source")

    def __init__(
        self,
        master: MasterKey,
        locked_keys: Mapping[int, bytes],
        *,
        nonce_source: NonceSource = os.urandom,
    ) -> None:
        if not locked_keys:
            raise ColumnEncryptionError("There is no data key to open.")
        keys: dict[int, AESGCM] = {}
        for version, locked in locked_keys.items():
            _check_version(version)
            data_key = master.unwrap(locked, version)
            if len(data_key) != KEY_BYTES:
                raise ColumnEncryptionError("A data key could not be opened.", "wrong length")
            keys[version] = AESGCM(data_key)
        self._keys = keys
        self._active = max(keys)
        self._nonce_source = nonce_source

    def __repr__(self) -> str:
        return f"ColumnKeyRing(versions={sorted(self._keys)}, active={self._active})"

    @property
    def active_version(self) -> int:
        """The version new values are written under."""
        return self._active

    def encrypt(self, plaintext: bytes, *, table: str, column: str, row_id: RowId) -> bytes:
        """Encrypt *plaintext* for one row's column, under the active data key."""
        if not isinstance(plaintext, bytes):
            raise TypeError("the plaintext is bytes")
        place = _place(table, column, row_id)
        version = self._active
        nonce = _nonce(self._nonce_source)
        sealed = self._keys[version].encrypt(
            nonce, plaintext, _value_associated_data(version, place)
        )
        return _HEADER.pack(FORMAT_VERSION, version) + nonce + sealed

    def decrypt(self, value: bytes, *, table: str, column: str, row_id: RowId) -> bytes:
        """Decrypt a value read from *table*.*column* of the row *row_id*.

        Raises :class:`ColumnEncryptionError` when the value is malformed,
        names an unknown version, was altered, or belongs to another place.
        """
        # Checked first, so a bad name or row id is a caller's bug, never a
        # decryption failure.
        place = _place(table, column, row_id)
        failed = f"A {table}.{column} value could not be decrypted."
        if not isinstance(value, bytes) or len(value) < _PREFIX_BYTES + _TAG_BYTES:
            raise ColumnEncryptionError(failed, "malformed")
        form, version = _HEADER.unpack_from(value)
        if form != FORMAT_VERSION:
            raise ColumnEncryptionError(failed, "unknown format")
        aead = self._keys.get(version)
        if aead is None:
            raise ColumnEncryptionError(failed, "unknown data-key version")
        nonce = value[_HEADER.size : _PREFIX_BYTES]
        try:
            return aead.decrypt(
                nonce, value[_PREFIX_BYTES:], _value_associated_data(version, place)
            )
        except InvalidTag:
            raise ColumnEncryptionError(failed, "altered, or from another row") from None
