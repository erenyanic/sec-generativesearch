"""The formats of the browser's encrypted blobs, as far as the server knows them (WI-2.6).

The browser encrypts (``frontend/src/lib/vault-crypto.ts``); the server stores what
it is given and can open none of it.  This module checks that a blob has a format
the product knows before it is stored, and holds the organisation's *public*
recovery key.  Each person has one random 256-bit data key (D11), which encrypts
their vault and their chats (D10).  The copies of it are locked in three ways:

- **password copy** (``password_credentials.locked_data_key``): with the key derived
  from the password.  A password change replaces only this.  ``UserStore``
  column-encrypts it on top;
- **browser copy** (the browser's own database, never sent here): with the random
  piece on the session's row (``sessions.vault_unlock``), so it is useless once the
  session has ended (D8);
- **escrow copy** (``users.escrow_data_key``): with the organisation's public key, only
  in the organisation-recoverable mode (D61, D134).

Formats, version 1.  Each blob starts with its version byte; a changed format is a
new version, never an edit of this one.  The known-answer vectors in
``frontend/tests/fixtures/vault-vectors.json`` lock them for both languages (D115):

- the vault, the password copy and the browser copy: ``01 ‖ nonce (12) ‖
  AES-256-GCM(key, plaintext) (+ 16-byte tag)``, with associated data
  ``domain ‖ 00 ‖ 01``.  The domains are ``sec-gs/vault/v1``,
  ``sec-gs/vault-key/password/v1`` and ``sec-gs/vault-key/browser/v1``, so no blob
  opens as another kind;
- a chat turn, two blobs with the data key: the same, but the associated data goes on
  with ``conversation ID (16) ‖ turn ID (16)``, so no blob opens in another place.  The
  question (``sec-gs/chat/question/v1``) is its text in UTF-8, the answer
  (``sec-gs/chat/answer/v1``) a JSON object;
- the escrow copy: ``01 ‖ SHA-256 of the public key's SPKI (32) ‖ RSA-OAEP(public key,
  data key)`` with SHA-256 and the label ``sec-gs/vault-key/escrow/v1 ‖ 00 ‖ 01``.
  The hash says which private key opens it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_pem_public_key,
)

from sec_generative_search.core.exceptions import ConfigurationError
from sec_generative_search.core.security import secure_compare

__all__ = [
    "FORMAT_VERSION",
    "LOCKED_DATA_KEY_BYTES",
    "MAX_CHAT_ANSWER_BYTES",
    "MAX_CHAT_QUESTION_BYTES",
    "MAX_VAULT_BYTES",
    "UNLOCK_PIECE_BYTES",
    "RecoveryPublicKey",
    "is_chat_answer",
    "is_chat_question",
    "is_locked_data_key",
    "is_vault",
    "load_recovery_public_key",
    "vault_nonce",
]

FORMAT_VERSION: Final = 1

_NONCE_BYTES: Final = 12
_TAG_BYTES: Final = 16
_KEY_BYTES: Final = 32
_FINGERPRINT_BYTES: Final = 32

#: The largest vault the server stores.
MAX_VAULT_BYTES: Final = 48 * 1024

#: The largest question and answer of a chat turn the server stores.  The answer carries
#: the cited passages; the browser shortens those that do not fit.
MAX_CHAT_QUESTION_BYTES: Final = 4 * 1024
MAX_CHAT_ANSWER_BYTES: Final = 512 * 1024

#: A data key locked with AES-256-GCM: version, nonce, key and tag.
LOCKED_DATA_KEY_BYTES: Final = 1 + _NONCE_BYTES + _KEY_BYTES + _TAG_BYTES

#: The random piece on a session's row that opens the browser's copy.
UNLOCK_PIECE_BYTES: Final = 32

_MIN_RSA_BITS: Final = 3072
_MAX_RSA_BITS: Final = 8192
_PUBLIC_KEY_FILE_LIMIT: Final = 16 * 1024


def is_vault(blob: bytes) -> bool:
    """Whether *blob* has the shape of a vault in a known format."""
    return (
        1 + _NONCE_BYTES + _TAG_BYTES <= len(blob) <= MAX_VAULT_BYTES and blob[0] == FORMAT_VERSION
    )


def _is_chat_blob(blob: bytes, largest: int) -> bool:
    # At least one byte of text.
    return _NONCE_BYTES + _TAG_BYTES + 2 <= len(blob) <= largest and blob[0] == FORMAT_VERSION


def is_chat_question(blob: bytes) -> bool:
    """Whether *blob* has the shape of a chat question in a known format."""
    return _is_chat_blob(blob, MAX_CHAT_QUESTION_BYTES)


def is_chat_answer(blob: bytes) -> bool:
    """Whether *blob* has the shape of a chat answer in a known format."""
    return _is_chat_blob(blob, MAX_CHAT_ANSWER_BYTES)


def is_locked_data_key(blob: bytes) -> bool:
    """Whether *blob* has the shape of a password copy in a known format."""
    return len(blob) == LOCKED_DATA_KEY_BYTES and blob[0] == FORMAT_VERSION


def vault_nonce(blob: bytes) -> bytes:
    """The nonce of a vault: random and fresh for every write, so it names that write."""
    return blob[1 : 1 + _NONCE_BYTES]


@dataclass(frozen=True)
class RecoveryPublicKey:
    """The public half of the organisation's recovery key.  It locks and cannot open."""

    #: DER, as the browser's WebCrypto imports it.
    spki: bytes = field(repr=False)
    modulus_bytes: int

    @property
    def fingerprint(self) -> bytes:
        return hashlib.sha256(self.spki).digest()

    def made(self, blob: bytes) -> bool:
        """Whether *blob* has the shape of an escrow copy locked with this very key."""
        end = 1 + _FINGERPRINT_BYTES
        return (
            len(blob) == end + self.modulus_bytes
            and blob[0] == FORMAT_VERSION
            and secure_compare(blob[1:end], self.fingerprint)
        )


def load_recovery_public_key(path: Path) -> RecoveryPublicKey:
    """Read the organisation's public recovery key from a PEM file, or refuse.

    The private half must never be on the server, so a file that holds one is
    refused, even beside the public key.  No message quotes the path or the content.
    """
    name = "API_RECOVERY_PUBLIC_KEY_FILE"
    try:
        with path.open("rb") as handle:
            content = handle.read(_PUBLIC_KEY_FILE_LIMIT + 1)
    except OSError as exc:
        raise ConfigurationError(f"{name} cannot be read.", type(exc).__name__) from None
    if b"PRIVATE KEY" in content:
        raise ConfigurationError(
            f"{name} holds a private key. Remove it from this server: "
            "only the public half belongs here."
        )
    if len(content) > _PUBLIC_KEY_FILE_LIMIT:
        raise ConfigurationError(f"{name} is too large for a public key.")
    try:
        key = load_pem_public_key(content)
    except (ValueError, UnsupportedAlgorithm):
        raise ConfigurationError(f"{name} does not hold a public key in PEM format.") from None
    if not isinstance(key, RSAPublicKey) or not _MIN_RSA_BITS <= key.key_size <= _MAX_RSA_BITS:
        raise ConfigurationError(
            f"{name} must hold an RSA public key of {_MIN_RSA_BITS} to {_MAX_RSA_BITS} bits."
        )
    return RecoveryPublicKey(
        spki=key.public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo),
        modulus_bytes=(key.key_size + 7) // 8,
    )
