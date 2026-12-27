"""The column-encryption keys of this installation (D6, D61; WI-1.4).

The master key is a secret file (``DB_COLUMN_MASTER_KEY_FILE``).  The data keys
live in ``column_data_keys``, each locked by the master key.  Every process
that opens the database opens the key ring once, at start, and refuses to
start without the master key: a stored provider key is never written or read
in plaintext, and there is no fallback.

The first process to start on an empty table adds data key version 1.  Two
processes starting at once cannot both add it: the insert does nothing on a
conflict, and each then reads the one stored key.  Later versions come from
rotation (``installer keys rotate``, step 7), never from here.
"""

from __future__ import annotations

import threading
from pathlib import Path

import psycopg

from sec_generative_search.config.settings import DatabaseSettings, get_settings
from sec_generative_search.core.envelope import (
    ColumnKeyRing,
    MasterKey,
    load_master_key,
    new_data_key,
)
from sec_generative_search.core.exceptions import ConfigurationError
from sec_generative_search.core.logging import get_logger
from sec_generative_search.database.postgres import PostgresPool, database_error

__all__ = [
    "FIRST_DATA_KEY_VERSION",
    "load_column_master_key",
    "open_key_ring",
    "process_key_ring",
]

logger = get_logger(__name__)

FIRST_DATA_KEY_VERSION = 1


def load_column_master_key(settings: DatabaseSettings) -> MasterKey:
    """The master key from ``DB_COLUMN_MASTER_KEY_FILE``, or refuse to start.

    No message carries the file's content or path.
    """
    if not settings.column_master_key_file:
        raise ConfigurationError(
            "Column encryption has no master key: set DB_COLUMN_MASTER_KEY_FILE.",
            details=(
                "The stored provider keys and the vaults' password-locked keys are encrypted "
                "under it; the process refuses to start without it. "
                "deploy/create-secrets.sh makes the file."
            ),
        )
    return load_master_key(Path(settings.column_master_key_file))


def open_key_ring(pool: PostgresPool, master: MasterKey) -> ColumnKeyRing:
    """Every stored data key, opened with *master*; adds version 1 to an empty table.

    Refuses (:class:`ColumnEncryptionError`) when a stored key does not open
    under *master*: the wrong master key file.
    """
    try:
        with pool.connection() as conn:
            rows = conn.execute("SELECT version, locked FROM column_data_keys").fetchall()
            if not rows:
                conn.execute(
                    "INSERT INTO column_data_keys (version, locked) VALUES (%s, %s) "
                    "ON CONFLICT (version) DO NOTHING",
                    (FIRST_DATA_KEY_VERSION, new_data_key(master, FIRST_DATA_KEY_VERSION)),
                )
                conn.commit()
                rows = conn.execute("SELECT version, locked FROM column_data_keys").fetchall()
    except psycopg.Error as exc:
        raise database_error("The column-encryption data keys could not be read.", exc) from None
    ring = ColumnKeyRing(master, {int(version): bytes(locked) for version, locked in rows})
    logger.info("Column encryption: data key version %d active", ring.active_version)
    return ring


_process_ring: tuple[PostgresPool, ColumnKeyRing] | None = None
_process_ring_lock = threading.Lock()


def process_key_ring(pool: PostgresPool, settings: DatabaseSettings | None = None) -> ColumnKeyRing:
    """The key ring for *pool*'s database, opened once per pool: at the API's start, or
    when a command first needs it.

    Refuses to start without the master key file (:func:`load_column_master_key`).
    """
    global _process_ring
    with _process_ring_lock:
        if _process_ring is None or _process_ring[0] is not pool:
            master = load_column_master_key(settings or get_settings().database)
            _process_ring = (pool, open_key_ring(pool, master))
        return _process_ring[1]
