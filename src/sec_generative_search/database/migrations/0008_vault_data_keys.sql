-- Version 8 (D8, D11, D61; WI-2.6): each person has a random data key that encrypts their
-- vault. The server holds only locked copies of it. The formats of the blobs, each of
-- which starts with its version, are in core/vault_formats.py.

-- Until now a vault was locked with the password itself, in the browser, so nobody can
-- convert one here. An account from before this version keeps its name and role, and gets
-- a new password and an empty vault through `sec-rag account recover`.
DELETE FROM sessions;
DELETE FROM password_credentials;

-- The nonce is part of the blob from here on.
ALTER TABLE users DROP COLUMN vault_iv;
UPDATE users SET ciphertext_vault = NULL;
ALTER TABLE users
    ADD CHECK (octet_length(ciphertext_vault) >= 29 AND get_byte(ciphertext_vault, 0) = 1),
    -- A further copy of the data key, locked with the organisation's public key. NULL
    -- unless the organisation-recoverable mode is on (D134).
    ADD COLUMN escrow_data_key bytea
        CHECK (octet_length(escrow_data_key) >= 417 AND get_byte(escrow_data_key, 0) = 1);

ALTER TABLE password_credentials
    -- The data key, locked with a key made from the password. It belongs to this way of
    -- signing in; single sign-on would bring a copy of its own. The app encrypts the copy
    -- (61 bytes) once more with the column key (33 more, core/envelope.py): beside the
    -- salt it would let whoever has this table test passwords without the pepper.
    ADD COLUMN locked_data_key bytea NOT NULL
        CHECK (octet_length(locked_data_key) = 94 AND get_byte(locked_data_key, 0) = 1),
    -- Which pepper auth_hash was made with.
    ADD COLUMN pepper_version integer NOT NULL CHECK (pepper_version >= 1);

-- Every session has a piece. It goes with the row, so ending a session ends the unlock.
ALTER TABLE sessions
    ALTER COLUMN vault_unlock SET NOT NULL,
    ADD CHECK (octet_length(vault_unlock) = 32);
