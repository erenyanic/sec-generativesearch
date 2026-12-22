-- Version 3 (D1, D11; WI-2.1): accounts carry a role, the password credential is kept
-- apart from the user record, and an invitation waits on the server until it is used.

-- An account that existed before roles is an ordinary user. No default stays behind:
-- every new account states its role.
ALTER TABLE users
    ADD COLUMN role text NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user'));
ALTER TABLE users ALTER COLUMN role DROP DEFAULT;

-- How a person proves who they are with a password. An account without a row here has no
-- password (D11's single sign-on seam). The lockout guards the password, so it is here.
CREATE TABLE password_credentials (
    user_id bigint PRIMARY KEY REFERENCES users (id) ON DELETE CASCADE,
    salt_m bytea NOT NULL,
    auth_hash bytea NOT NULL,
    kdf_algo text NOT NULL,
    pbkdf2_iterations integer NOT NULL,
    failed_login_count integer NOT NULL DEFAULT 0,
    locked_until timestamptz
);
INSERT INTO password_credentials
    (user_id, salt_m, auth_hash, kdf_algo, pbkdf2_iterations, failed_login_count, locked_until)
SELECT id, salt_m, auth_hash, kdf_algo, pbkdf2_iterations, failed_login_count, locked_until
FROM users;

-- The vault is locked with a key derived from the password, so an account without a
-- password has none. The enrolment state moves to pending_accounts.
ALTER TABLE users
    DROP COLUMN salt_m,
    DROP COLUMN auth_hash,
    DROP COLUMN kdf_algo,
    DROP COLUMN pbkdf2_iterations,
    DROP COLUMN failed_login_count,
    DROP COLUMN locked_until,
    DROP COLUMN must_enrol,
    DROP COLUMN enrolment_nonce,
    ALTER COLUMN ciphertext_vault DROP NOT NULL,
    ALTER COLUMN vault_iv DROP NOT NULL,
    ADD CHECK ((ciphertext_vault IS NULL) = (vault_iv IS NULL));

-- One unused enrolment link per username: a new link replaces the old one, and using a
-- link deletes its row. The nonce ties the row to the signed link; it opens nothing alone.
--   invitation   an admin invited this person
--   first_admin  the server's first-admin command; refused once any admin exists
--   recovery     an existing account sets a new password; its role does not change
CREATE TABLE pending_accounts (
    username text PRIMARY KEY,
    purpose text NOT NULL CHECK (purpose IN ('invitation', 'first_admin', 'recovery')),
    role text NOT NULL CHECK (role IN ('admin', 'user')),
    nonce text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL
);

GRANT SELECT, INSERT, UPDATE, DELETE ON password_credentials, pending_accounts TO sec_gs_app;
