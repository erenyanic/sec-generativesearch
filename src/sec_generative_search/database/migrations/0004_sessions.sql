-- Version 4 (D2, D9, D130; WI-2.2): one row per signed-in browser. A logged table: a
-- crash of the server signs nobody out. Backups leave it out from step 7 (D62), so a
-- restore signs everyone out.
CREATE TABLE sessions (
    -- SHA-256 of the random ID in the cookie. A reader of this table cannot sign in.
    id_hash bytea PRIMARY KEY CHECK (octet_length(id_hash) = 32),
    user_id bigint NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    created_at timestamptz NOT NULL,
    last_seen_at timestamptz NOT NULL,
    -- NULL: no limit, the default (D130).
    idle_expires_at timestamptz,
    absolute_expires_at timestamptz,
    -- The piece that unlocks the browser's locked copy of the vault key (D8); from WI-2.6.
    vault_unlock bytea
);
-- "Sign out everywhere", a password change and deleting an account go by user.
CREATE INDEX sessions_user_id ON sessions (user_id);

GRANT SELECT, INSERT, UPDATE, DELETE ON sessions TO sec_gs_app;
