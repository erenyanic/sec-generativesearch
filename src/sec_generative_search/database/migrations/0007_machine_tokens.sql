-- Version 7 (D45; WI-2.5): access tokens for programs that call the API, such as a
-- monitoring server. A token is not an account and not a session.
CREATE TABLE machine_tokens (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL CHECK (length(name) BETWEEN 1 AND 64),
    -- One token, one permission. A later permission widens this check in its own file.
    permission text NOT NULL CHECK (permission IN ('metrics:read')),
    -- SHA-256 of the token. A reader of this table cannot use one.
    token_hash bytea NOT NULL UNIQUE CHECK (octet_length(token_hash) = 32),
    -- The token belongs to the installation: it outlives the account that made it.
    created_by bigint REFERENCES users (id) ON DELETE SET NULL,
    created_at timestamptz NOT NULL,
    last_used_at timestamptz,
    -- NULL: it does not expire.
    expires_at timestamptz,
    -- NULL: in force. A revoked token stays in the list.
    revoked_at timestamptz
);
-- Two tokens in force never share a name; a revoked one gives its name back.
CREATE UNIQUE INDEX machine_tokens_name_in_force ON machine_tokens (name)
    WHERE revoked_at IS NULL;

-- The app never deletes a token and never changes what one is or may do.
GRANT SELECT, INSERT ON machine_tokens TO sec_gs_app;
GRANT UPDATE (last_used_at, revoked_at) ON machine_tokens TO sec_gs_app;
