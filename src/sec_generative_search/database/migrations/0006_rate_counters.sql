-- Version 6 (D4, D25, D78; WI-2.4): rate-limit counters, and a lockout that forgets.

-- How often a subject used a bucket in one minute. UNLOGGED: writing is cheap, and a
-- crash of the database server empties the table, which is accepted (D78). Backups leave
-- it out from step 7. A row is worthless after two minutes; the API deletes it.
CREATE UNLOGGED TABLE rate_counters (
    bucket text NOT NULL,
    -- SHA-256 of an account, a username or an address. What people type as a username is
    -- sometimes their password.
    subject bytea NOT NULL CHECK (octet_length(subject) = 32),
    window_start timestamptz NOT NULL,
    count integer NOT NULL CHECK (count >= 0),
    PRIMARY KEY (bucket, subject, window_start)
);
GRANT SELECT, INSERT, UPDATE, DELETE ON rate_counters TO sec_gs_app;

-- When the failed sign-ins happened, not only how many: only those of the last 15
-- minutes count towards the lock. This table stays logged. The old count has no times,
-- so its failures count as made now.
ALTER TABLE password_credentials
    ADD COLUMN failed_logins timestamptz[] NOT NULL DEFAULT '{}';
UPDATE password_credentials
    SET failed_logins = array_fill(now(), ARRAY[failed_login_count]);
ALTER TABLE password_credentials DROP COLUMN failed_login_count;
