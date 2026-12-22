-- Version 5 (D1): a username means the same account however it is typed. The API and the
-- server's commands write it in lower case; the checks keep any other writer to that.

-- Two accounts whose names differ only in case stop this migration at the UNIQUE
-- constraint, and nothing changes: which of them keeps the name is a person's choice.
UPDATE users SET username = lower(username) WHERE username <> lower(username);
-- A link signs the name as it was written, so one for a mixed-case name cannot be used.
DELETE FROM pending_accounts WHERE username <> lower(username);

ALTER TABLE users
    ADD CONSTRAINT users_username_lower CHECK (username = lower(username));
ALTER TABLE pending_accounts
    ADD CONSTRAINT pending_accounts_username_lower CHECK (username = lower(username));
