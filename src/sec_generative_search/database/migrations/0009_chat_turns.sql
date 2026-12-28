-- Version 9 (D10, D134; WI-2.7): each person's chat history. The browser encrypts both
-- halves of a turn with the person's data key, so the server can open neither; the
-- formats are in core/vault_formats.py.

-- After a forgotten password an account has a new data key, and its old chats open only
-- with the old password. Both wait here for a while, in case it is remembered (owner,
-- 2026-12-28): this row is the old password credential, as it was. Deleting it deletes
-- the chats too.
CREATE TABLE former_data_keys (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id bigint NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    salt_m bytea NOT NULL,
    auth_hash bytea NOT NULL,
    pepper_version integer NOT NULL CHECK (pepper_version >= 1),
    kdf_algo text NOT NULL,
    pbkdf2_iterations integer NOT NULL,
    -- Column-encrypted for this account, unchanged from password_credentials.
    locked_data_key bytea NOT NULL
        CHECK (octet_length(locked_data_key) = 94 AND get_byte(locked_data_key, 0) = 1),
    delete_at timestamptz NOT NULL
);
CREATE INDEX former_data_keys_user_id ON former_data_keys (user_id);

CREATE TABLE chat_turns (
    -- The order of the turns. It stays on the server.
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id bigint NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    -- Random, made by the browser and part of what it encrypts. Unique per person only,
    -- so nobody learns from a conflict that somebody else's exists.
    conversation_id uuid NOT NULL,
    turn_id uuid NOT NULL,
    -- In clear, by the server's clock, so old history can be deleted by age unread (D63).
    created_at timestamptz NOT NULL,
    -- Apart, so the list of conversations can show a title without the long answers.
    question bytea NOT NULL
        CHECK (octet_length(question) BETWEEN 30 AND 4096 AND get_byte(question, 0) = 1),
    answer bytea NOT NULL
        CHECK (octet_length(answer) BETWEEN 30 AND 524288 AND get_byte(answer, 0) = 1),
    -- NULL: the account's present data key opens it.
    former_key_id bigint REFERENCES former_data_keys (id) ON DELETE CASCADE,
    UNIQUE (user_id, conversation_id, turn_id)
);

CREATE INDEX chat_turns_former_key_id ON chat_turns (former_key_id)
    WHERE former_key_id IS NOT NULL;

-- What a stored turn says is never changed, only deleted.
GRANT SELECT, INSERT, DELETE ON chat_turns TO sec_gs_app;
GRANT UPDATE (former_key_id) ON chat_turns TO sec_gs_app;
GRANT SELECT, INSERT, DELETE ON former_data_keys TO sec_gs_app;
