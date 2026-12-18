-- Version 2 (D126, D53, D69, D6, D61; WI-1.4): every table SQLite held, fresh on
-- PostgreSQL, and the column-encryption keys. No data migration: an old SQLite file is
-- ignored. Times are timestamptz.

-- The ingested filings (ChromaDB holds their chunks until step 5).
CREATE TABLE filings (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ticker text NOT NULL,
    form_type text NOT NULL,
    filing_date date NOT NULL,
    accession_number text NOT NULL UNIQUE,
    chunk_count integer NOT NULL,
    ingested_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (ticker, form_type, filing_date)
);
-- Retention reads by ingestion time; the default listing sorts by filing date. The
-- unique constraint above serves the ticker and ticker-and-form filters.
CREATE INDEX filings_ingested_at ON filings (ingested_at);
CREATE INDEX filings_filing_date ON filings (filing_date);

-- Finished ingest tasks. Tickers are NULL unless DB_TASK_HISTORY_PERSIST_TICKERS.
CREATE TABLE task_history (
    task_id text PRIMARY KEY,
    status text NOT NULL,
    tickers jsonb,
    form_types jsonb NOT NULL,
    results jsonb NOT NULL,
    error text,
    started_at timestamptz,
    completed_at timestamptz,
    filings_done integer NOT NULL DEFAULT 0,
    filings_skipped integer NOT NULL DEFAULT 0,
    filings_failed integer NOT NULL DEFAULT 0
);

-- The organisation's stored LLM keys. api_key is ciphertext only: AES-256-GCM under a
-- data key from column_data_keys, bound to this table, column and (user_id, provider).
CREATE TABLE provider_credentials (
    user_id text NOT NULL,
    provider text NOT NULL,
    api_key bytea NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, provider)
);

-- Today's user tier: the vault is ciphertext the browser made; the server never holds
-- its key. auth_hash is HMAC-SHA256(pepper, auth proof).
CREATE TABLE users (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    username text NOT NULL UNIQUE,
    salt_m bytea NOT NULL,
    auth_hash bytea NOT NULL,
    ciphertext_vault bytea NOT NULL,
    vault_iv bytea NOT NULL,
    kdf_algo text NOT NULL DEFAULT 'pbkdf2-sha256',
    pbkdf2_iterations integer NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    last_login timestamptz,
    failed_login_count integer NOT NULL DEFAULT 0,
    locked_until timestamptz,
    must_enrol boolean NOT NULL DEFAULT false,
    enrolment_nonce text
);

-- The data keys of column encryption, each locked by the master key, which never
-- enters the database. A key is added, never changed or removed: the app inserts
-- version 1 at its first start; rotation adds the next one (step 7).
CREATE TABLE column_data_keys (
    version bigint PRIMARY KEY CHECK (version BETWEEN 1 AND 4294967295),
    locked bytea NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- The app reads and writes the rows. It may add a data key, never change or remove one.
-- Maintenance gets its rights with the work that uses it (retention, step 4 onwards).
GRANT SELECT, INSERT, UPDATE, DELETE ON filings, task_history, provider_credentials, users
    TO sec_gs_app;
GRANT SELECT, INSERT ON column_data_keys TO sec_gs_app;
