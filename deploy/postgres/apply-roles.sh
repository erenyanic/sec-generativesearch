#!/usr/bin/env bash
# The Compose stack's `db-roles` job (D69, D5): the three roles and their passwords,
# on every start, in one transaction. A changed password file or a changed roles.sql
# therefore reaches an existing database, and a failed first start needs no clean-up.
#
# It runs as the server's own user over the shared local socket, the one way in for the
# superuser, who has no password. psql reads each password from its secret file, so none
# is in an argument list or the environment; for this session the server writes no
# statement to its log, not even a failed one, and stores only a SCRAM hash.
set -euo pipefail

psql -X -q --single-transaction -v ON_ERROR_STOP=1 --username postgres --dbname sec_gs <<'SQL'
SET LOCAL log_statement = 'none';
SET LOCAL log_min_error_statement = 'panic';
SET LOCAL log_min_duration_statement = -1;
ALTER ROLE CURRENT_USER PASSWORD NULL;
\i /opt/postgres/roles.sql
\set owner_password `cat /run/secrets/db_owner_password`
\set app_password `cat /run/secrets/db_app_password`
\set maintenance_password `cat /run/secrets/db_maintenance_password`
-- An empty or unreadable file would leave a role without a password: refuse instead.
SELECT :'owner_password' <> '' AND :'app_password' <> '' AND :'maintenance_password' <> ''
    AS all_set \gset
\if :all_set
\else
    DO $$ BEGIN RAISE EXCEPTION 'a database password file is empty or unreadable'; END $$;
\endif
ALTER ROLE sec_gs_owner PASSWORD :'owner_password';
ALTER ROLE sec_gs_app PASSWORD :'app_password';
ALTER ROLE sec_gs_maintenance PASSWORD :'maintenance_password';
SQL
echo "database roles applied"
