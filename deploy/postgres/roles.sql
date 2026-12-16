-- The three database roles (D69). Run by a superuser, in one transaction, while
-- connected to the product's database:
--
--   psql --single-transaction -v ON_ERROR_STOP=1 -d <database> -f roles.sql
--
-- The Compose stack runs it on every start (apply-roles.sh). Running it again changes
-- nothing that is already right.
--
--   sec_gs_owner        owns the database and its schema; only the `migrate` job uses it
--   sec_gs_app          the running product: reads and writes rows, changes no schema
--   sec_gs_maintenance  retention and clean-up
--
-- A new table is closed to the app and to maintenance until the migration that creates
-- it grants them what they need on it. A forgotten grant fails at once; a forgotten
-- restriction would not.
--
-- No password appears here, and a new role cannot sign in until it has one. The Compose
-- stack sets them in apply-roles.sh; on your own server use psql's \password, which
-- never sends the password in clear.

-- Wait while a migrate job runs, and make it wait for this transaction: the migration
-- runner's advisory lock (database/migrate.py, MIGRATION_LOCK_KEY), held until commit.
DO $$ BEGIN PERFORM pg_advisory_xact_lock(8315161548418149735); END $$;

DO $$
DECLARE
    product_role text;
    reason text;
BEGIN
    FOREACH product_role IN ARRAY ARRAY['sec_gs_owner', 'sec_gs_app', 'sec_gs_maintenance'] LOOP
        IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = product_role) THEN
            EXECUTE format('CREATE ROLE %I LOGIN', product_role);
        END IF;

        -- Refused, not repaired: somebody gave the role this, perhaps for another use.
        SELECT CASE
            WHEN rolsuper OR rolcreaterole OR rolcreatedb OR rolreplication OR rolbypassrls
                THEN 'an administrative attribute'
            WHEN EXISTS (SELECT FROM pg_auth_members WHERE member = pg_roles.oid)
                THEN 'a membership in another role'
        END INTO reason FROM pg_roles WHERE rolname = product_role;
        IF reason IS NOT NULL THEN
            RAISE EXCEPTION 'role % has %', product_role, reason
                USING HINT = 'Take it back (ALTER ROLE or REVOKE), then run this again.';
        END IF;
    END LOOP;

    -- Nobody reaches the database or its schema through PUBLIC, and the app and
    -- maintenance get back exactly this, whatever was granted by hand.
    EXECUTE format('ALTER DATABASE %I OWNER TO sec_gs_owner', current_database());
    EXECUTE format(
        'REVOKE ALL ON DATABASE %I FROM PUBLIC, sec_gs_app, sec_gs_maintenance',
        current_database()
    );
    EXECUTE format(
        'GRANT CONNECT ON DATABASE %I TO sec_gs_app, sec_gs_maintenance', current_database()
    );
END
$$;

ALTER SCHEMA public OWNER TO sec_gs_owner;
REVOKE ALL ON SCHEMA public FROM PUBLIC, sec_gs_app, sec_gs_maintenance;
GRANT USAGE ON SCHEMA public TO sec_gs_app, sec_gs_maintenance;
