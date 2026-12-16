-- Version 1 (D54). The migrate job creates its own table, schema_migrations, before it
-- runs any file, and takes back every other right on it at each run. Every process that
-- opens a pool reads the schema version from it at start and refuses to run on a
-- mismatch; none writes it.
GRANT SELECT ON schema_migrations TO sec_gs_app, sec_gs_maintenance;
