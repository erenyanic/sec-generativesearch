"""The numbered migration files and how they are read (D54; WI-1.2)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from sec_generative_search.core.exceptions import DatabaseError
from sec_generative_search.database.schema import (
    NO_TRANSACTION_MARK,
    TransactionControl,
    expected_version,
    find_transaction_control,
    load_migrations,
    shipped_migrations,
)

pytestmark = [pytest.mark.security, pytest.mark.decision("D54")]


def _folder(tmp_path: Path, files: dict[str, bytes | str]) -> Path:
    for name, body in files.items():
        path = tmp_path / name
        if isinstance(body, bytes):
            path.write_bytes(body)
        else:
            path.write_text(body, encoding="utf-8")
    return tmp_path


class TestReadingTheFiles:
    def test_the_shipped_files_run_from_version_1_without_a_gap(self) -> None:
        migrations = load_migrations()
        assert [m.version for m in migrations] == list(range(1, len(migrations) + 1))
        assert expected_version() == len(migrations) >= 1

    def test_the_checksum_is_the_sha256_of_the_exact_bytes(self, tmp_path: Path) -> None:
        body = b"SELECT 1;\n"
        (migration,) = load_migrations(_folder(tmp_path, {"0001_one.sql": body}))
        assert migration.body == body
        assert migration.checksum == hashlib.sha256(body).hexdigest()
        (tmp_path / "0001_one.sql").write_bytes(b"SELECT 1; \n")
        assert load_migrations(tmp_path)[0].checksum != migration.checksum, "one space counts"

    def test_only_the_first_line_marks_a_file_no_transaction(self, tmp_path: Path) -> None:
        folder = _folder(
            tmp_path,
            {
                "0001_marked.sql": f"{NO_TRANSACTION_MARK}\nCREATE INDEX CONCURRENTLY i ON t (c);",
                "0002_late.sql": f"SELECT 1;\n{NO_TRANSACTION_MARK}\n",
                "0003_plain.sql": "SELECT 1;",
            },
        )
        assert [m.transactional for m in load_migrations(folder)] == [False, True, True]

    def test_an_empty_folder_expects_version_0(self, tmp_path: Path) -> None:
        assert load_migrations(tmp_path) == ()
        assert expected_version(tmp_path) == 0


class TestRefusingAFolder:
    @pytest.mark.parametrize(
        "name",
        [
            "1_short.sql",
            "00001_long.sql",
            "0001-dash.sql",
            "0001_Upper.sql",
            "0001_.sql",
            "0001_trailing_.sql",
            "0001_backup.sql.bak",
            "README.md",
        ],
    )
    def test_a_name_that_is_not_a_migration(self, tmp_path: Path, name: str) -> None:
        with pytest.raises(DatabaseError, match="not a migration file"):
            load_migrations(_folder(tmp_path, {name: "SELECT 1;"}))

    def test_a_subfolder(self, tmp_path: Path) -> None:
        (tmp_path / "0001_folder.sql").mkdir()
        with pytest.raises(DatabaseError, match="not a migration file"):
            load_migrations(tmp_path)

    @pytest.mark.parametrize(
        "names",
        [
            ("0001_a.sql", "0003_c.sql"),
            ("0002_b.sql",),
            ("0001_a.sql", "0001_b.sql"),
        ],
        ids=["gap", "not-from-1", "repeat"],
    )
    def test_versions_that_do_not_run_1_2_3(self, tmp_path: Path, names: tuple[str, ...]) -> None:
        with pytest.raises(DatabaseError, match="without a gap or a repeat"):
            load_migrations(_folder(tmp_path, dict.fromkeys(names, "SELECT 1;")))

    @pytest.mark.parametrize("body", [b"", b"  \n\n"], ids=["empty", "blank"])
    def test_an_empty_file(self, tmp_path: Path, body: bytes) -> None:
        with pytest.raises(DatabaseError, match="empty"):
            load_migrations(_folder(tmp_path, {"0001_a.sql": body}))

    def test_a_file_that_is_not_utf8(self, tmp_path: Path) -> None:
        with pytest.raises(DatabaseError, match="not UTF-8"):
            load_migrations(_folder(tmp_path, {"0001_a.sql": b"SELECT '\xff';"}))


class TestFindingTransactionControl:
    """The runner's text scan (WI-1.4's build note): a file must not end its own transaction."""

    @pytest.mark.parametrize(
        ("text", "found"),
        [
            ("CREATE TABLE t (i int);\nCOMMIT;\n", TransactionControl(2, "COMMIT")),
            ("CREATE TABLE t (i int);\ncommit", TransactionControl(2, "COMMIT")),
            ("COMMIT AND CHAIN;", TransactionControl(1, "COMMIT")),
            ("ROLLBACK AND CHAIN;", TransactionControl(1, "ROLLBACK")),
            ("ROLLBACK;", TransactionControl(1, "ROLLBACK")),
            ("ROLLBACK", TransactionControl(1, "ROLLBACK")),
            ("ROLLBACK WORK;", TransactionControl(1, "ROLLBACK")),
            ("END;", TransactionControl(1, "END")),
            ("end transaction;", TransactionControl(1, "END")),
            ("ABORT;", TransactionControl(1, "ABORT")),
            ("BEGIN;", TransactionControl(1, "BEGIN")),
            ("START TRANSACTION;", TransactionControl(1, "START")),
            ("PREPARE TRANSACTION 'x';", TransactionControl(1, "PREPARE TRANSACTION")),
            ("COMMIT PREPARED 'x';", TransactionControl(1, "COMMIT")),
            ("ROLLBACK PREPARED 'x';", TransactionControl(1, "ROLLBACK")),
            ("SELECT 1; /* a */ -- b\n  COMMIT;", TransactionControl(2, "COMMIT")),
            ("SELECT ';'; COMMIT;", TransactionControl(1, "COMMIT")),
        ],
    )
    def test_a_statement_that_ends_or_starts_a_transaction(
        self, text: str, found: TransactionControl
    ) -> None:
        assert find_transaction_control(text) == found

    @pytest.mark.parametrize(
        "text",
        [
            "CREATE TABLE t (i int);\n",
            "-- COMMIT\nSELECT 1; -- END;\n",
            "/* COMMIT; /* nested END; */ still a comment; COMMIT */ SELECT 1;",
            "SELECT 'COMMIT; END;';",
            "SELECT 'it''s; COMMIT';",
            "SELECT E'it\\'s; COMMIT';",
            'CREATE TABLE "end" ("commit" int); SELECT "a;"" COMMIT";',
            "DO $$ BEGIN PERFORM 1; END $$;",
            "DO $body$ BEGIN IF true THEN NULL; END IF; END $body$;",
            "SELECT CASE WHEN true THEN 1 END;",
            "SAVEPOINT s; CREATE TABLE t (i int); ROLLBACK TO SAVEPOINT s; RELEASE SAVEPOINT s;",
            "SAVEPOINT s; ROLLBACK TO s;",
            "PREPARE q AS SELECT 1; DEALLOCATE q;",
            "CREATE FUNCTION f() RETURNS int LANGUAGE sql\nBEGIN ATOMIC\n  SELECT 1;\nEND;",
            "CREATE FUNCTION f(i int) RETURNS int LANGUAGE sql BEGIN ATOMIC "
            "SELECT CASE WHEN i > 0 THEN 1 ELSE 0 END; SELECT 2; END; SELECT 3;",
            "",
        ],
    )
    def test_comments_quotes_bodies_and_savepoints_are_not_flagged(self, text: str) -> None:
        assert find_transaction_control(text) is None

    def test_a_statement_after_a_begin_atomic_body_is_still_read(self) -> None:
        text = "CREATE FUNCTION f() RETURNS int LANGUAGE sql BEGIN ATOMIC SELECT 1; END;\nCOMMIT;\n"
        assert find_transaction_control(text) == TransactionControl(2, "COMMIT")

    def test_a_commit_inside_a_do_body_is_left_to_postgresql(self) -> None:
        # PostgreSQL refuses it inside the runner's transaction (2D000).
        assert find_transaction_control("DO $$ BEGIN COMMIT; END $$;") is None

    def test_the_shipped_files_control_no_transaction(self) -> None:
        for migration in load_migrations():
            if migration.transactional:
                assert find_transaction_control(migration.body.decode("utf-8")) is None


class TestTheShippedFilesGrantOnlyOnTheirObjects:
    """Each migration grants the app and maintenance what they need on what it creates,
    and nothing more: never default privileges, never a schema or the database, never
    PUBLIC, never another role (D69; docs/AGENT.md "Three database roles")."""

    @staticmethod
    def _texts() -> dict[str, str]:
        return {
            entry.name: entry.read_text(encoding="utf-8")
            for entry in shipped_migrations().iterdir()
        }

    def test_no_default_privileges_and_no_grant_on_a_schema_or_the_database(self) -> None:
        for name, text in self._texts().items():
            sql = re.sub(r"--[^\n]*", "", text).upper()
            assert "DEFAULT PRIVILEGES" not in sql, name
            assert not re.search(r"\bON\s+(ALL\s+\w+\s+IN\s+)?SCHEMA\b", sql), name
            assert not re.search(r"\bON\s+DATABASE\b", sql), name
            assert not re.search(r"\bTO\s+PUBLIC\b", sql), name

    def test_only_the_app_and_maintenance_roles_are_named(self) -> None:
        for name, text in self._texts().items():
            roles = set(re.findall(r"\bsec_gs_\w+", re.sub(r"--[^\n]*", "", text)))
            assert roles <= {"sec_gs_app", "sec_gs_maintenance"}, name
