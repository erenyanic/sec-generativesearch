"""``sec-rag account``: the first admin and recovery, on the server (D1; WI-2.1).

What the store guarantees is tested in ``tests/database/test_users.py``; here the
command runs against a real database, as ``docker compose exec`` runs it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest
from typer.testing import CliRunner, Result

from sec_generative_search.cli.main import app
from sec_generative_search.config.settings import reload_settings
from sec_generative_search.core.exceptions import AuthError
from sec_generative_search.core.logging import configure_logging
from sec_generative_search.core.user_auth import AccountRole, verify_enrolment_token
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import PostgresPool, close_process_pool
from sec_generative_search.database.rate_counters import (
    LOGIN_BUCKET,
    RateCounterStore,
    Subject,
)
from sec_generative_search.database.users import UserStore
from tests.conftest import (
    KEY_RING,
    LOCKED_KEY,
    PostgresDatabase,
    enrol_account,
    use_link,
    vault_blob,
)

pytestmark = [pytest.mark.security, pytest.mark.decision("D1", "D133")]

_PEPPER = "pepper-not-a-secret"
_cli = CliRunner()


@pytest.fixture
def store(
    clean_env: pytest.MonkeyPatch, app_pool: PostgresPool, empty_tables: PostgresDatabase
) -> Iterator[UserStore]:
    for name, value in {
        "DB_HOST": empty_tables.host,
        "DB_PORT": str(empty_tables.port),
        "DB_NAME": empty_tables.name,
        "DB_ROLE": empty_tables.app,
        "DB_PASSWORD_FILE": str(empty_tables.password_file),
        "API_AUTH_PEPPER": _PEPPER,
    }.items():
        clean_env.setenv(name, value)
    reload_settings()
    yield UserStore(MetadataRegistry(app_pool), key_ring=KEY_RING)
    close_process_pool()


def _run(*args: str) -> Result:
    return _cli.invoke(app, ["account", *args])


def _token(result: Result) -> str:
    """The token of the one link the command printed, unbroken on its own line."""
    assert result.exit_code == 0, result.output
    (line,) = [line for line in result.output.splitlines() if "/enrol#token=" in line]
    return line.split("/enrol#token=")[1]


def test_the_first_admin_is_made_from_the_server_and_only_once(store: UserStore) -> None:
    token = _token(_run("first-admin", "root", "--url", "https://sec.example.com/"))
    payload = verify_enrolment_token(token, _PEPPER)
    assert (payload.username, payload.role) == ("root", AccountRole.ADMIN)
    user_id = store.complete_enrolment(
        payload,
        salt_m=b"s" * 16,
        auth_proof=b"a" * 32,
        ciphertext_vault=vault_blob(b"ct"),
        locked_data_key=LOCKED_KEY,
        kdf_algo="pbkdf2-sha256",
        pbkdf2_iterations=600_000,
    )
    record = store.get_by_id(user_id)
    assert record is not None and record.role is AccountRole.ADMIN

    again = _run("first-admin", "second")
    assert again.exit_code == 1
    assert "An admin account already exists." in again.output
    assert "token=" not in again.output


def test_recover_acts_on_the_named_account_only(store: UserStore) -> None:
    unknown = _run("recover", "nobody")
    assert unknown.exit_code == 1 and "token=" not in unknown.output
    assert store.count() == 0
    alice = enrol_account(store)
    enrol_account(store, username="bob")
    payload = verify_enrolment_token(_token(_run("recover", "alice")), _PEPPER)
    assert (payload.username, payload.role) == ("alice", AccountRole.USER)
    assert store.verify_login("bob", b"a" * 32).ciphertext_vault == vault_blob(b"ct-initial")
    assert store.verify_login("alice", b"a" * 32).user_id == alice


@pytest.mark.decision("D65")
def test_recover_refuses_a_disabled_account(store: UserStore) -> None:
    """Using the link would empty the vault that Disable promises to keep."""
    alice = enrol_account(store)
    assert store.disable(alice)
    refused = _run("recover", "alice")
    assert refused.exit_code == 1 and "token=" not in refused.output
    assert "This account is disabled." in refused.output
    assert store.enable(alice)
    assert store.verify_login("alice", b"a" * 32).ciphertext_vault == vault_blob(b"ct-initial")


@pytest.mark.decision("D4")
def test_unlock_ends_the_lock_and_changes_nothing_else(store: UserStore) -> None:
    root = enrol_account(store, username="root", role=AccountRole.ADMIN)
    bob = enrol_account(store, username="bob")
    counters = RateCounterStore(MetadataRegistry())
    for name in ("root", "bob"):
        for _ in range(10):
            with pytest.raises(AuthError):
                store.verify_login(name, b"w" * 32)
        assert counters.hit(LOGIN_BUCKET, Subject.USERNAME, name, 1) == 0
    with pytest.raises(AuthError, match="locked"):
        store.verify_login("root", b"a" * 32)

    result = _run("unlock", "Root")
    assert result.exit_code == 0, result.output
    assert "token=" not in result.output
    assert counters.hit(LOGIN_BUCKET, Subject.USERNAME, "root", 1) == 0
    payload = store.verify_login("root", b"a" * 32)
    assert (payload.user_id, payload.ciphertext_vault) == (root, vault_blob(b"ct-initial"))
    record = store.get_by_id(root)
    assert record is not None and record.role is AccountRole.ADMIN
    # Nobody else's.
    locked = store.get_password_credential(bob)
    assert locked is not None and locked.locked_until is not None
    assert counters.hit(LOGIN_BUCKET, Subject.USERNAME, "bob", 1) > 0

    unknown = _run("unlock", "nobody")
    assert unknown.exit_code == 1 and "No account has this username." in unknown.output


def test_the_link_goes_to_the_terminal_and_never_to_a_log(
    store: UserStore, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_logging()
    monkeypatch.setattr(logging.getLogger("sec_generative_search"), "propagate", True)
    caplog.set_level(logging.DEBUG)
    first = _token(_run("first-admin", "root"))
    use_link(store, store.invite_first_admin("root"))
    second = _token(_run("recover", "root"))
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "first_admin_link_minted" in logged and "account_recovery_link_minted" in logged
    for token in (first, second):
        assert not [part for part in token.split(".")[1:] if part in logged]


@pytest.mark.parametrize(
    "args",
    [
        ("first-admin", "a|admin"),
        ("first-admin", "root\n"),
        ("first-admin", ""),
        ("first-admin", "root", "--url", "javascript:alert(1)"),
        ("first-admin", "root", "--url", "https://user@sec.example.com"),
        ("first-admin", "root", "--url", "https://sec.example.com/path"),
    ],
)
def test_a_bad_username_or_address_is_refused_before_the_database(
    clean_env: pytest.MonkeyPatch, args: tuple[str, ...]
) -> None:
    result = _run(*args)
    assert result.exit_code == 2, result.output


@pytest.mark.decision("D1")
def test_a_username_is_lower_case_and_may_be_an_e_mail_address(store: UserStore) -> None:
    result = _run("first-admin", "Ada.Lovelace+SEC@Example.com")
    assert result.exit_code == 0, result.output
    assert "ada.lovelace+sec@example.com" in result.output
    assert "Lovelace" not in result.output


def test_without_a_pepper_it_refuses_and_names_the_setting(
    store: UserStore, clean_env: pytest.MonkeyPatch
) -> None:
    clean_env.delenv("API_AUTH_PEPPER")
    reload_settings()
    result = _run("first-admin", "root")
    assert result.exit_code == 1
    assert "API_AUTH_PEPPER" in result.output and "token=" not in result.output
