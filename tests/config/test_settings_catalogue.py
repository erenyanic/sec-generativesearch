"""The settings catalogue (D108, WI-0.7).

Every entry's bounds are tested automatically, through the environment into
the settings model and the root ``Settings()`` load; every cross-check has a
refusal test; refusals carry the bound or the rule's text, never a value;
and no module outside ``config/`` reads the environment, except the logging
variables (LR146's named externals).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_settings import BaseSettings

from sec_generative_search.config import settings_catalogue as cat
from sec_generative_search.config.settings import Settings

pytestmark = pytest.mark.decision("D108")

_SRC = Path(__file__).resolve().parents[2] / "src" / "sec_generative_search"

# Values that make every in-bounds case load: the team and cloud profiles
# persist credentials (so they need a SQLCipher key), and a demo-reset token
# needs demo mode.  Neither is bounded, so neither hides a bound refusal.
_BASELINE_ENV = {
    "DB_ENCRYPTION_KEY": "catalogue-test-db-key",  # pragma: allowlist secret
    "API_DEMO_MODE": "true",
}


# Out of every bound, and a digit run no bound's wording can contain.
_FAR_BELOW = "-987654321"
_FAR_ABOVE = "987654321"


def _section_model(section: str) -> type[BaseSettings]:
    model = Settings.model_fields[section].default_factory
    assert isinstance(model, type) and issubclass(model, BaseSettings)
    return model


def _bounded_entries() -> list[cat.Setting[object]]:
    return [entry for entry in cat.ENTRIES if entry.bounds is not None]


def _accepted_cases() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []
    for entry in _bounded_entries():
        bounds = entry.bounds
        assert bounds is not None
        choices = bounds.allowed_choices()
        if choices is not None:
            cases.extend((entry.key, choice) for choice in choices)
        if bounds.minimum is not None:
            cases.append((entry.key, str(bounds.minimum)))
        if bounds.maximum is not None:
            cases.append((entry.key, str(bounds.maximum)))
        if bounds.min_length is not None:
            cases.append((entry.key, "k" * bounds.min_length))
    return cases


def _refused_cases() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []
    for entry in _bounded_entries():
        bounds = entry.bounds
        assert bounds is not None
        step: float = 1 if entry.kind is cat.Kind.INT else 0.01
        if bounds.allowed_choices() is not None:
            cases.append((entry.key, "not-a-catalogue-choice"))
        if bounds.minimum is not None:
            cases.append((entry.key, str(bounds.minimum - step)))
            cases.append((entry.key, _FAR_BELOW))
        if bounds.maximum is not None:
            cases.append((entry.key, str(bounds.maximum + step)))
            cases.append((entry.key, _FAR_ABOVE))
        if entry.kind is cat.Kind.FLOAT and (
            bounds.minimum is not None or bounds.maximum is not None
        ):
            cases.extend((entry.key, value) for value in ("nan", "inf", "-inf"))
        if bounds.min_length is not None:
            cases.append((entry.key, "q" * (bounds.min_length - 1)))
    return cases


def _distinctive(value: str) -> bool:
    """Whether *value* cannot occur by chance in a bound's own wording."""
    return value in (_FAR_BELOW, _FAR_ABOVE) or value.startswith(("not-a-", "qqq"))


# ---------------------------------------------------------------------------
# The catalogue itself
# ---------------------------------------------------------------------------


class TestCatalogueShape:
    def test_keys_are_unique_and_carry_their_section_prefix(self) -> None:
        keys = [entry.key for entry in cat.ENTRIES]
        assert len(keys) == len(set(keys))
        for entry in cat.ENTRIES:
            assert entry.key == f"{cat.SECTION_PREFIX[entry.section]}{entry.field}".upper()

    def test_every_settings_model_takes_its_prefix_from_the_catalogue(self) -> None:
        assert set(Settings.model_fields) == set(cat.SECTION_PREFIX)
        for section, prefix in cat.SECTION_PREFIX.items():
            assert _section_model(section).model_config.get("env_prefix") == prefix

    def test_every_default_satisfies_its_own_bounds(self) -> None:
        for entry in cat.ENTRIES:
            assert entry.refusal(entry.default) is None, entry.key

    def test_settings_defaults_are_the_catalogue_defaults(self) -> None:
        for entry in cat.ENTRIES:
            field = _section_model(entry.section).model_fields[entry.field]
            default = field.default
            expected = list(entry.default) if entry.kind is cat.Kind.STR_LIST else entry.default
            assert default == expected, entry.key

    def test_every_kind_matches_the_field_type(self) -> None:
        annotations: dict[cat.Kind, object] = {
            cat.Kind.INT: int,
            cat.Kind.FLOAT: float,
            cat.Kind.BOOL: bool,
            cat.Kind.STR: str,
            cat.Kind.OPTIONAL_STR: str | None,
            cat.Kind.OPTIONAL_BOOL: bool | None,
            cat.Kind.STR_LIST: list[str],
        }
        for entry in cat.ENTRIES:
            field = _section_model(entry.section).model_fields[entry.field]
            assert field.annotation == annotations[entry.kind], entry.key

    def test_step_zero_holds_terminal_installation_settings_only(self) -> None:
        """Browser and wizard entries, and per-person scope, arrive at step 3."""
        for entry in (*cat.ENTRIES, *cat.PROVIDER_KEYS):
            assert entry.layer is cat.Layer.TERMINAL
            assert entry.scope is cat.Scope.INSTALLATION
            assert entry.changed_by is cat.ChangedBy.ADMIN

    def test_every_credential_shaped_entry_is_secret(self) -> None:
        secret_shaped = ("_KEY", "_PEPPER", "_TOKEN", "_IDENTITY_NAME", "_IDENTITY_EMAIL")
        for entry in cat.ENTRIES:
            if entry.key.endswith(secret_shaped):
                assert entry.secret, entry.key
        assert all(entry.secret for entry in cat.PROVIDER_KEYS)

    def test_provider_keys_are_unique(self) -> None:
        providers = [entry.provider for entry in cat.PROVIDER_KEYS]
        keys = [entry.key for entry in cat.PROVIDER_KEYS]
        assert len(providers) == len(set(providers))
        assert len(keys) == len(set(keys))
        assert cat.provider_key("not-a-provider") is None

    def test_cross_checks_tie_keys_of_their_own_section(self) -> None:
        rule_ids = [check.rule_id for check in cat.CROSS_CHECKS]
        assert len(rule_ids) == len(set(rule_ids))
        for check in cat.CROSS_CHECKS:
            assert check.rule.strip()
            assert len(check.keys) >= 2, check.rule_id
            for key in check.keys:
                assert cat.BY_KEY[key].section == check.section, (check.rule_id, key)

    def test_every_model_ends_with_the_catalogue_validator(self) -> None:
        """Last, so it sees resolved values (secret files read, profile
        defaults filled): pydantic runs a model's ``after`` validators in
        declaration order."""
        for section in cat.SECTION_PREFIX:
            validators = _section_model(section).__pydantic_decorators__.model_validators
            last_name, last = list(validators.items())[-1]
            assert last_name == "_validate_from_catalogue", section
            assert last.info.mode == "after", section

    def test_an_unknown_section_is_refused(self) -> None:
        with pytest.raises(KeyError):
            cat.validate_section("no-such-section", object())


# ---------------------------------------------------------------------------
# Bounds: generated from the entries, through the environment
# ---------------------------------------------------------------------------


class TestEveryBound:
    @pytest.mark.parametrize(("key", "value"), _accepted_cases())
    def test_in_bounds_value_loads(
        self, clean_env: pytest.MonkeyPatch, key: str, value: str
    ) -> None:
        for name, baseline in _BASELINE_ENV.items():
            clean_env.setenv(name, baseline)
        clean_env.setenv(key, value)
        entry = cat.BY_KEY[key]
        loaded = getattr(_section_model(entry.section)(), entry.field)
        if entry.kind is cat.Kind.FLOAT:
            assert loaded == pytest.approx(float(value))
        elif entry.kind is cat.Kind.INT:
            assert loaded == int(value)
        else:
            assert loaded == value
        assert getattr(getattr(Settings(), entry.section), entry.field) == loaded

    @pytest.mark.security
    @pytest.mark.parametrize(("key", "value"), _refused_cases())
    def test_out_of_bounds_value_is_refused_naming_the_key_not_the_value(
        self, clean_env: pytest.MonkeyPatch, key: str, value: str
    ) -> None:
        for name, baseline in _BASELINE_ENV.items():
            clean_env.setenv(name, baseline)
        clean_env.setenv(key, value)
        entry = cat.BY_KEY[key]
        for build in (_section_model(entry.section), Settings):
            with pytest.raises(ValidationError) as exc_info:
                build()
            rendered = str(exc_info.value)
            assert f"{key} must " in rendered, build
            if _distinctive(value):
                assert value not in rendered, build

    def test_every_bounded_entry_has_a_refused_case(self) -> None:
        refused = {key for key, _value in _refused_cases()}
        assert refused == {entry.key for entry in _bounded_entries()}

    def test_nan_is_refused_by_any_numeric_bound(self) -> None:
        assert cat.Bounds(minimum=0).refusal("X", math.nan) is not None
        assert cat.Bounds(maximum=0).refusal("X", math.nan) is not None
        assert cat.Bounds().refusal("X", math.nan) is None  # unbounded


# ---------------------------------------------------------------------------
# Cross-checks: each one refuses with its rule's text, never a value
# ---------------------------------------------------------------------------

_LOOPBACK_DECOY_HOST = "198.51.100.23"
_DEMO_TOKEN = "demo-reset-token-for-the-catalogue-0123456789"  # pragma: allowlist secret
_DB_KEY = "Wm3Qz8Hn5Kt2Xv7Rb4Lp9Gs6Jd1Fc0Ya"  # pragma: allowlist secret

# rule_id → (env that breaks the rule, extra env that satisfies it, values
# that must never appear in the refusal).
_CROSS_CHECK_CASES: dict[str, tuple[dict[str, str], dict[str, str], tuple[str, ...]]] = {
    "embedding-local-only-knobs": (
        {
            "EMBEDDING_PROVIDER": "openai",
            "EMBEDDING_MODEL_NAME": "text-embedding-3-small",
            "EMBEDDING_BATCH_SIZE": "77",
        },
        {"EMBEDDING_PROVIDER": "local"},
        ("openai", "text-embedding-3-small", "77"),
    ),
    "persisted-credentials-need-sqlcipher": (
        {"DB_PERSIST_PROVIDER_CREDENTIALS": "true"},
        {"DB_ENCRYPTION_KEY": _DB_KEY},
        (),
    ),
    "postgres-host-needs-password-file": (
        {"DB_HOST": "postgres-host-for-the-catalogue"},
        {"DB_PASSWORD_FILE": "/run/secrets/db_app_password"},
        ("postgres-host-for-the-catalogue",),
    ),
    "local-llm-loopback-unless-opted-in": (
        {"LOCAL_LLM_BASE_URL": f"http://{_LOOPBACK_DECOY_HOST}:11434/v1"},
        {"LOCAL_LLM_ALLOW_NON_LOCAL": "true"},
        (_LOOPBACK_DECOY_HOST,),
    ),
    "demo-reset-token-needs-demo-mode": (
        {"API_DEMO_RESET_TOKEN": _DEMO_TOKEN},
        {"API_DEMO_MODE": "true"},
        (_DEMO_TOKEN,),
    ),
}


@pytest.mark.security
class TestEveryCrossCheck:
    def test_every_cross_check_has_a_refusal_case(self) -> None:
        assert set(_CROSS_CHECK_CASES) == {check.rule_id for check in cat.CROSS_CHECKS}

    @pytest.mark.parametrize("check", cat.CROSS_CHECKS, ids=lambda check: check.rule_id)
    def test_failed_cross_check_refuses_with_the_rule_text_only(
        self, clean_env: pytest.MonkeyPatch, check: cat.CrossCheck
    ) -> None:
        breaking, _fix, hidden = _CROSS_CHECK_CASES[check.rule_id]
        for name, value in breaking.items():
            clean_env.setenv(name, value)
        for build in (_section_model(check.section), Settings):
            with pytest.raises(ValidationError) as exc_info:
                build()
            errors = exc_info.value.errors()
            assert len(errors) == 1, build
            assert errors[0]["msg"] == f"Value error, {check.rule}", build
            rendered = str(exc_info.value)
            for value in hidden:
                assert value not in rendered, (build, value)

    @pytest.mark.parametrize("check", cat.CROSS_CHECKS, ids=lambda check: check.rule_id)
    def test_satisfied_cross_check_loads(
        self, clean_env: pytest.MonkeyPatch, check: cat.CrossCheck
    ) -> None:
        breaking, fix, _hidden = _CROSS_CHECK_CASES[check.rule_id]
        for name, value in {**breaking, **fix}.items():
            clean_env.setenv(name, value)
        _section_model(check.section)()
        Settings()

    def test_sqlcipher_rule_sees_the_key_read_from_its_file(
        self, clean_env: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The catalogue validator runs after ``_resolve_encryption_key``, so
        the file form satisfies the rule (LR150's order), through the
        section model and the root load (SV-F11)."""
        key_file = tmp_path / "db.key"
        key_file.write_text(_DB_KEY + "\n")
        clean_env.setenv("DB_PERSIST_PROVIDER_CREDENTIALS", "true")
        clean_env.setenv("DB_ENCRYPTION_KEY_FILE", str(key_file))
        assert _section_model("database")().persist_provider_credentials is True
        assert Settings().database.persist_provider_credentials is True

    def test_demo_rule_applies_to_the_token_read_from_its_file(
        self, clean_env: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        token_file = tmp_path / "demo.token"
        token_file.write_text(_DEMO_TOKEN + "\n")
        clean_env.setenv("API_DEMO_RESET_TOKEN_FILE", str(token_file))
        for build in (_section_model("api"), Settings):
            with pytest.raises(ValidationError) as exc_info:
                build()
            assert _DEMO_TOKEN not in str(exc_info.value)
            assert "API_DEMO_MODE=true" in str(exc_info.value)


# ---------------------------------------------------------------------------
# The environment is read only inside config/ (and LOG_* by core/logging.py)
# ---------------------------------------------------------------------------

_ENV_ATTRIBUTES = frozenset({"environ", "environb", "getenv", "getenvb", "putenv", "unsetenv"})
_LOG_VARIABLES = frozenset(
    {
        "LOG_LEVEL",
        "LOG_FORMAT",
        "LOG_REDACT_QUERIES",
        "LOG_FILE_PATH",
        "LOG_FILE_MAX_BYTES",
        "LOG_FILE_BACKUP_COUNT",
    }
)
_SETTINGS_MODULE = Path("config/settings.py")
_LOGGING_MODULE = Path("core/logging.py")


def _env_reads(tree: ast.AST) -> list[ast.Attribute]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr in _ENV_ATTRIBUTES
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    ]


def _first_literal_argument(tree: ast.AST, attribute: ast.Attribute) -> str | None:
    """The literal variable name of ``os.environ.get("NAME", ...)``, if any."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.func.value is attribute
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            return node.args[0].value
    return None


@pytest.mark.security
class TestNoModuleReadsTheEnvironmentOutsideConfig:
    """D108's "Done when": start-up validation reads the catalogue, and no
    module reads the environment outside it, except LR146's named externals
    (``LOG_*`` in ``core/logging.py``; ``HF_TOKEN`` is now a catalogue
    provider key, and edgartools reads ``EDGAR_RATE_LIMIT_PER_SEC`` itself)."""

    @staticmethod
    def _modules() -> list[tuple[Path, ast.Module]]:
        return [
            (path.relative_to(_SRC), ast.parse(path.read_text(encoding="utf-8")))
            for path in sorted(_SRC.rglob("*.py"))
        ]

    def test_os_environment_is_touched_only_in_settings_and_logging(self) -> None:
        offenders = [
            f"{relative}:{node.lineno}"
            for relative, tree in self._modules()
            if relative not in (_SETTINGS_MODULE, _LOGGING_MODULE)
            for node in _env_reads(tree)
        ]
        assert offenders == []

    def test_no_module_imports_environment_access_by_name(self) -> None:
        offenders = [
            f"{relative}:{node.lineno}"
            for relative, tree in self._modules()
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "os"
            and any(alias.name in _ENV_ATTRIBUTES for alias in node.names)
        ]
        assert offenders == []

    def test_logging_reads_only_the_six_log_variables(self) -> None:
        tree = dict(self._modules())[_LOGGING_MODULE]
        reads = _env_reads(tree)
        assert reads, "core/logging.py no longer reads LOG_*: update this lock"
        for node in reads:
            assert node.attr == "environ", node.lineno
            assert _first_literal_argument(tree, node) in _LOG_VARIABLES, node.lineno

    def test_settings_reads_only_catalogue_variables(self) -> None:
        """Literal names read in ``config/settings.py`` are catalogue keys;
        a computed name is a provider key's ``key`` or ``file_key``."""
        tree = dict(self._modules())[_SETTINGS_MODULE]
        for node in _env_reads(tree):
            assert node.attr == "environ", node.lineno
            literal = _first_literal_argument(tree, node)
            if literal is not None:
                assert literal in cat.BY_KEY, (node.lineno, literal)
        source = ast.unparse(tree)
        assert "os.environ.get(entry.key)" in source
        assert "os.environ.get(entry.file_key)" in source

    def test_the_catalogue_reads_no_environment(self) -> None:
        tree = dict(self._modules())[Path("config/settings_catalogue.py")]
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import | ast.ImportFrom)
            for alias in node.names
        }
        assert "os" not in imported
        assert not _env_reads(tree)

    def test_settings_models_and_dotenv_live_only_in_settings(self) -> None:
        offenders: list[str] = []
        for relative, tree in self._modules():
            if relative == _SETTINGS_MODULE:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import | ast.ImportFrom):
                    module = node.module if isinstance(node, ast.ImportFrom) else None
                    names = {alias.name for alias in node.names}
                    if module in ("dotenv", "pydantic_settings") or names & {
                        "dotenv",
                        "pydantic_settings",
                    }:
                        offenders.append(f"{relative}:{node.lineno}")
        assert offenders == []
