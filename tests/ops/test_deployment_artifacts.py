"""Security + correctness lockers for the deployment artefacts.

``deploy/Dockerfile.api``, ``deploy/Dockerfile.frontend``,
``deploy/docker-entrypoint.sh``, the repo-root ``.dockerignore`` and
``frontend/.dockerignore`` are operator artefacts, not code — so nothing stops
them silently regressing into an insecure image. These static tests are the
load-bearing control for both deployment images:

    - **Supply chain.** Every base image MUST be digest-pinned
      (``@sha256:<64 hex>``) — mirrors the SHA-pinned GitHub Actions in
      ``ci.yml``. A floating ``:tag`` is a silent-substitution vector.
    - **Least privilege.** The long-lived server MUST run non-root. The image
      uses the gosu pattern: start as root only to chown the volume, then
      ``exec gosu`` to an unprivileged account. Both halves are asserted.
    - **No baked secret.** Neither the Dockerfile nor the entrypoint may carry
      secret-shaped material, and the build MUST NOT slurp the whole context
      (which would drag ``.env`` into a layer). ``.dockerignore`` MUST exclude
      every secret-/state-bearing path.
        - **Operability.** A ``HEALTHCHECK`` probes the unauth ``/api/health``; the
            server runs exactly one worker with ``--proxy-headers`` (the in-process
            TaskManager single-replica contract).

All assertions are on tracked, CI-visible files; nothing here requires Docker
or a network, so the lockers run in the normal pytest job.
"""

from __future__ import annotations

import ast
import ipaddress
import json
import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from sec_generative_search.config import settings_catalogue

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src" / "sec_generative_search"
_DOCKERFILE_API = _REPO_ROOT / "deploy" / "Dockerfile.api"
_DOCKERFILE_FRONTEND = _REPO_ROOT / "deploy" / "Dockerfile.frontend"
_ENTRYPOINT = _REPO_ROOT / "deploy" / "docker-entrypoint.sh"
_DOCKERIGNORE = _REPO_ROOT / ".dockerignore"
_FRONTEND_DOCKERIGNORE = _REPO_ROOT / "frontend" / ".dockerignore"
_NEXT_CONFIG = _REPO_ROOT / "frontend" / "next.config.ts"
_COMPOSE = _REPO_ROOT / "deploy" / "docker-compose.yml"
_NGINX_CONF = _REPO_ROOT / "deploy" / "nginx" / "nginx.conf"
_GITIGNORE = _REPO_ROOT / ".gitignore"
_CLOUD_API = _REPO_ROOT / "deploy" / "cloud" / "api-service.yaml"
_CLOUD_FRONTEND = _REPO_ROOT / "deploy" / "cloud" / "frontend-service.yaml"
_CLOUD_DIR = _REPO_ROOT / "deploy" / "cloud"
_WORKFLOWS_DIR = _REPO_ROOT / ".github" / "workflows"
_DEPLOY_WORKFLOW = _WORKFLOWS_DIR / "deploy.yml"
_CI_WORKFLOW = _WORKFLOWS_DIR / "ci.yml"
_AUDIT_WORKFLOW = _WORKFLOWS_DIR / "dependency-audit.yml"
_CLOUDBUILD = _REPO_ROOT / "deploy" / "cloudbuild.yaml"
_BUILDKITD_CONFIG = _REPO_ROOT / "deploy" / "buildkitd.toml"
_FRONTEND_PACKAGE_JSON = _REPO_ROOT / "frontend" / "package.json"

_DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}\b")
_ARG_RE = re.compile(r"^ARG\s+([A-Za-z_][A-Za-z0-9_]*)=(.+)$")
_FROM_RE = re.compile(r"^FROM\s+(\S+)")
_VAR_RE = re.compile(r"^\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?$")


def _collect_arg_defaults(dockerfile: str) -> dict[str, str]:
    """Map ``ARG NAME=default`` declarations to their default value."""
    defaults: dict[str, str] = {}
    for line in dockerfile.splitlines():
        match = _ARG_RE.match(line.strip())
        if match:
            defaults[match.group(1)] = match.group(2).strip()
    return defaults


def _collect_base_images(dockerfile: str) -> list[str]:
    """Every base reference on a ``FROM`` line, resolved through ARG defaults."""
    arg_defaults = _collect_arg_defaults(dockerfile)
    resolved: list[str] = []
    for line in dockerfile.splitlines():
        match = _FROM_RE.match(line.strip())
        if not match:
            continue
        token = match.group(1)
        var = _VAR_RE.match(token)
        if var:
            assert var.group(1) in arg_defaults, (
                f"FROM references ${var.group(1)} but no ARG default defines it"
            )
            token = arg_defaults[var.group(1)]
        resolved.append(token)
    return resolved


@pytest.fixture(scope="module")
def dockerfile() -> str:
    return _DOCKERFILE_API.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def entrypoint() -> str:
    return _ENTRYPOINT.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def dockerignore() -> str:
    return _DOCKERIGNORE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def frontend_dockerfile() -> str:
    return _DOCKERFILE_FRONTEND.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def frontend_dockerignore() -> str:
    return _FRONTEND_DOCKERIGNORE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def next_config() -> str:
    return _NEXT_CONFIG.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def arg_defaults(dockerfile: str) -> dict[str, str]:
    return _collect_arg_defaults(dockerfile)


@pytest.fixture(scope="module")
def base_images(dockerfile: str) -> list[str]:
    return _collect_base_images(dockerfile)


# ---------------------------------------------------------------------------
# Files exist
# ---------------------------------------------------------------------------


def test_deployment_artifacts_exist() -> None:
    assert _DOCKERFILE_API.is_file(), "deploy/Dockerfile.api is missing"
    assert _ENTRYPOINT.is_file(), "deploy/docker-entrypoint.sh is missing"
    assert _DOCKERIGNORE.is_file(), ".dockerignore is missing"


# ---------------------------------------------------------------------------
# Supply chain: digest-pinned bases
# ---------------------------------------------------------------------------


_PARSER_DIRECTIVE_RE = re.compile(r"^#\s*([A-Za-z]+)\s*=\s*(\S+)")


@pytest.mark.security
@pytest.mark.parametrize(
    "path", [_DOCKERFILE_API, _DOCKERFILE_FRONTEND], ids=lambda path: path.name
)
def test_dockerfile_syntax_frontend_is_digest_pinned(path: Path) -> None:
    # A `# syntax=` parser directive makes BuildKit pull and RUN that image to
    # parse the Dockerfile — an executor, exactly like the FROM bases, so a
    # floating tag is the same silent-substitution vector. Directives are only
    # honoured in the leading comment block, so scan just that.
    for line in path.read_text(encoding="utf-8").splitlines():
        directive = _PARSER_DIRECTIVE_RE.match(line)
        if directive is None:
            break
        if directive.group(1).lower() == "syntax":
            assert _DIGEST_RE.search(directive.group(2)), (
                f"{path.name}: syntax frontend {directive.group(2)!r} is not "
                "digest-pinned (@sha256:...)"
            )


@pytest.mark.security
def test_every_base_image_is_digest_pinned(base_images: list[str]) -> None:
    assert base_images, "no FROM instruction found in deploy/Dockerfile.api"
    floating = [image for image in base_images if not _DIGEST_RE.search(image)]
    assert not floating, (
        f"base image(s) not digest-pinned (@sha256:...): {floating}. "
        "A floating :tag is a silent-substitution / supply-chain vector."
    )


# ---------------------------------------------------------------------------
# Least privilege: non-root server via the gosu drop pattern
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_image_creates_unprivileged_user(dockerfile: str) -> None:
    assert re.search(r"^RUN\s+useradd\b", dockerfile, re.MULTILINE) or re.search(
        r"^RUN\s+adduser\b", dockerfile, re.MULTILINE
    ), "Dockerfile does not create an unprivileged service account"


@pytest.mark.security
def test_entrypoint_drops_privileges_via_gosu(entrypoint: str) -> None:
    # The final, long-lived process must not be root: the entrypoint execs
    # the server through gosu after the privileged chown.
    assert "gosu" in entrypoint, "entrypoint never drops privileges via gosu"
    assert re.search(r"\bexec\s+gosu\b", entrypoint), (
        "entrypoint must 'exec gosu <user> \"$@\"' so the non-root server is PID 1"
    )
    # And the fallback path (already non-root) must still exec, not fork.
    assert re.search(r"\bexec\s+\"\$@\"", entrypoint), (
        "entrypoint must exec the command so signals reach the server directly"
    )


@pytest.mark.security
def test_dockerfile_does_not_pin_a_root_runtime_user(dockerfile: str) -> None:
    # We intentionally do NOT set `USER appuser` (gosu drops at runtime), but a
    # stray `USER root` as the last USER directive would defeat the pattern.
    user_lines = re.findall(r"^USER\s+(\S+)", dockerfile, re.MULTILINE)
    assert "root" not in user_lines, "Dockerfile pins USER root — defeats the gosu drop"


# ---------------------------------------------------------------------------
# No baked secret
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_no_baked_secret_in_image_definition(dockerfile: str, entrypoint: str) -> None:
    blob = f"{dockerfile}\n{entrypoint}"
    lowered = blob.lower()
    # Obvious secret-shaped tokens. The sk- check is anchored on a word
    # boundary + key-length tail so it flags `sk-proj-...` keys, not the
    # `sk-` buried inside an English word (e.g. "ta[sk-]404s").
    assert not re.search(r"\bsk-[a-z0-9]{8,}", lowered), (
        "Dockerfile/entrypoint contains an sk- API-key-shaped token"
    )
    for needle in ("bearer ", "authorization:", "private key"):
        assert needle not in lowered, (
            f"image definition contains secret-shaped material: {needle!r}"
        )
    # Secret-bearing env knobs must never be ASSIGNED a literal value in the
    # image (referencing them at runtime is fine; only `NAME=<value>` is the
    # leak). Allow `NAME=` empty and `NAME=${VAR}` indirections.
    secret_env = (
        "API_KEY",
        "API_ADMIN_KEY",
        "API_AUTH_PEPPER",
        "DB_ENCRYPTION_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "HUGGING_FACE_TOKEN",
        # The variable the factory actually reads for the (gated) local
        # embedder — ``HUGGING_FACE_TOKEN`` above is a dead knob (F35).
        "HF_TOKEN",
    )
    for name in secret_env:
        bad = re.search(rf"\b{name}=(?!\s|$|\$)\S", blob)
        assert not bad, f"image definition assigns a literal value to {name} — never bake a secret"
    # A build ARG is recorded in the image history even without a default, so
    # a token must never arrive that way (only a BuildKit secret mount would do).
    for name in ("HF_TOKEN", "HUGGING_FACE_TOKEN"):
        assert not re.search(rf"^\s*ARG\s+{name}\b", dockerfile, re.MULTILINE), (
            f"Dockerfile declares ARG {name} — build args persist in the image "
            "history; use RUN --mount=type=secret instead"
        )


@pytest.mark.security
def test_dockerfile_does_not_copy_whole_context(dockerfile: str) -> None:
    # `COPY . .` / `ADD . .` would drag the entire context (incl. a stray
    # `.env`) into a layer. Selective COPYs only.
    for line in dockerfile.splitlines():
        stripped = line.strip()
        assert not re.match(r"^(COPY|ADD)\s+\.(\s|/|$)", stripped), (
            f"image copies the whole build context: {stripped!r}. Copy explicit paths only."
        )


# ---------------------------------------------------------------------------
# .dockerignore excludes every secret-/state-bearing path
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_dockerignore_excludes_secrets_and_state(dockerignore: str) -> None:
    entries = {line.strip() for line in dockerignore.splitlines() if line.strip()}
    required = {
        ".env",
        ".env.*",
        "*.pem",
        "*.key",
        "edgar-identity.txt",
        "data/",
        ".git/",
        ".venv/",
    }
    missing = sorted(required - entries)
    assert not missing, f".dockerignore is missing secret/state exclusions: {missing}"


# ---------------------------------------------------------------------------
# Operability: healthcheck + single-worker proxy-aware server
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_healthcheck_probes_health_endpoint(dockerfile: str) -> None:
    assert "HEALTHCHECK" in dockerfile, "Dockerfile has no HEALTHCHECK"
    assert "/api/health" in dockerfile, "HEALTHCHECK does not probe /api/health"


def test_server_runs_single_worker_behind_proxy(dockerfile: str) -> None:
    # Collapse the CMD continuation lines so flag/value pairs are adjacent.
    flat = re.sub(r"\\\s*\n", " ", dockerfile)
    cmd = next((ln for ln in flat.splitlines() if ln.strip().startswith("CMD")), "")
    assert "uvicorn" in cmd, "CMD does not launch uvicorn"
    assert "create_app" in cmd and "--factory" in cmd, "CMD does not use the create_app factory"
    assert re.search(r'"--workers",\s*"1"', cmd), (
        "uvicorn must run exactly one worker (in-process TaskManager contract)"
    )
    assert "--proxy-headers" in cmd, "uvicorn must run with --proxy-headers behind nginx/GFE"


# ---------------------------------------------------------------------------
# Boot-time egress: tokenizer bake + model-cache placement (F25)
#
#   - The tiktoken BPE files are fetched in the BUILDER stage into a cache
#     under /opt/venv — the only tree the runtime stage inherits — and the
#     runtime ENV names the same path. Without this the API lifespan downloads
#     cl100k_base from Azure blob storage on every fresh container.
#   - The image's HF_HOME sits on the /app/data volume, and the entrypoint's
#     fallback default names the same path (the entrypoint re-owns it).
# ---------------------------------------------------------------------------

_TIKTOKEN_ENCODINGS = ("cl100k_base",)


def _dockerfile_stages(dockerfile: str) -> dict[str, str]:
    """Map each ``FROM … AS <name>`` stage to its instructions.

    Comment lines are dropped and ``\\``-continuations joined, so a path
    quoted in a comment can never satisfy an assertion.
    """
    lines = [ln for ln in dockerfile.splitlines() if not ln.lstrip().startswith("#")]
    flat = re.sub(r"\\\s*\n", " ", "\n".join(lines))
    stages: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in flat.splitlines():
        match = re.match(r"^FROM\s+\S+\s+AS\s+(\S+)", line.strip(), re.IGNORECASE)
        if match:
            current = stages.setdefault(match.group(1), [])
            continue
        if current is not None:
            current.append(line)
    return {name: "\n".join(body) for name, body in stages.items()}


def _env_value(stage: str, name: str) -> str | None:
    """Last value an ``ENV`` instruction in *stage* assigns to *name*."""
    values = [
        m.group(1)
        for line in stage.splitlines()
        if line.strip().startswith("ENV")
        for m in re.finditer(rf"\b{name}=(\"[^\"]*\"|\S+)", line)
    ]
    return values[-1].strip('"') if values else None


def test_tiktoken_encodings_are_baked_into_the_inherited_venv(dockerfile: str) -> None:
    stages = _dockerfile_stages(dockerfile)
    assert {"builder", "runtime"} <= set(stages), f"expected builder + runtime stages: {stages}"
    builder, runtime = stages["builder"], stages["runtime"]

    cache_dir = _env_value(builder, "TIKTOKEN_CACHE_DIR")
    assert cache_dir, "builder stage never sets TIKTOKEN_CACHE_DIR before the prefetch"
    assert cache_dir.startswith("/opt/venv/"), (
        f"TIKTOKEN_CACHE_DIR={cache_dir!r} is outside /opt/venv — the runtime stage "
        "inherits the builder only through COPY --from=builder /opt/venv, so the "
        "baked BPE files would be lost"
    )
    assert re.search(r"^COPY\s+--from=builder\s+/opt/venv\s+/opt/venv", runtime, re.M), (
        "runtime stage no longer inherits /opt/venv from the builder"
    )
    assert _env_value(runtime, "TIKTOKEN_CACHE_DIR") == cache_dir, (
        "runtime TIKTOKEN_CACHE_DIR must name the builder's baked cache — otherwise "
        "tiktoken falls back to <tmp>/data-gym-cache and downloads at boot"
    )

    # The prefetch must run AFTER the cache ENV (else it fills /tmp) and name
    # every encoding the codebase can reach.
    env_at = builder.find("TIKTOKEN_CACHE_DIR=")
    prefetch = [
        (builder.find(line), line)
        for line in builder.splitlines()
        if line.strip().startswith("RUN") and "get_encoding" in line
    ]
    assert prefetch, "builder stage never prefetches the tiktoken encodings"
    position, command = prefetch[-1]
    assert position > env_at, "tiktoken prefetch runs before TIKTOKEN_CACHE_DIR is set"
    baked = set(re.findall(r"get_encoding\(['\"]([^'\"]+)['\"]\)", command))
    assert baked == set(_TIKTOKEN_ENCODINGS), (
        f"tiktoken prefetch bakes {sorted(baked)}; expected exactly "
        f"{sorted(_TIKTOKEN_ENCODINGS)} (what the code reaches)"
    )


def test_tiktoken_prefetch_covers_exactly_the_encodings_the_code_reaches() -> None:
    # The baked cache is root-owned and read-only to the server; with a
    # user-specified TIKTOKEN_CACHE_DIR tiktoken RAISES on a failed cache
    # write instead of downloading. So an encoding outside the baked set is a
    # hard failure at runtime, not a slow path — keep the set exhaustive, and
    # exact: an encoding nothing reaches is dead weight in every image.
    #
    # Every encoding must be named literally (``get_encoding("…")``) so this
    # scan can see it. ``encoding_for_model`` maps a *model slug* to an
    # encoding at runtime — the per-adapter ``count_tokens`` did that for
    # every catalogued slug (reaching o200k_base) and was removed as dead
    # code (F34). Reintroducing it means walking the catalogue
    # here again and extending the prefetch.
    src = _REPO_ROOT / "src" / "sec_generative_search"
    reached: set[str] = set()
    dynamic: list[str] = []
    for path in src.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr == "encoding_for_model":
                dynamic.append(f"{path.relative_to(src)}:{node.lineno}")
            if node.func.attr == "get_encoding":
                arg = node.args[0] if node.args else None
                assert isinstance(arg, ast.Constant) and isinstance(arg.value, str), (
                    f"{path.relative_to(src)}:{node.lineno} names an encoding "
                    "dynamically — this lock (and the image bake) cannot see it"
                )
                reached.add(arg.value)
    assert dynamic == [], f"slug-to-encoding lookups the bake cannot cover: {dynamic}"
    assert reached == set(_TIKTOKEN_ENCODINGS), (
        f"code reaches {sorted(reached)}; the image bakes {sorted(_TIKTOKEN_ENCODINGS)} — "
        "keep the Dockerfile prefetch and _TIKTOKEN_ENCODINGS equal to what is reached"
    )


def test_hf_home_is_on_the_volume_and_matches_the_entrypoint(
    dockerfile: str, entrypoint: str
) -> None:
    runtime = _dockerfile_stages(dockerfile)["runtime"]
    hf_home = _env_value(runtime, "HF_HOME")
    assert hf_home, "runtime stage never sets HF_HOME"
    volumes = re.findall(r'^VOLUME\s+\[\s*"([^"]+)"', runtime, re.MULTILINE)
    assert volumes, "runtime stage declares no VOLUME"
    assert any(hf_home.startswith(v.rstrip("/") + "/") for v in volumes), (
        f"HF_HOME={hf_home!r} is not under a declared VOLUME {volumes} — the gated "
        "embedder weights would be re-downloaded on every new container"
    )
    fallback = re.search(r'HF_HOME="\$\{HF_HOME:-([^}]+)\}"', entrypoint)
    assert fallback, "entrypoint no longer defaults HF_HOME"
    assert fallback.group(1) == hf_home, (
        f"entrypoint HF_HOME default {fallback.group(1)!r} != image HF_HOME "
        f"{hf_home!r} — the entrypoint would create/re-own the wrong directory"
    )


@pytest.mark.security
def test_dockerfile_never_bakes_a_wildcard_trusted_proxy_set(dockerfile: str) -> None:
    # M2 regression lock. `--forwarded-allow-ips *` puts uvicorn's
    # _TrustedHosts into always_trust mode, where get_trusted_client_host()
    # returns the LEFTMOST X-Forwarded-For entry. nginx forwards
    # `$proxy_add_x_forwarded_for`, which APPENDS the real peer to the RIGHT of
    # whatever the client sent — so the leftmost value is fully
    # client-controlled and `scope["client"]` (the per-IP rate-limit key)
    # becomes rotatable per request. The trusted set must be
    # deployment-supplied via $FORWARDED_ALLOW_IPS and always bounded.
    flat = re.sub(r"\\\s*\n", " ", dockerfile)
    assert "--forwarded-allow-ips" not in flat, (
        "Dockerfile bakes --forwarded-allow-ips; the trusted-proxy set must come "
        "from the deployment ($FORWARDED_ALLOW_IPS), never the image"
    )
    assert not re.search(r'FORWARDED_ALLOW_IPS[=:]\s*["\']?\*', flat), (
        "Dockerfile sets a wildcard FORWARDED_ALLOW_IPS — every per-IP rate-limit "
        "window becomes spoofable via X-Forwarded-For"
    )


# ---------------------------------------------------------------------------
# Dependency layers independent of src/ + the hash-pinned image lock (F26)
#
#   - LAYER CACHE. The builder stage — whose /opt/venv the runtime inherits —
#     takes exactly one file from the build context: the compiled lock. A
#     source edit then never re-runs the dependency install and never changes
#     the multi-GB venv layer; the application arrives as a wheel from its own
#     stage and is installed last.
#   - SUPPLY CHAIN. Every third-party package except torch comes from that
#     lock under --require-hashes --no-deps, and the application wheel installs
#     with --no-deps --no-index — nothing resolves outside the lock.
#   - LOCK INTEGRITY. The lock is ==-pinned and sha256-hashed, PyPI-only, omits
#     torch (its wheel index is a build-arg), and still satisfies every
#     dependency pyproject.toml declares for the baked extras.
# ---------------------------------------------------------------------------

_API_LOCK = _REPO_ROOT / "deploy" / "requirements.txt"
_API_LOCK_IN_CONTEXT = "deploy/requirements.txt"
_DEV_LOCK = _REPO_ROOT / "deploy" / "requirements-dev.txt"
_DEV_INPUT = _REPO_ROOT / "deploy" / "requirements-dev.in"
# The image's build backends, installed by hash so the image builds with
# --no-build-isolation: hatchling for the wheel (project stage), setuptools for
# the image lock's source-only pysqlcipher3 (builder stage, until WI-1.5).
_BUILD_LOCK = _REPO_ROOT / "deploy" / "requirements-build.txt"
_BUILD_LOCK_IN_CONTEXT = "deploy/requirements-build.txt"
_SDIST_LOCK = _REPO_ROOT / "deploy" / "requirements-sdist.txt"
_SDIST_LOCK_IN_CONTEXT = "deploy/requirements-sdist.txt"
_LOCK_REFRESH_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "lock-refresh.yml"
_PYPROJECT = _REPO_ROOT / "pyproject.toml"
# The extras Dockerfile.api bakes — the lock is compiled from exactly these.
_IMAGE_EXTRAS = ("encryption", "metrics", "local-embeddings")
# Installed from the TORCH_INDEX_URL build-arg (CPU default, CUDA opt-in), so
# no single set of lock hashes can fit it.
_INDEX_RESOLVED_PACKAGES = frozenset({"torch"})
# The image's marker environment (python:3.12-slim-bookworm, x86_64).
_IMAGE_MARKER_ENV = {
    "python_version": "3.12",
    "python_full_version": "3.12.16",
    "sys_platform": "linux",
    "platform_system": "Linux",
    "platform_machine": "x86_64",
    "os_name": "posix",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
}
_LOCK_PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+)")
_LOCK_HASH_RE = re.compile(r"--hash=sha256:[0-9a-f]{64}(?:\s|$)")
# pip options that consume the next token as their value.
_PIP_VALUE_OPTIONS = frozenset(
    {
        "-r",
        "--requirement",
        "-c",
        "--constraint",
        "-i",
        "--index-url",
        "--extra-index-url",
        "-f",
        "--find-links",
        "--trusted-host",
        "-w",
        "--wheel-dir",
    }
)
# pip options that point at a package source other than the default index.
_PIP_SOURCE_OPTIONS = frozenset(
    {"-i", "--index-url", "--extra-index-url", "-f", "--find-links", "--trusted-host"}
)


@pytest.fixture(scope="module")
def api_lock() -> str:
    return _API_LOCK.read_text(encoding="utf-8")


def _lock_requirement_lines(lock: str) -> list[str]:
    """Logical lines of a requirements file: comments dropped, ``\\`` joined."""
    kept = [line for line in lock.splitlines() if not line.lstrip().startswith("#")]
    joined = re.sub(r"\\\s*\n", " ", "\n".join(kept))
    return [line.strip() for line in joined.splitlines() if line.strip()]


def _lock_pins(lock: str) -> dict[str, str]:
    """Canonical package name → pinned version for every ``==`` entry."""
    pins: dict[str, str] = {}
    for line in _lock_requirement_lines(lock):
        match = _LOCK_PIN_RE.match(line)
        if match:
            pins[canonicalize_name(match.group(1))] = match.group(2)
    return pins


def _context_copy_sources(line: str) -> list[str]:
    """Build-context sources of a ``COPY`` line (``[]`` for ``COPY --from=``)."""
    tokens = line.split()
    if not tokens or tokens[0] != "COPY" or any(t.startswith("--from=") for t in tokens):
        return []
    operands = [t for t in tokens[1:] if not t.startswith("--")]
    return operands[:-1]


def _pip_commands(stage: str) -> list[str]:
    """Every ``pip …`` command a stage runs, in order (``RUN`` split on ``&&``)."""
    commands: list[str] = []
    for line in stage.splitlines():
        stripped = line.strip()
        if stripped.startswith("RUN "):
            commands += [
                part.strip()
                for part in stripped[len("RUN ") :].split("&&")
                if part.strip().startswith("pip ")
            ]
    return commands


def _parse_pip(command: str) -> tuple[str, dict[str, str | None], list[str]]:
    """Split a ``pip`` command into (sub-command, options, positionals)."""
    tokens = shlex.split(command)
    options: dict[str, str | None] = {}
    positionals: list[str] = []
    rest = iter(tokens[2:])
    for token in rest:
        if not token.startswith("-"):
            positionals.append(token)
            continue
        name, has_value, value = token.partition("=")
        if has_value:
            options[name] = value
        elif name in _PIP_VALUE_OPTIONS:
            options[name] = next(rest, "")
        else:
            options[name] = None
    return tokens[1], options, positionals


def test_api_dependency_layers_are_independent_of_the_source_tree(dockerfile: str) -> None:
    stages = _dockerfile_stages(dockerfile)
    builder, runtime = stages["builder"], stages["runtime"]

    builder_sources = [
        source for line in builder.splitlines() for source in _context_copy_sources(line.strip())
    ]
    assert builder_sources == [_SDIST_LOCK_IN_CONTEXT, _API_LOCK_IN_CONTEXT], (
        f"the builder stage copies {builder_sources} from the build context — it must "
        f"take only {_SDIST_LOCK_IN_CONTEXT} and {_API_LOCK_IN_CONTEXT}, or a "
        "source/metadata edit busts the dependency install and the multi-GB venv "
        "layer the runtime inherits"
    )

    source_stages = sorted(
        name
        for name, body in stages.items()
        for line in body.splitlines()
        for source in _context_copy_sources(line.strip())
        if source.split("/")[0] == "src"
    )
    assert len(source_stages) == 1, f"expected exactly one stage to copy src/: {source_stages}"
    (project_stage,) = source_stages
    assert project_stage not in {"builder", "runtime"}, (
        f"src/ is copied into the {project_stage!r} stage — it must reach the image "
        "only as a wheel built in its own stage"
    )

    lines = [line.strip() for line in runtime.splitlines()]
    venv_at = next(
        (i for i, ln in enumerate(lines) if re.match(r"^COPY\s+--from=builder\s+/opt/venv\s", ln)),
        None,
    )
    wheel_at = next(
        (i for i, ln in enumerate(lines) if ln.startswith(f"COPY --from={project_stage} ")),
        None,
    )
    install_at = next(
        (i for i, ln in enumerate(lines) if ln.startswith("RUN ") and ".whl" in ln), None
    )
    assert None not in (venv_at, wheel_at, install_at), (
        "runtime must COPY the builder venv, then COPY + install the application wheel"
    )
    assert venv_at < wheel_at < install_at, (
        "the application wheel must be installed AFTER the venv COPY — the small "
        "per-edit layer goes last so the venv layer above stays cached"
    )


@pytest.mark.security
@pytest.mark.decision("D46")
def test_api_image_installs_third_party_code_only_from_the_hashed_lock(dockerfile: str) -> None:
    # Supply-chain lock: the ONLY sanctioned pip invocations are the hashed build
    # backends, torch from the TORCH_INDEX_URL build-arg, the hash-pinned lock,
    # and our own wheel. Any other `pip install <pkg>` (pip's own self-upgrade
    # included) would resolve an unpinned, unhashed package straight from an
    # index; pip itself is the digest-pinned base image's.
    stages = _dockerfile_stages(dockerfile)

    def destination(stage: str, source: str) -> str:
        return next(
            line.split()[-1]
            for line in stages[stage].splitlines()
            if _context_copy_sources(line.strip()) == [source]
        )

    lock_dest = destination("builder", _API_LOCK_IN_CONTEXT)
    sdist_dest = destination("builder", _SDIST_LOCK_IN_CONTEXT)
    build_dests = {
        name: destination(name, _BUILD_LOCK_IN_CONTEXT)
        for name, body in stages.items()
        if _BUILD_LOCK_IN_CONTEXT in body
    }
    sequence: dict[str, list[str]] = {name: [] for name in stages}
    for name, body in stages.items():
        for command in _pip_commands(body):
            sub, options, positionals = _parse_pip(command)
            where = f"[{name}] {command!r}"
            if sub == "check":
                sequence[name].append("check")
                continue
            if sub == "wheel":
                assert "--no-deps" in options, (
                    f"{where}: `pip wheel` without --no-deps also collects dependency "
                    "wheels, which the runtime would then install unhashed"
                )
                assert "--no-build-isolation" in options, (
                    f"{where}: build isolation fetches hatchling unhashed; install it "
                    f"from {_BUILD_LOCK_IN_CONTEXT} and build without isolation"
                )
                assert not _PIP_SOURCE_OPTIONS & options.keys(), f"{where}: extra index"
                sequence[name].append("wheel")
                continue
            assert sub == "install", f"{where}: unexpected pip sub-command"
            if positionals and all(p.endswith(".whl") for p in positionals):
                assert "--no-deps" in options and "--no-index" in options, (
                    f"{where}: the application wheel must install with --no-deps "
                    "--no-index — every dependency is already in the venv from the lock"
                )
                sequence[name].append("wheel-install")
            elif "-r" in options or "--requirement" in options:
                requirement_file = options.get("-r") or options.get("--requirement")
                kinds = {
                    (name, lock_dest): "lock",
                    (name, sdist_dest): "sdist-lock",
                    (name, build_dests.get(name)): "build-lock",
                }
                kind = kinds.get((name, requirement_file))
                assert kind is not None and (kind != "lock" or name == "builder"), (
                    f"{where}: installs a requirements file other than a copied lock"
                )
                assert "--require-hashes" in options and "--no-deps" in options, (
                    f"{where}: a lock must install with --require-hashes (every "
                    "artefact matches a pinned sha256) and --no-deps (nothing outside it)"
                )
                if kind == "lock":
                    assert "--no-build-isolation" in options, (
                        f"{where}: build isolation fetches pysqlcipher3's setuptools "
                        f"unhashed; it comes from {_SDIST_LOCK_IN_CONTEXT} instead"
                    )
                assert not positionals, f"{where}: extra packages beside the lock"
                assert not _PIP_SOURCE_OPTIONS & options.keys(), (
                    f"{where}: the lock must resolve from the default index only"
                )
                sequence[name].append(kind)
            elif len(positionals) == 1 and re.match(r"^torch==[0-9.]+$", positionals[0]):
                assert options == {"--index-url": "${TORCH_INDEX_URL}"}, (
                    f"{where}: torch must come from the TORCH_INDEX_URL build-arg alone"
                )
                sequence[name].append("torch")
            else:
                raise AssertionError(
                    f"{where}: unsanctioned `pip install` — third-party code must come "
                    f"from the hash-pinned {_API_LOCK_IN_CONTEXT}, never an ad-hoc resolve"
                )

    assert sequence["builder"] == ["sdist-lock", "torch", "lock", "check"], (
        "builder must install setuptools by hash (before torch, which would bring it "
        "unhashed), then torch, then the hashed lock, then `pip check`: "
        f"{sequence['builder']}"
    )
    wheel_stages = [n for n, steps in sequence.items() if "wheel" in steps]
    assert len(wheel_stages) == 1 and sequence[wheel_stages[0]] == ["build-lock", "wheel"], (
        f"the wheel stage must install hatchling by hash, then build: {sequence}"
    )
    assert sequence["runtime"] == ["wheel-install", "check"], (
        "runtime must install only the application wheel and then `pip check` "
        f"(fails the build if the lock no longer satisfies pyproject.toml): {sequence['runtime']}"
    )
    assert sum(steps.count("wheel") for steps in sequence.values()) == 1, (
        "exactly one stage must build the application wheel"
    )


@pytest.mark.security
@pytest.mark.decision("D46")
def test_api_lock_is_fully_pinned_hashed_and_pypi_only(api_lock: str) -> None:
    lines = _lock_requirement_lines(api_lock)
    assert lines, f"{_API_LOCK_IN_CONTEXT} is empty"
    for line in lines:
        assert not line.startswith("-"), (
            f"the lock carries a pip option line {line.split()[0]!r}: index / "
            "find-links / trusted-host / editable lines let it pull from somewhere "
            "other than PyPI (dependency confusion) or bypass the hash check"
        )
        assert "://" not in line and " @ " not in line, (
            f"the lock carries a URL / VCS / path requirement: {line[:80]!r}"
        )
        match = _LOCK_PIN_RE.match(line)
        assert match, f"lock entry is not an exact `==` pin: {line[:80]!r}"
        assert _LOCK_HASH_RE.search(line), (
            f"lock entry {match.group(1)}=={match.group(2)} carries no sha256 hash — "
            "pip --require-hashes would refuse the whole install"
        )
    leaked = sorted(
        name
        for name in _lock_pins(api_lock)
        if name in _INDEX_RESOLVED_PACKAGES or name.startswith("nvidia-") or name == "triton"
    )
    assert not leaked, (
        f"the lock pins {leaked}: torch comes from the TORCH_INDEX_URL build-arg, and "
        "nvidia-*/triton mean it was compiled against the CUDA torch (GBs of GPU "
        "runtime in the CPU image). Recompile with `--torch-backend cpu "
        "--no-emit-package torch` (see the lock header)"
    )


@pytest.mark.security
@pytest.mark.decision("D46")
def test_api_lock_satisfies_every_dependency_the_image_declares(
    api_lock: str, dockerfile: str
) -> None:
    # A stale lock silently overrides pyproject.toml: raising a lower bound, or
    # excluding a bad release, does nothing to the image until the lock is
    # recompiled. The motivating case is `fastapi>=0.115,!=0.136.3` — 0.136.3
    # is the compromised release (MAL-2026-4750); a lock pinning it would ship
    # the malware no matter what pyproject.toml says.
    project = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]
    declared = [Requirement(spec) for spec in project["dependencies"]]
    for extra in _IMAGE_EXTRAS:
        declared += [Requirement(spec) for spec in project["optional-dependencies"][extra]]

    pins = _lock_pins(api_lock)
    problems: list[str] = []
    for requirement in declared:
        name = canonicalize_name(requirement.name)
        if name in _INDEX_RESOLVED_PACKAGES:
            continue
        if requirement.marker is not None and not requirement.marker.evaluate(_IMAGE_MARKER_ENV):
            continue
        pinned = pins.get(name)
        if pinned is None:
            problems.append(f"{requirement} — not in the lock")
        elif not requirement.specifier.contains(Version(pinned), prereleases=True):
            problems.append(f"{requirement} — the lock pins {pinned}")
    assert not problems, (
        f"{_API_LOCK_IN_CONTEXT} no longer satisfies pyproject.toml: {problems}. "
        "Recompile it with the command in its header, in the same commit"
    )

    # torch is the one declared dependency outside the lock: the Dockerfile pins it
    # by exact version, which must satisfy pyproject.toml's specifier.
    declared_torch = {r.specifier for r in declared if canonicalize_name(r.name) == "torch"}
    installed_torch = {
        Requirement(positional).specifier
        for command in _pip_commands(_dockerfile_stages(dockerfile)["builder"])
        for positional in _parse_pip(command)[2]
        if re.match(r"^torch\b", positional)
    }
    assert len(installed_torch) == 1 and declared_torch, "Dockerfile.api must install torch once"
    (pin,) = installed_torch
    match = re.fullmatch(r"==([0-9.]+)", str(pin))
    assert match, f"Dockerfile.api must pin torch by exact version, not {pin}"
    assert all(spec.contains(match.group(1)) for spec in declared_torch), (
        f"Dockerfile.api pins torch {pin}, outside pyproject.toml's {declared_torch}"
    )


@pytest.mark.security
@pytest.mark.decision("D46")
def test_dev_lock_is_hashed_and_agrees_with_the_image_lock(api_lock: str) -> None:
    lock = _DEV_LOCK.read_text(encoding="utf-8")
    lines = _lock_requirement_lines(lock)
    assert lines
    for line in lines:
        assert _LOCK_PIN_RE.match(line) and _LOCK_HASH_RE.search(line), line[:80]
        assert "://" not in line and " @ " not in line, line[:80]
    image, dev = _lock_pins(api_lock), _lock_pins(lock)
    assert {n: dev[n] for n in image.keys() & dev.keys()} == {
        n: image[n] for n in image.keys() & dev.keys()
    }, "the two locks disagree: run deploy/compile-locks.sh"

    # The input file repeats pyproject's `dev` and `test` extras, and the lock meets them.
    extras = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    declared = {str(Requirement(spec)) for extra in ("dev", "test") for spec in extras[extra]}
    listed = {
        str(Requirement(line.strip()))
        for line in _DEV_INPUT.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert listed == declared, "deploy/requirements-dev.in must equal the dev and test extras"
    for requirement in map(Requirement, declared):
        pinned = dev[canonicalize_name(requirement.name)]
        assert requirement.specifier.contains(Version(pinned)), f"{requirement}: {pinned}"


@pytest.mark.security
@pytest.mark.decision("D46")
def test_build_backend_locks_are_hashed_and_agree_with_the_image_lock(api_lock: str) -> None:
    # The image builds with --no-build-isolation, so its build backends come
    # from these two locks, by hash, instead of pip fetching them unhashed.
    image = _lock_pins(api_lock)
    locks = {}
    for path in (_BUILD_LOCK, _SDIST_LOCK):
        text = path.read_text(encoding="utf-8")
        lines = _lock_requirement_lines(text)
        assert lines, f"{path.name} is empty"
        for line in lines:
            assert _LOCK_PIN_RE.match(line) and _LOCK_HASH_RE.search(line), line[:80]
            assert not line.startswith("-"), line[:80]
            assert "://" not in line and " @ " not in line, line[:80]
        pins = _lock_pins(text)
        shared = image.keys() & pins.keys()
        assert {n: pins[n] for n in shared} == {n: image[n] for n in shared}, (
            f"{path.name} disagrees with the image lock: run deploy/compile-locks.sh"
        )
        assert "pip" not in pins, f"{path.name}: pip stays the base image's own"
        locks[path] = pins

    # The sdist lock holds setuptools alone, at the image lock's own pin; the
    # build lock meets pyproject.toml's [build-system] requirements.
    assert set(locks[_SDIST_LOCK]) == {"setuptools"}
    assert locks[_SDIST_LOCK]["setuptools"] == image["setuptools"]
    build_system = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["build-system"]
    for spec in build_system["requires"]:
        requirement = Requirement(spec)
        pinned = locks[_BUILD_LOCK].get(canonicalize_name(requirement.name))
        assert pinned and requirement.specifier.contains(Version(pinned)), spec


@pytest.mark.security
@pytest.mark.decision("D46", "D127")
def test_python_is_one_exact_version_everywhere(dockerfile: str) -> None:
    version = _IMAGE_MARKER_ENV["python_full_version"]
    assert f"# Current pin: python {version}-slim-bookworm." in dockerfile
    compile_script = (_REPO_ROOT / "deploy" / "compile-locks.sh").read_text(encoding="utf-8")
    assert f"python_version={version}\n" in compile_script
    for lock in (_API_LOCK, _DEV_LOCK, _BUILD_LOCK, _SDIST_LOCK):
        assert f"--python-version {version} " in lock.read_text(encoding="utf-8")
    seen = 0
    for workflow in _WORKFLOW_FILES:
        for job in yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"].values():
            for step in job.get("steps", []):
                if "actions/setup-python@" in step.get("uses", ""):
                    seen += 1
                    assert step["with"]["python-version"] == version, workflow.name
    assert seen >= 6


@pytest.mark.security
@pytest.mark.decision("D46")
def test_lock_refresh_keeps_the_write_token_away_from_third_party_code() -> None:
    text = _LOCK_REFRESH_WORKFLOW.read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    assert workflow["name"] != "CI"
    assert set(_workflow_triggers(text)) == {"schedule", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert set(jobs) == {"compile", "pull-request"}
    # The job that runs uv has the read-only token and leaves no credential on disk.
    assert "permissions" not in jobs["compile"]
    assert jobs["compile"]["steps"][0]["with"]["persist-credentials"] is False
    # The job that can write runs git, gh and GitHub's own actions, nothing else.
    writer = jobs["pull-request"]
    assert writer["permissions"] == {"contents": "write", "pull-requests": "write"}
    runs = "\n".join(step.get("run", "") for step in writer["steps"])
    script = re.sub(r"\\\n\s*", " ", runs)
    lines = [line.split() for line in script.splitlines() if line.strip()]
    heads = {" ".join(line[:2]) if line[0] == "if" else line[0] for line in lines}
    assert heads == {"if git", "if [", "git", "gh", "echo", "exit", "fi"}
    assert re.findall(r"\$\((\w+)|`|\||&&", script) == ["gh"], "an unreviewed sub-command"
    assert all(s["uses"].startswith("actions/") for s in writer["steps"] if "uses" in s)
    # It pushes to its own branch only.
    assert re.findall(r"git push.*", text) == [
        "git push --force origin HEAD:refs/heads/bot/lock-refresh"
    ]


# The branch the scheduled workflows audit and refresh. Becomes "main" right before
# development is merged into main for 1.0, together with both workflows.
_SCHEDULED_WORKFLOWS_BRANCH = "development"


@pytest.mark.decision("D46")
def test_scheduled_workflows_work_on_the_branch_under_development() -> None:
    # Their copies on main are the ones GitHub runs, so a checkout without a ref
    # would read main's locks, not the ones being developed.
    for workflow, expected in ((_AUDIT_WORKFLOW, 1), (_LOCK_REFRESH_WORKFLOW, 2)):
        jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
        refs = [
            step.get("with", {}).get("ref")
            for job in jobs.values()
            for step in job["steps"]
            if step.get("uses", "").startswith("actions/checkout@")
        ]
        assert refs == [_SCHEDULED_WORKFLOWS_BRANCH] * expected, workflow.name
    # The pull request is looked up and opened against the same branch.
    bases = re.findall(r"--base (\S+)", _LOCK_REFRESH_WORKFLOW.read_text(encoding="utf-8"))
    assert bases == [_SCHEDULED_WORKFLOWS_BRANCH] * 2


@pytest.mark.decision("D46")
def test_scheduled_workflows_match_the_locks_by_pattern() -> None:
    # main's copies stay as they are until 1.0, so a lock deleted on development
    # (requirements-sdist.txt at WI-1.5) must not be named in them. The image lock is
    # the exception: the audit gives it alone the reviewed ignores.
    named = re.compile(r"deploy/requirements[\w-]*\.txt")
    refresh = yaml.safe_load(_LOCK_REFRESH_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    audit = yaml.safe_load(_AUDIT_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    assert named.findall(str(refresh)) == []
    assert named.findall(str(audit)) == [_API_LOCK_IN_CONTEXT]
    uploads = [
        s["with"]["path"] for s in refresh["compile"]["steps"] if "path" in s.get("with", {})
    ]
    assert uploads == ["deploy/requirements*.txt"]
    script = refresh["pull-request"]["steps"][-1]["run"]
    assert script.count("-- 'deploy/requirements*.txt'") == 2
    assert "for lock in deploy/requirements-*.txt" in str(audit)


@pytest.mark.parametrize(
    "path",
    [
        _API_LOCK_IN_CONTEXT,
        "deploy/requirements-dev.txt",
        _BUILD_LOCK_IN_CONTEXT,
        _SDIST_LOCK_IN_CONTEXT,
        "deploy/buildkitd.toml",
    ],
)
def test_committed_build_inputs_are_not_git_ignored(path: str) -> None:
    # `gcloud builds submit` derives its upload set from .gitignore (the repo has
    # no .gcloudignore), so an ignored build input never reaches Cloud Build —
    # even if the file was force-added to git. The lock needs the
    # `!deploy/requirements.txt` carve-out because `*.txt` is ignored repo-wide.
    # --no-index tests the rules, not the index.
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    result = subprocess.run(  # noqa: S603 — fixed argv, no shell
        [git, "check-ignore", "-q", "--no-index", path],
        cwd=_REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if result.returncode == 128:
        pytest.skip("not a git work tree")
    assert result.returncode == 1, (
        f"{path} matches a .gitignore rule — neither git nor `gcloud builds submit` "
        "would carry it; add a carve-out"
    )


def test_dockerignore_keeps_nested_bytecode_out_of_the_context(dockerignore: str) -> None:
    # A bare `__pycache__/` matches the context root only; src/**/__pycache__
    # would ride along and every local test run would rewrite the `COPY src`
    # input, busting its layer cache without a source edit.
    entries = {line.strip().rstrip("/") for line in dockerignore.splitlines()}
    for pattern in ("**/__pycache__", "**/*.py[cod]"):
        assert pattern in entries, f".dockerignore does not exclude nested {pattern!r}"


# ==========================================================================
# Frontend image (deploy/Dockerfile.frontend) — the frontend-image-keyless
# half of the deployment lockers.
# ===========================================================================


def test_frontend_artifacts_exist() -> None:
    assert _DOCKERFILE_FRONTEND.is_file(), "deploy/Dockerfile.frontend is missing"
    assert _FRONTEND_DOCKERIGNORE.is_file(), "frontend/.dockerignore is missing"


@pytest.mark.security
def test_frontend_every_base_image_is_digest_pinned(frontend_dockerfile: str) -> None:
    base_images = _collect_base_images(frontend_dockerfile)
    assert base_images, "no FROM instruction found in deploy/Dockerfile.frontend"
    floating = [image for image in base_images if not _DIGEST_RE.search(image)]
    assert not floating, (
        f"frontend base image(s) not digest-pinned (@sha256:...): {floating}. "
        "A floating :tag is a silent-substitution / supply-chain vector."
    )


@pytest.mark.security
def test_frontend_runs_non_root(frontend_dockerfile: str) -> None:
    # The frontend is stateless (no mounted data volume), so there is no gosu
    # chown dance — the image must instead drop to a non-root user with a plain
    # `USER` directive, and the LAST such directive must not be root.
    user_lines = re.findall(r"^USER\s+(\S+)", frontend_dockerfile, re.MULTILINE)
    assert user_lines, "frontend Dockerfile never sets a non-root USER"
    assert user_lines[-1] != "root", "frontend Dockerfile's final USER is root"
    assert user_lines[-1] not in {"0", "0:0"}, "frontend Dockerfile's final USER is uid 0"


@pytest.mark.security
def test_frontend_image_is_keyless(frontend_dockerfile: str) -> None:
    # The frontend bakes NO secret. The operator/admin keys live only in the
    # Next server-side admin-session Map (minted at runtime via WelcomeGate);
    # the only runtime env knob is SEC_API_BASE_URL, and even that is supplied
    # at run time, never assigned a literal in the image.
    lowered = frontend_dockerfile.lower()
    assert not re.search(r"\bsk-[a-z0-9]{8,}", lowered), (
        "frontend Dockerfile contains an sk- API-key-shaped token"
    )
    for needle in ("bearer ", "authorization:", "private key"):
        assert needle not in lowered, (
            f"frontend image definition contains secret-shaped material: {needle!r}"
        )
    # No secret-bearing env knob may be ASSIGNED a literal value. A bare
    # `NAME=` or a `NAME=${VAR}` indirection is fine; `NAME=<value>` is a leak.
    # NEXT_PUBLIC_* is doubly forbidden a key — it would ship to the browser.
    secret_env = (
        "API_KEY",
        "API_ADMIN_KEY",
        "API_AUTH_PEPPER",
        "DB_ENCRYPTION_KEY",
        "SEC_API_BASE_URL",
        "NEXT_PUBLIC_API_KEY",
        "NEXT_PUBLIC_ADMIN_KEY",
        "NEXT_PUBLIC_SEC_API_BASE_URL",
    )
    for name in secret_env:
        bad = re.search(rf"\b{name}=(?!\s|$|\$)\S", frontend_dockerfile)
        assert not bad, f"frontend image assigns a literal value to {name} — never bake a key / URL"
    # Belt-and-braces: the admin key must NEVER be shipped to the browser via a
    # NEXT_PUBLIC_ env var of any name.
    assert not re.search(r"\bNEXT_PUBLIC_\w*(?:ADMIN|API_KEY|PEPPER)", frontend_dockerfile), (
        "frontend image exposes a key via a NEXT_PUBLIC_* env var — reaches the browser"
    )


@pytest.mark.security
def test_frontend_does_not_copy_whole_context(frontend_dockerfile: str) -> None:
    # `COPY . .` / `ADD . .` would drag the entire context (incl. a stray
    # `.env`) into a build layer. Selective COPYs only; `.dockerignore` is a
    # backstop, not the only line of defence.
    for line in frontend_dockerfile.splitlines():
        stripped = line.strip()
        assert not re.match(r"^(COPY|ADD)\s+\.(\s|/|$)", stripped), (
            f"frontend image copies the whole build context: {stripped!r}. "
            "Copy explicit paths only."
        )


@pytest.mark.security
def test_frontend_install_is_frozen_lockfile(frontend_dockerfile: str) -> None:
    # A non-frozen `pnpm install` would let the image drift from the committed
    # lockfile — a supply-chain surface. Corepack provisions the pinned pnpm.
    assert "corepack" in frontend_dockerfile.lower(), (
        "frontend image must provision pnpm via Corepack (pinned packageManager)"
    )
    assert re.search(r"pnpm install\s+--frozen-lockfile", frontend_dockerfile), (
        "frontend image must run `pnpm install --frozen-lockfile`"
    )


@pytest.mark.security
def test_frontend_uses_standalone_output(frontend_dockerfile: str, next_config: str) -> None:
    # The runtime stage must ship Next's standalone server (no source tree, no
    # dev node_modules, no pnpm at runtime). That requires both the build-time
    # config opt-in AND the runtime COPY of the traced tree.
    assert re.search(r'output:\s*["\']standalone["\']', next_config), (
        "next.config.ts must set output: 'standalone' for the container image"
    )
    assert ".next/standalone" in frontend_dockerfile, (
        "frontend runtime stage does not copy Next's .next/standalone output"
    )
    assert ".next/static" in frontend_dockerfile, (
        "frontend runtime stage does not copy .next/static (the tracer omits it)"
    )


def test_frontend_cmd_runs_standalone_server(frontend_dockerfile: str) -> None:
    flat = re.sub(r"\\\s*\n", " ", frontend_dockerfile)
    cmd = next((ln for ln in flat.splitlines() if ln.strip().startswith("CMD")), "")
    assert "server.js" in cmd, "frontend CMD does not launch the standalone server.js"
    assert "HEALTHCHECK" in frontend_dockerfile, "frontend Dockerfile has no HEALTHCHECK"


@pytest.mark.security
def test_frontend_dockerignore_excludes_secrets_and_state(frontend_dockerignore: str) -> None:
    entries = {line.strip() for line in frontend_dockerignore.splitlines() if line.strip()}
    required = {
        ".env",
        ".env.*",
        "*.pem",
        "*.key",
        "node_modules/",
        ".next/",
        ".git/",
    }
    missing = sorted(required - entries)
    assert not missing, f"frontend/.dockerignore is missing secret/state exclusions: {missing}"


# ==========================================================================
# Compose + nginx portable stack (deploy/docker-compose.yml, deploy/nginx/
# nginx.conf) — the supply-chain + runtime contract for the whole deployment, including
# the in-process TaskManager contract and the edge-proxy contract. The compose file is
# the single source of truth for the deployment's supply chain (digest-pinned bases)
# and runtime configuration (replica count, env knobs, volume mounts); the nginx
# conf is the single source of truth for the edge proxy's routing and TLS contract.
# ===========================================================================


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    return yaml.safe_load(_COMPOSE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def compose_text() -> str:
    return _COMPOSE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def nginx_conf() -> str:
    return _NGINX_CONF.read_text(encoding="utf-8")


# A secret-bearing env knob assigned a literal value in the compose file is a
# leak. A `${VAR}` interpolation or a `*_FILE` path indirection is fine.
_SECRET_ENV = (
    "API_KEY",
    "API_ADMIN_KEY",
    "API_AUTH_PEPPER",
    "DB_ENCRYPTION_KEY",
    "DB_PASSWORD",
    "PGPASSWORD",
    "POSTGRES_PASSWORD",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "HUGGING_FACE_TOKEN",
    "HF_TOKEN",
    "API_DEMO_RESET_TOKEN",
)


def test_compose_artifacts_exist() -> None:
    assert _COMPOSE.is_file(), "deploy/docker-compose.yml is missing"
    assert _NGINX_CONF.is_file(), "deploy/nginx/nginx.conf is missing"


def _services(compose: dict[str, Any]) -> dict[str, Any]:
    services = compose.get("services", {})
    assert {"api", "frontend", "nginx"} <= set(services), (
        f"compose must define api + frontend + nginx services; got {sorted(services)}"
    )
    return services


# ---------------------------------------------------------------------------
# Supply chain: the third-party (nginx) base image is digest-pinned.
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_compose_nginx_image_is_digest_pinned(compose: dict[str, Any]) -> None:
    image = _services(compose)["nginx"].get("image", "")
    assert _DIGEST_RE.search(image), (
        f"nginx image is not digest-pinned (@sha256:...): {image!r}. "
        "A floating :tag is a silent-substitution / supply-chain vector."
    )


# ---------------------------------------------------------------------------
# In-process TaskManager: exactly one api replica.
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_compose_api_is_single_replica(compose: dict[str, Any]) -> None:
    api = _services(compose)["api"]
    replicas = api.get("deploy", {}).get("replicas", 1)
    assert replicas == 1, (
        f"api must run exactly one replica (in-process TaskManager mints task "
        f"IDs in-process; a second replica orphans them); got replicas={replicas}"
    )
    # `scale:` is the deprecated knob for the same thing — pin it too.
    assert "scale" not in api or api["scale"] == 1, "api must not scale beyond one instance"


# ---------------------------------------------------------------------------
# Trusted-proxy set: bounded, never "*", and in lockstep with the pinned
# network subnet (M2).
# ---------------------------------------------------------------------------


def _parse_networks(value: str, label: str) -> set[Any]:
    """Parse a comma-separated CIDR list, failing with a readable message.

    A bare ``ipaddress.ip_network`` raises ``ValueError`` on a wildcard or a
    typo, which surfaces as an unreadable traceback rather than a locker
    message naming the offending artefact.
    """
    out = set()
    for part in value.split(","):
        part = part.strip()
        try:
            out.add(ipaddress.ip_network(part))
        except ValueError as exc:
            raise AssertionError(
                f"{label} entry {part!r} is not a valid CIDR ({exc}). It must be a "
                "bounded network — uvicorn silently files an unparseable value under "
                "`trusted_literals`, where it matches no peer at all."
            ) from None
    return out


def _api_forwarded_allow_ips(compose: dict[str, Any]) -> str:
    env = _services(compose)["api"].get("environment", {})
    # compose accepts both the mapping and the "KEY=value" list form.
    if isinstance(env, list):
        env = dict(item.split("=", 1) for item in env if isinstance(item, str) and "=" in item)
    value = env.get("FORWARDED_ALLOW_IPS")
    assert value, (
        "api must set FORWARDED_ALLOW_IPS. Unset, uvicorn falls back to 127.0.0.1 "
        "and every client collapses onto nginx's address — safe, but per-IP rate "
        "limiting stops discriminating between tenants (D42)"
    )
    return str(value).strip()


@pytest.mark.security
def test_compose_trusted_proxy_set_is_bounded(compose: dict[str, Any]) -> None:
    # M2. With "*" uvicorn reads the LEFTMOST X-Forwarded-For entry, which
    # nginx leaves client-controlled (it appends the real peer to the right),
    # so any caller rotates the per-IP rate-limit key at will. Runtime proof of
    # both halves: tests/api/test_search.py::TestForwardedForRateLimitKeying.
    value = _api_forwarded_allow_ips(compose)
    assert value != "*" and "*" not in value, (
        f"FORWARDED_ALLOW_IPS must be a bounded CIDR, never a wildcard; got {value!r}"
    )
    # A bounded value must parse as real network(s) — a hostname or a typo
    # would silently land in uvicorn's `trusted_literals` and match nothing.
    _parse_networks(value, "FORWARDED_ALLOW_IPS")


@pytest.mark.security
def test_compose_trusted_proxy_set_matches_the_pinned_subnet(
    compose: dict[str, Any],
) -> None:
    # The two values are a pair: FORWARDED_ALLOW_IPS names exactly the peers
    # that can reach the api service, which is the pinned `sec_gs` subnet
    # (nginx + the Next frontend proxy). Drift between them either over-trusts
    # (a wider CIDR re-opens spoofing from any co-located peer) or breaks the
    # real-client lookup entirely. Pinning the subnet is what makes the
    # bounded set expressible at all — a Docker-assigned range is unpredictable.
    network = compose.get("networks", {}).get("sec_gs") or {}
    configs = (network.get("ipam") or {}).get("config") or []
    subnets = [c.get("subnet") for c in configs if isinstance(c, dict) and c.get("subnet")]
    assert subnets, (
        "the sec_gs network must pin an ipam subnet so FORWARDED_ALLOW_IPS can "
        "name exactly the trusted peers"
    )
    declared = _parse_networks(",".join(subnets), "sec_gs ipam subnet")
    trusted = _parse_networks(_api_forwarded_allow_ips(compose), "FORWARDED_ALLOW_IPS")
    assert trusted == declared, (
        f"FORWARDED_ALLOW_IPS {sorted(map(str, trusted))} has drifted from the pinned "
        f"sec_gs subnet {sorted(map(str, declared))} — change the two in lockstep"
    )


# ---------------------------------------------------------------------------
# Only the edge publishes host ports; api + frontend stay internal.
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_compose_only_nginx_publishes_ports(compose: dict[str, Any]) -> None:
    services = _services(compose)
    for name in set(services) - {"nginx"}:
        assert not services[name].get("ports"), (
            f"{name} publishes host ports — the browser must reach the backend only "
            "through the Next proxy; only nginx should publish ports."
        )
    assert services["nginx"].get("ports"), "nginx publishes no host ports — nothing is reachable"


# ---------------------------------------------------------------------------
# No baked secret; secret-bearing knobs only via *_FILE / interpolation.
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_compose_bakes_no_secret(compose_text: str) -> None:
    lowered = compose_text.lower()
    assert not re.search(r"\bsk-[a-z0-9]{8,}", lowered), (
        "docker-compose.yml contains an sk- API-key-shaped token"
    )
    for needle in ("bearer ", "authorization:", "private key"):
        assert needle not in lowered, f"compose contains secret-shaped material: {needle!r}"
    # No secret-bearing env knob may be ASSIGNED a literal value. Allow the
    # `*_FILE` path indirection (DB_ENCRYPTION_KEY_FILE: /run/secrets/...) and a
    # `${VAR}` interpolation; a bare `NAME: <value>` / `NAME=<value>` is a leak.
    for name in _SECRET_ENV:
        bad = re.search(rf"^\s*-?\s*{name}\s*[:=]\s*(?!\s|$|\$|/run/secrets)\S", compose_text, re.M)
        assert not bad, (
            f"compose assigns a literal value to {name} — supply it at runtime via "
            "env_file / a mounted *_FILE secret, never inline."
        )


@pytest.mark.security
def test_compose_api_uses_secret_file_indirection(compose: dict[str, Any]) -> None:
    api = _services(compose)["api"]
    env = api.get("environment", {}) or {}
    # The encryption key + auth pepper must arrive via a mounted file, not a
    # literal env value — so they live in /run/secrets, never in the image or
    # the process env table as cleartext.
    for knob in ("DB_ENCRYPTION_KEY_FILE", "DB_COLUMN_MASTER_KEY_FILE", "API_AUTH_PEPPER_FILE"):
        value = env.get(knob, "")
        assert value.startswith("/run/secrets/"), (
            f"api {knob} must point at a mounted Docker-secret under /run/secrets/; got {value!r}"
        )
    # And those files must be wired as Docker secrets (read-only /run/secrets
    # mount that fails loudly when the source file is absent).
    secret_refs = {s if isinstance(s, str) else s.get("source") for s in (api.get("secrets") or [])}
    assert {"db_encryption_key", "db_column_master_key", "api_auth_pepper"} <= secret_refs, (
        f"api must mount its key files as Docker secrets; got {secret_refs}"
    )


@pytest.mark.security
def test_compose_top_level_secrets_are_file_sourced(compose: dict[str, Any]) -> None:
    secrets = compose.get("secrets", {})
    assert {
        "db_encryption_key",
        "db_column_master_key",
        "api_auth_pepper",
        *_POSTGRES_SECRETS,
    } == set(secrets)
    for name in secrets:
        spec = secrets.get(name, {})
        assert "file" in spec, f"secret {name} must be file-sourced (operator-supplied), not inline"
        assert "environment" not in spec, (
            f"secret {name} must not be sourced from an env var (would bake into the process table)"
        )


@pytest.mark.security
def test_compose_frontend_is_keyless(compose: dict[str, Any]) -> None:
    fe = _services(compose)["frontend"]
    env = fe.get("environment", {}) or {}
    # The only runtime knob is the server-side backend base URL. No key, and
    # crucially no NEXT_PUBLIC_* (that would ship to the browser).
    for key in env:
        assert not key.startswith("NEXT_PUBLIC_"), (
            f"frontend sets {key} — a NEXT_PUBLIC_* var reaches the browser bundle"
        )
    assert "SEC_API_BASE_URL" in env, "frontend must point at the backend via SEC_API_BASE_URL"
    # The base URL is server-side; it must NOT be advertised through a public var.
    assert "NEXT_PUBLIC_SEC_API_BASE_URL" not in env, (
        "SEC_API_BASE_URL must stay server-side, never NEXT_PUBLIC_*"
    )


@pytest.mark.security
def test_compose_api_persists_data_on_a_volume(compose: dict[str, Any]) -> None:
    api = _services(compose)["api"]
    targets = []
    for vol in api.get("volumes", []) or []:
        if isinstance(vol, str):
            targets.append(vol.split(":")[1] if ":" in vol else vol)
        else:
            targets.append(vol.get("target"))
    assert "/app/data" in targets, (
        "api must mount a durable volume at /app/data — task_history is the only "
        "crash-durable ingest record (until D16's queue)"
    )


# ---------------------------------------------------------------------------
# PostgreSQL (D69, D55, D5; WI-1.1): reachable by the api only, no superuser at run
# time, one password file per role. What the roles may do is tested on a live server
# (tests/database/test_postgres.py).
# ---------------------------------------------------------------------------

_POSTGRES_SECRETS = ("db_owner_password", "db_app_password", "db_maintenance_password")
_ROLES_SQL = _REPO_ROOT / "deploy" / "postgres" / "roles.sql"
_APPLY_ROLES = _REPO_ROOT / "deploy" / "postgres" / "apply-roles.sh"


@pytest.mark.security
@pytest.mark.decision("D055", "D069")
def test_compose_postgres_is_the_image_ci_tests(compose: dict[str, Any], ci_workflow: str) -> None:
    image = _services(compose)["postgres"]["image"]
    assert _services(compose)["db-roles"]["image"] == image
    assert _DIGEST_PINNED_IMAGE_RE.match(image), image
    matrix = yaml.safe_load(ci_workflow)["jobs"]["postgres"]["strategy"]["matrix"]["include"]
    assert image in [row["image"] for row in matrix], "ship the image the database tests run on"


@pytest.mark.security
@pytest.mark.decision("D069")
def test_compose_postgres_is_reachable_by_the_api_only(compose: dict[str, Any]) -> None:
    """The api is the one running process on PostgreSQL's network; the migrate job, which
    runs before it and exits, is the one other client (D54), and is on no other network."""
    services = _services(compose)
    assert services["postgres"]["networks"] == ["backend"]
    assert compose["networks"]["backend"]["internal"] is True, "no route out"
    joined = {
        name for name, service in services.items() if "backend" in service.get("networks", [])
    }
    assert joined == {"api", "migrate", "postgres"}
    assert services["migrate"]["networks"] == ["backend"]
    assert "network_mode" not in services["postgres"]
    # The local socket is the superuser's way in: the server and the one job, no other.
    socket = "sec_gs_postgres_socket:/var/run/postgresql"
    assert {n for n, s in services.items() if socket in (s.get("volumes") or [])} == {
        "postgres",
        "db-roles",
    }
    assert services["db-roles"]["network_mode"] == "none"


@pytest.mark.security
@pytest.mark.decision("D069", "D005")
def test_compose_api_is_the_app_role_and_holds_no_other_password(
    compose: dict[str, Any],
) -> None:
    services = _services(compose)
    api = services["api"]
    assert api["environment"]["DB_PASSWORD_FILE"] == "/run/secrets/db_app_password"
    # The role is the catalogue's default, the one roles.sql creates.
    assert "DB_ROLE" not in api["environment"]
    assert settings_catalogue.DB_ROLE.default == "sec_gs_app"
    assert settings_catalogue.DB_NAME.default == services["postgres"]["environment"]["POSTGRES_DB"]
    assert set(api["secrets"]) & set(_POSTGRES_SECRETS) == {"db_app_password"}
    for name in ("frontend", "nginx", "postgres"):
        assert not services[name].get("secrets"), name
    # The API starts only once the roles, their passwords and the schema are in place.
    assert api["depends_on"] == {"migrate": {"condition": "service_completed_successfully"}}
    assert services["migrate"]["depends_on"] == {
        "db-roles": {"condition": "service_completed_successfully"}
    }
    assert services["db-roles"]["depends_on"] == {"postgres": {"condition": "service_healthy"}}


@pytest.mark.security
@pytest.mark.decision("D006", "D061", "D005")
def test_compose_column_master_key_reaches_the_api_only(compose: dict[str, Any]) -> None:
    """The column master key (WI-1.4) is a Docker secret mounted into the api alone:
    never the migrate job, which changes the schema and never needs a stored value,
    nor PostgreSQL, whose data it protects."""
    services = _services(compose)
    holders = {
        name
        for name, service in services.items()
        if "db_column_master_key"
        in {s if isinstance(s, str) else s.get("source") for s in (service.get("secrets") or [])}
    }
    assert holders == {"api"}
    assert services["api"]["environment"]["DB_COLUMN_MASTER_KEY_FILE"] == (
        "/run/secrets/db_column_master_key"
    )
    for name, service in services.items():
        if name != "api":
            assert "DB_COLUMN_MASTER_KEY_FILE" not in (service.get("environment") or {}), name


@pytest.mark.security
@pytest.mark.decision("D54", "D69", "D5")
def test_compose_migrates_as_the_owner_with_nothing_else(compose: dict[str, Any]) -> None:
    """The migrate job: the only holder of the owner's password besides db-roles, the
    only path that changes the schema, run from the api's own image and files (D54)."""
    services = _services(compose)
    job, api = services["migrate"], services["api"]
    assert job["image"] == api["image"] and "build" not in job
    assert job["pull_policy"] == "never", "built by the api service, never fetched"
    assert job["restart"] == "no", "a one-shot job: it ends, and the next `up` runs it again"
    assert job["entrypoint"] == ["sec-rag", "migrate"] and "command" not in job
    assert job["user"] == "appuser", "the image's unprivileged user, no root entrypoint"
    assert job["environment"] == {
        "DB_HOST": "postgres",
        "DB_ROLE": "sec_gs_owner",
        "DB_PASSWORD_FILE": "/run/secrets/db_owner_password",
    }
    assert re.search(r"'sec_gs_owner'", _ROLES_SQL.read_text(encoding="utf-8"))
    assert job["secrets"] == ["db_owner_password"]
    owners = {name for name, s in services.items() if "db_owner_password" in s.get("secrets", [])}
    assert owners == {"db-roles", "migrate"}
    # No GPU, no data, no host port, no operator .env: it needs the database only.
    for key in ("deploy", "volumes", "env_file", "ports", "expose"):
        assert key not in job, key


@pytest.mark.security
@pytest.mark.decision("D069", "D005")
def test_compose_postgres_has_no_superuser_password_and_no_trust(
    compose: dict[str, Any],
) -> None:
    postgres = _services(compose)["postgres"]
    assert postgres["environment"] == {
        "POSTGRES_DB": "sec_gs",
        # Random, read once by the image, known to nobody; db-roles then removes it.
        "POSTGRES_PASSWORD_FILE": "/proc/sys/kernel/random/uuid",
        "POSTGRES_INITDB_ARGS": "--auth-local=peer --auth-host=scram-sha-256",
    }
    assert "docker-entrypoint-initdb.d" not in str(postgres["volumes"])
    script = _APPLY_ROLES.read_text(encoding="utf-8")
    assert re.search(r"^ALTER ROLE CURRENT_USER PASSWORD NULL;$", script, re.M)
    # Healthy over TCP only: during the first start the server listens on its socket.
    assert postgres["healthcheck"]["test"][:4] == ["CMD", "pg_isready", "-h", "127.0.0.1"]


@pytest.mark.security
@pytest.mark.decision("D069", "D005")
def test_compose_applies_the_roles_on_every_start(compose: dict[str, Any]) -> None:
    job = _services(compose)["db-roles"]
    assert job["restart"] == "no", "a one-shot job: it ends, and the next `up` runs it again"
    assert job["entrypoint"] == ["/opt/postgres/apply-roles.sh"] and "command" not in job
    assert job["user"] == "postgres", "peer authentication: the server's own user"
    assert set(job["secrets"]) == set(_POSTGRES_SECRETS)
    assert "./postgres:/opt/postgres:ro" in job["volumes"]
    assert "environment" not in job and "env_file" not in job
    script = _APPLY_ROLES.read_text(encoding="utf-8")
    assert "--single-transaction -v ON_ERROR_STOP=1" in script, "all of it or nothing"
    assert r"\i /opt/postgres/roles.sql" in script
    assert _APPLY_ROLES.stat().st_mode & 0o111


@pytest.mark.security
@pytest.mark.decision("D069")
def test_compose_brings_up_an_ordinary_network_before_the_internal_one(
    compose: dict[str, Any],
) -> None:
    # SV-F14: Podman leaves an internal network open to the other containers when it
    # is the first network up. The frontend starts first, on sec_gs.
    services = _services(compose)
    assert services["postgres"]["depends_on"] == ["frontend"]
    assert services["frontend"]["networks"] == ["sec_gs"]
    assert "depends_on" not in services["frontend"]
    assert not compose["networks"]["sec_gs"].get("internal")


_CREATE_SECRETS = _REPO_ROOT / "deploy" / "create-secrets.sh"


def _create_secrets(directory: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 — a tracked script
        [str(_CREATE_SECRETS), str(directory)], capture_output=True, text=True, check=False
    )


@pytest.mark.security
@pytest.mark.decision("D005")
def test_create_secrets_makes_every_compose_secret(compose: dict[str, Any], tmp_path: Path) -> None:
    directory = tmp_path / "secrets"
    result = _create_secrets(directory)
    assert result.returncode == 0, result.stderr
    files = {path.name: path for path in directory.iterdir()}
    assert set(files) == set(compose["secrets"])
    assert directory.stat().st_mode & 0o777 == 0o700
    values = {path.read_text(encoding="utf-8").strip() for path in files.values()}
    assert len(values) == len(files), "each secret its own value"
    for path in files.values():
        assert path.stat().st_mode & 0o777 == 0o444, "the containers' own users read it"
    for value in values:
        assert re.fullmatch(r"[0-9a-f]{64}", value)
        assert value not in result.stdout + result.stderr


@pytest.mark.security
@pytest.mark.decision("D005")
def test_create_secrets_never_changes_an_existing_file(tmp_path: Path) -> None:
    kept = tmp_path / "db_encryption_key"
    kept.write_text("already-here", encoding="utf-8")
    assert _create_secrets(tmp_path).returncode == 0
    first = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert first["db_encryption_key"] == b"already-here"
    assert _create_secrets(tmp_path).returncode == 0
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == first
    # An empty file is a mistake to look at, not a secret to keep or to replace.
    (tmp_path / "api_auth_pepper").unlink()
    (tmp_path / "api_auth_pepper").touch()
    refused = _create_secrets(tmp_path)
    assert refused.returncode == 1 and "api_auth_pepper" in refused.stderr


@pytest.mark.security
@pytest.mark.decision("D005", "D069")
def test_postgres_passwords_reach_no_log_and_no_argument_list() -> None:
    script = _APPLY_ROLES.read_text(encoding="utf-8")
    command, _, statements = script.partition("<<'SQL'\n")
    assert statements, "the here-document is quoted: the shell expands nothing in it"
    assert "/run/secrets" not in command and "PASSWORD" not in command
    logging_off = [
        "SET LOCAL log_statement = 'none';",
        "SET LOCAL log_min_error_statement = 'panic';",
        "SET LOCAL log_min_duration_statement = -1;",
    ]
    assert statements.splitlines()[:3] == logging_off, "before any password is read"
    for secret in _POSTGRES_SECRETS:
        assert f"`cat /run/secrets/{secret}`" in statements
    roles = _ROLES_SQL.read_text(encoding="utf-8")
    code = [line for line in roles.splitlines() if not line.lstrip().startswith("--")]
    assert "password" not in "\n".join(code).lower(), "a customer runs it on their own server"
    assert "DEFAULT PRIVILEGES" not in "\n".join(code).upper(), "each migration grants (D69)"


# ---------------------------------------------------------------------------
# .gitignore re-ignores the operator secret / TLS material under deploy/.
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_gitignore_reignores_deploy_secrets() -> None:
    gitignore = _GITIGNORE.read_text(encoding="utf-8")
    carve_out = gitignore.index("!deploy/")
    for pattern in ("deploy/secrets/", "deploy/certs/"):
        idx = gitignore.find(pattern)
        assert idx != -1, f".gitignore must re-ignore {pattern} (operator secret/TLS material)"
        assert idx > carve_out, (
            f"{pattern} re-ignore must come AFTER the !deploy/ carve-out or it has no effect"
        )


# ==========================================================================
# nginx reverse proxy — routing + TLS only; owns NO CSP.
# ==========================================================================

# Security / CSP headers nginx MUST NOT inject — the Next middleware owns the
# full set (a second, un-nonced policy here would fight or weaken it).
_FORBIDDEN_NGINX_HEADERS = (
    "content-security-policy",
    "strict-transport-security",
    "x-frame-options",
    "x-content-type-options",
    "referrer-policy",
    "permissions-policy",
)


def _nginx_add_headers(nginx_conf: str) -> list[str]:
    """Lower-cased header names from every (uncommented) add_header directive."""
    names: list[str] = []
    for raw in nginx_conf.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            continue
        match = re.match(r"add_header\s+([A-Za-z0-9-]+)", line)
        if match:
            names.append(match.group(1).lower())
    return names


def test_nginx_conf_exists() -> None:
    assert _NGINX_CONF.is_file(), "deploy/nginx/nginx.conf is missing"


@pytest.mark.security
def test_nginx_sets_no_csp_or_security_headers(nginx_conf: str) -> None:
    emitted = _nginx_add_headers(nginx_conf)
    leaked = sorted(set(emitted) & set(_FORBIDDEN_NGINX_HEADERS))
    assert not leaked, (
        f"nginx injects security/CSP header(s) {leaked} — the Next.js middleware is the "
        "single source of truth for CSP + the security-header set. nginx does routing only."
    )


@pytest.mark.security
def test_nginx_admin_proxy_routes_to_frontend_before_api(nginx_conf: str) -> None:
    # The browser reaches the backend ONLY through the Next admin proxy at
    # /api/admin/*. That route lives on the frontend (it injects the server-held
    # keys), so its location MUST proxy to the frontend AND be declared before the
    # bare /api/ location so longest-prefix-wins keeps it ahead.
    admin_idx = nginx_conf.find("location /api/admin/")
    api_idx = nginx_conf.find("location /api/ ")
    assert admin_idx != -1, "nginx has no `location /api/admin/` — SPA admin proxy unreachable"
    assert api_idx != -1, "nginx has no `location /api/` for direct API consumers"
    assert admin_idx < api_idx, (
        "`location /api/admin/` must precede `location /api/` so the admin proxy wins"
    )
    # The admin-proxy block targets the frontend upstream; the bare /api/ block
    # targets the api upstream.
    admin_block = nginx_conf[admin_idx:api_idx]
    assert "proxy_pass http://frontend" in admin_block, (
        "`location /api/admin/` must proxy to the frontend (the key-injecting Next proxy)"
    )
    api_block = nginx_conf[api_idx : api_idx + 600]
    assert "proxy_pass http://api" in api_block, "`location /api/` must proxy to the api upstream"


@pytest.mark.security
def test_nginx_websocket_upgrade_to_api(nginx_conf: str) -> None:
    ws_idx = nginx_conf.find("location /ws/")
    assert ws_idx != -1, "nginx has no `location /ws/` for the ingest-progress WebSocket"
    ws_block = nginx_conf[ws_idx : ws_idx + 600]
    assert "proxy_pass http://api" in ws_block, "`location /ws/` must proxy to the api upstream"
    assert re.search(r"proxy_set_header\s+Upgrade\s+\$http_upgrade", ws_block), (
        "WebSocket location must forward the Upgrade header"
    )
    assert re.search(r"proxy_set_header\s+Connection\s+\$connection_upgrade", ws_block), (
        "WebSocket location must set Connection: upgrade"
    )
    # The backend's WS authorisation surface is the Origin allow-list — nginx
    # must forward Origin intact for that check to run.
    assert re.search(r"proxy_set_header\s+Origin\s+\$http_origin", ws_block), (
        "WebSocket location must forward the Origin header (backend WS auth surface)"
    )


@pytest.mark.security
def test_nginx_refuses_the_next_image_optimizer(nginx_conf: str) -> None:
    # SV-F1: the SPA has no image optimizer
    # (next.config.ts `images.unoptimized`, Vitest-locked). The edge refuses
    # /_next/image as well, so the unauthenticated sharp -> libvips / libheif
    # decode path stays unreachable through nginx even if Next registers it again.
    live = "\n".join(line for line in nginx_conf.splitlines() if not line.strip().startswith("#"))
    tls_idx = live.find("listen 443 ssl")
    match = re.search(r"location\s*=\s*/_next/image\s*\{([^}]*)\}", live)
    assert match is not None, "nginx has no exact `location = /_next/image` block"
    assert tls_idx != -1 and match.start() > tls_idx, (
        "the /_next/image refusal must live in the :443 application server"
    )
    body = match.group(1)
    assert re.search(r"^\s*return\s+404\s*;", body, re.M), (
        "`location = /_next/image` must `return 404;`"
    )
    assert "proxy_pass" not in body, "`location = /_next/image` must not reach any upstream"


def test_nginx_terminates_tls(nginx_conf: str) -> None:
    assert "listen 443 ssl" in nginx_conf, "nginx does not terminate TLS on :443"
    assert "ssl_certificate" in nginx_conf, "nginx has no TLS certificate directive"


@pytest.mark.security
def test_nginx_no_baked_secret(nginx_conf: str) -> None:
    lowered = nginx_conf.lower()
    assert not re.search(r"\bsk-[a-z0-9]{8,}", lowered), "nginx.conf contains an sk- API-key token"
    assert "private key" not in lowered, "nginx.conf contains secret-shaped material"


# ==========================================================================
# GCP Cloud Run manifests (deploy/cloud/{api,frontend}-service.yaml) — the
# Cloud Run counterparts of the Compose stack and
# carry the same load-bearing contracts, expressed in Knative annotations:
#
#   - the in-process TaskManager single-instance contract (maxScale=1, no
#     scale-to-zero, no CPU throttling between requests);
#   - Secret Manager indirection for every secret-bearing knob (the Cloud Run
#     analogue of the Compose *_FILE / Docker-secret mounts);
#   - a keyless, GFE-TLS frontend service whose only env knob is the server-side
#     SEC_API_BASE_URL (no NEXT_PUBLIC_*, no secret);
#   - an internal-ingress API the browser can never reach directly.
#
# Like every other locker here, the assertions are on tracked, CI-visible
# files and need no gcloud / network / Docker daemon.
# ===========================================================================

_KNATIVE_SERVICE_KIND = "Service"


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _service_container(doc: dict[str, Any]) -> dict[str, Any]:
    """The first container of a Knative ``Service`` revision template."""
    containers = doc["spec"]["template"]["spec"]["containers"]
    assert containers, "Knative Service defines no container"
    return containers[0]


def _template_annotations(doc: dict[str, Any]) -> dict[str, str]:
    return doc["spec"]["template"]["metadata"].get("annotations", {}) or {}


def _env_by_name(container: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {entry["name"]: entry for entry in (container.get("env") or [])}


def _uses_secret_manager(entry: dict[str, Any]) -> bool:
    """True iff the env entry resolves from Secret Manager (no inline value)."""
    if "value" in entry:
        return False
    return "secretKeyRef" in (entry.get("valueFrom") or {})


@pytest.fixture(scope="module")
def cloud_api() -> dict[str, Any]:
    return _load_yaml(_CLOUD_API)


@pytest.fixture(scope="module")
def cloud_frontend() -> dict[str, Any]:
    return _load_yaml(_CLOUD_FRONTEND)


def test_cloud_artifacts_exist() -> None:
    assert _CLOUD_API.is_file(), "deploy/cloud/api-service.yaml is missing"
    assert _CLOUD_FRONTEND.is_file(), "deploy/cloud/frontend-service.yaml is missing"


def test_cloud_services_have_expected_kinds(
    cloud_api: dict[str, Any], cloud_frontend: dict[str, Any]
) -> None:
    assert cloud_api["kind"] == _KNATIVE_SERVICE_KIND, "api-service.yaml must be a Knative Service"
    assert cloud_frontend["kind"] == _KNATIVE_SERVICE_KIND, (
        "frontend-service.yaml must be a Knative Service"
    )


# ---------------------------------------------------------------------------
# In-process TaskManager: exactly one API instance, never scaled to zero.
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_cloud_api_is_single_instance(cloud_api: dict[str, Any]) -> None:
    ann = _template_annotations(cloud_api)
    max_scale = ann.get("autoscaling.knative.dev/maxScale")
    assert max_scale == "1", (
        f"api maxScale must be '1' (the in-process TaskManager mints task IDs "
        f"in-process; a second instance orphans them); got {max_scale!r}"
    )


@pytest.mark.security
def test_cloud_api_never_scales_to_zero(cloud_api: dict[str, Any]) -> None:
    # Scale-to-zero or CPU-throttling between requests kills the daemon-thread
    # ingest workers mid-flight (retired at WI-1.7: D49, D116).
    ann = _template_annotations(cloud_api)
    min_scale = ann.get("autoscaling.knative.dev/minScale")
    assert min_scale is not None and int(min_scale) >= 1, (
        f"api minScale must be >= 1 — scale-to-zero kills in-flight ingest "
        f"workers; got {min_scale!r}"
    )
    throttle = ann.get("run.googleapis.com/cpu-throttling")
    assert throttle == "false", (
        f"api cpu-throttling must be 'false' so background worker threads keep "
        f"running between requests; got {throttle!r}"
    )


@pytest.mark.security
def test_cloud_api_ingress_is_internal(cloud_api: dict[str, Any]) -> None:
    # The browser must reach the backend only through the keyless Next admin
    # proxy on the frontend service — never the API directly.
    ingress = cloud_api["metadata"].get("annotations", {}).get("run.googleapis.com/ingress")
    assert ingress == "internal", (
        f"api ingress must be 'internal' (browser reaches it only via the Next "
        f"proxy on the frontend); got {ingress!r}"
    )


# ---------------------------------------------------------------------------
# No baked secret; secret-bearing knobs only via Secret Manager.
# ---------------------------------------------------------------------------


@pytest.mark.security
@pytest.mark.parametrize("path", sorted(_CLOUD_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_cloud_manifest_bakes_no_secret(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    lowered = text.lower()
    assert not re.search(r"\bsk-[a-z0-9]{8,}", lowered), (
        f"{path.name} contains an sk- API-key-shaped token"
    )
    for needle in ("bearer ", "authorization:", "private key", "begin certificate"):
        assert needle not in lowered, f"{path.name} contains secret-shaped material: {needle!r}"
    # No secret-bearing knob may be ASSIGNED a literal `value:`. The Secret
    # Manager indirection (valueFrom.secretKeyRef) carries no literal here, so a
    # `<NAME>` ... `value: <x>` pairing on adjacent lines is the leak shape.
    for name in _SECRET_ENV:
        bad = re.search(rf"name:\s*{name}\b[^\n]*\n\s*value:\s*\S", text)
        assert not bad, (
            f"{path.name} assigns a literal `value:` to {name} — resolve it from "
            "Secret Manager via valueFrom.secretKeyRef, never inline."
        )


@pytest.mark.security
def test_cloud_api_secret_knobs_use_secret_manager(cloud_api: dict[str, Any]) -> None:
    env = _env_by_name(_service_container(cloud_api))
    present_secrets = [name for name in _SECRET_ENV if name in env]
    # Sanity: the cloud API actually configures the encryption key + pepper, so
    # the assertion below is never vacuous.
    assert {"DB_ENCRYPTION_KEY", "API_AUTH_PEPPER"} <= set(present_secrets), (
        f"cloud API must configure DB_ENCRYPTION_KEY + API_AUTH_PEPPER; got {present_secrets}"
    )
    for name in present_secrets:
        assert _uses_secret_manager(env[name]), (
            f"api {name} must resolve from Secret Manager (valueFrom.secretKeyRef), "
            f"never an inline value; got {env[name]!r}"
        )


@pytest.mark.security
def test_cloud_api_persists_data_via_gcsfuse(cloud_api: dict[str, Any]) -> None:
    container = _service_container(cloud_api)
    mounts = {m.get("mountPath") for m in (container.get("volumeMounts") or [])}
    assert "/app/data" in mounts, (
        "api must mount a durable volume at /app/data — task_history is the only "
        "crash-durable ingest record (until D16's queue)"
    )
    volumes = cloud_api["spec"]["template"]["spec"].get("volumes") or []
    drivers = {v.get("csi", {}).get("driver") for v in volumes}
    assert "gcsfuse.run.googleapis.com" in drivers, (
        "api /app/data must be backed by the GCS FUSE CSI driver on Cloud Run "
        f"(no persistent local disk); got volume drivers {drivers}"
    )


def test_cloud_api_hf_cache_is_not_on_the_fuse_volume(cloud_api: dict[str, Any]) -> None:
    # F25: the image default HF_HOME is on /app/data, which on Cloud Run is
    # gcsfuse — memory-mapping ~0.6 GB of weights over FUSE on every cold
    # start. The manifest must pin the cache to container-local disk.
    container = _service_container(cloud_api)
    env = _env_by_name(container)
    assert "HF_HOME" in env and "value" in env["HF_HOME"], (
        "api-service.yaml must set HF_HOME explicitly — the image default "
        "(/app/data/hf) is on the gcsfuse volume"
    )
    hf_home = str(env["HF_HOME"]["value"])
    for mount in container.get("volumeMounts") or []:
        path = str(mount.get("mountPath", "")).rstrip("/")
        assert hf_home != path and not hf_home.startswith(path + "/"), (
            f"HF_HOME={hf_home!r} sits on the {path!r} volume mount (gcsfuse)"
        )


@pytest.mark.security
def test_cloud_api_local_embedder_is_warmed_with_a_secret_managed_token(
    cloud_api: dict[str, Any],
) -> None:
    env = _env_by_name(_service_container(cloud_api))
    if env.get("EMBEDDING_PROVIDER", {}).get("value") != "local":
        pytest.skip("cloud API does not use the local embedder")
    # google/embeddinggemma-300m is gated: no token, no weights.
    assert "HF_TOKEN" in env, "local (gated) embedder configured without HF_TOKEN"
    assert _uses_secret_manager(env["HF_TOKEN"]), (
        "HF_TOKEN must resolve from Secret Manager (valueFrom.secretKeyRef)"
    )
    # Every new instance downloads the weights; warm them before the startup
    # probe passes rather than inside the first user request.
    assert str(env.get("EMBEDDING_WARM_ON_BOOT", {}).get("value", "")).lower() == "true", (
        "api-service.yaml must set EMBEDDING_WARM_ON_BOOT=true (fresh instances "
        "re-download the embedder)"
    )


# ---------------------------------------------------------------------------
# GPU by default — the on-device embedder is too slow on a CPU for real use.
#
# EMBEDDING_DEVICE defaults to "auto", which picks CUDA only when the installed
# torch was built with it: a CPU-torch image — or a GPU the container cannot
# use — silently embeds on the CPU. So every GPU deployment (a) builds the image
# from a CUDA torch index and (b) pins EMBEDDING_DEVICE=cuda, turning an
# unusable GPU into a loud failure. CPU is an explicit, coherent opt-out.
# ---------------------------------------------------------------------------

_COMPOSE_CPU_OVERRIDE = _REPO_ROOT / "deploy" / "docker-compose.cpu.yml"
_CUDA_INDEX_RE = re.compile(r"^https://download\.pytorch\.org/whl/cu\d+/?$")
_CPU_INDEX_RE = re.compile(r"^https://download\.pytorch\.org/whl/cpu/?$")


class _Reset:
    """A Compose ``!reset`` value: the key is cleared in the merged config."""

    def __init__(self, value: Any) -> None:
        self.value = value


class _ComposeLoader(yaml.SafeLoader):
    """``SafeLoader`` that also understands Compose's ``!reset`` and ``!override``
    merge tags; an overridden list reads as the list."""


def _construct_reset(loader: yaml.SafeLoader, node: yaml.Node) -> _Reset:
    if isinstance(node, yaml.SequenceNode):
        return _Reset(loader.construct_sequence(node))
    if isinstance(node, yaml.MappingNode):
        return _Reset(loader.construct_mapping(node))
    return _Reset(loader.construct_scalar(node))


_ComposeLoader.add_constructor("!reset", _construct_reset)
_ComposeLoader.add_constructor("!override", lambda loader, node: loader.construct_sequence(node))


def _key_values(value: Any) -> dict[str, str]:
    """A Compose ``build.args``/``environment`` block, or buildx ``--build-arg``
    values, as a dict — both the mapping and the ``K=V`` list forms."""
    if isinstance(value, dict):
        return {str(key): str(val) for key, val in value.items()}
    return dict(str(item).split("=", 1) for item in value or [] if "=" in str(item))


def _effective_torch_index(dockerfile: str, build_args: dict[str, str]) -> str:
    """The torch wheel index a build uses: its build-arg, else the ARG default."""
    return build_args.get("TORCH_INDEX_URL", _collect_arg_defaults(dockerfile)["TORCH_INDEX_URL"])


def test_api_image_defaults_to_cuda_torch_without_pinning_the_device(dockerfile: str) -> None:
    default = _collect_arg_defaults(dockerfile).get("TORCH_INDEX_URL", "")
    assert _CUDA_INDEX_RE.match(default), (
        f"Dockerfile.api's default TORCH_INDEX_URL {default!r} is not a CUDA index — "
        "the embedder is GPU-by-default; CPU torch must be an explicit build-arg"
    )
    assert _env_value(_dockerfile_stages(dockerfile)["runtime"], "EMBEDDING_DEVICE") is None, (
        "the image must not pin EMBEDDING_DEVICE: 'auto' keeps a plain `docker run` "
        "without a GPU working; GPU deployments pin 'cuda' in their own manifests"
    )


def test_cloud_run_gpu_revision_builds_cuda_torch_and_pins_the_device(
    cloud_api: dict[str, Any], cloudbuild: dict[str, Any], dockerfile: str
) -> None:
    container = _service_container(cloud_api)
    limits = (container.get("resources") or {}).get("limits") or {}
    assert "nvidia.com/gpu" in limits, (
        "GPU is the product default: api-service.yaml must request a GPU for the embedder"
    )
    build_args = _key_values(
        _flag_values(_step_args(_cloudbuild_step(cloudbuild, "build-api")), "--build-arg")
    )
    index = _effective_torch_index(dockerfile, build_args)
    assert _CUDA_INDEX_RE.match(index), (
        f"the Cloud Run revision reserves a GPU but build-api installs torch from "
        f"{index!r} — a CPU-torch image leaves the GPU idle and embeds on the CPU"
    )
    device = _env_by_name(container).get("EMBEDDING_DEVICE", {}).get("value")
    assert device == "cuda", (
        f"api-service.yaml sets EMBEDDING_DEVICE={device!r}; a GPU revision must pin "
        "'cuda' so an unusable GPU refuses the boot instead of silently using the CPU"
    )


def test_compose_reserves_a_gpu_for_cuda_torch_and_pins_the_device(
    compose: dict[str, Any], dockerfile: str
) -> None:
    api = _services(compose)["api"]
    reservations = ((api.get("deploy") or {}).get("resources") or {}).get("reservations") or {}
    gpus = [
        device
        for device in reservations.get("devices") or []
        if device.get("driver") == "nvidia" and "gpu" in (device.get("capabilities") or [])
    ]
    assert gpus, "GPU is the product default: the Compose api service must reserve an NVIDIA GPU"
    index = _effective_torch_index(dockerfile, _key_values((api.get("build") or {}).get("args")))
    assert _CUDA_INDEX_RE.match(index), (
        f"Compose reserves a GPU but builds the api image from {index!r} — CPU torch "
        "would leave it idle"
    )
    device = _key_values(api.get("environment")).get("EMBEDDING_DEVICE")
    assert device == "cuda", (
        f"Compose sets EMBEDDING_DEVICE={device!r}; with a reserved GPU it must pin "
        "'cuda' so an unusable GPU fails loudly instead of silently using the CPU"
    )


def test_compose_cpu_override_is_a_coherent_opt_out() -> None:
    # The opt-out must flip all three together: CPU torch, EMBEDDING_DEVICE=cpu,
    # and no GPU reservation — any mix either fails to start or boots and dies.
    override = yaml.load(
        _COMPOSE_CPU_OVERRIDE.read_text(encoding="utf-8"),
        Loader=_ComposeLoader,  # noqa: S506 — a SafeLoader subclass; adds only `!reset`
    )
    api = override["services"]["api"]
    index = _key_values((api.get("build") or {}).get("args")).get("TORCH_INDEX_URL", "")
    assert _CPU_INDEX_RE.match(index), f"the CPU override builds torch from {index!r}"
    assert _key_values(api.get("environment")).get("EMBEDDING_DEVICE") == "cpu", (
        "the CPU override must set EMBEDDING_DEVICE=cpu"
    )
    devices = api["deploy"]["resources"]["reservations"]["devices"]
    assert isinstance(devices, _Reset), (
        "the CPU override must `!reset` the base file's GPU reservation"
    )


# ---------------------------------------------------------------------------
# Keyless, GFE-TLS frontend service.
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_cloud_frontend_is_keyless(cloud_frontend: dict[str, Any]) -> None:
    container = _service_container(cloud_frontend)
    env = _env_by_name(container)
    for name, entry in env.items():
        assert not name.startswith("NEXT_PUBLIC_"), (
            f"frontend sets {name} — a NEXT_PUBLIC_* var reaches the browser bundle"
        )
        assert name not in _SECRET_ENV, f"frontend env carries a secret-bearing knob {name}"
        assert "valueFrom" not in entry, (
            f"frontend env {name} resolves from a secret store — the SPA image is keyless"
        )
    assert "SEC_API_BASE_URL" in env, "frontend must point at the backend via SEC_API_BASE_URL"
    assert "NEXT_PUBLIC_SEC_API_BASE_URL" not in env, (
        "SEC_API_BASE_URL must stay server-side, never NEXT_PUBLIC_*"
    )


@pytest.mark.security
def test_cloud_frontend_is_public_gfe_tls(cloud_frontend: dict[str, Any]) -> None:
    # GFE terminates TLS and serves a managed certificate for a public service;
    # the manifest defines NO TLS material of its own, and the service is
    # publicly reachable (ingress: all, or unset which defaults to all).
    ingress = (
        cloud_frontend["metadata"].get("annotations", {}).get("run.googleapis.com/ingress", "all")
    )
    assert ingress == "all", (
        f"frontend must be publicly reachable (ingress 'all') so GFE fronts it "
        f"with managed TLS; got {ingress!r}"
    )
    text = _CLOUD_FRONTEND.read_text(encoding="utf-8").lower()
    for needle in ("ssl_certificate", "tls_cert", "443", "begin private key"):
        assert needle not in text, (
            f"frontend manifest defines TLS material ({needle!r}); GFE owns TLS — "
            "the service must not terminate it"
        )


# ---------------------------------------------------------------------------
# F27 — the data bucket has exactly one writer; the demo reset runs in-process.
#
# Cloud Storage FUSE "does not provide concurrency control for multiple writes
# (file locking) to the same file" — the last write wins. The old demo-reset
# Cloud Run Job ran `sec-rag manage clear -y` against the SQLite / ChromaDB
# files while the API served (and wrote) them. The reset is now
# POST /api/admin/demo-reset inside the API, gated by a dedicated token.
# ---------------------------------------------------------------------------


def _gcsfuse_buckets(doc: dict[str, Any]) -> list[str]:
    """Every gcsfuse CSI bucket a Service / Job manifest mounts."""
    found: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            csi = node.get("csi")
            if isinstance(csi, dict) and csi.get("driver") == "gcsfuse.run.googleapis.com":
                found.append(str((csi.get("volumeAttributes") or {}).get("bucketName")))
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for value in node:
                _walk(value)

    _walk(doc)
    return found


@pytest.mark.security
def test_only_the_api_service_mounts_the_data_bucket() -> None:
    mounts = {
        path.name: _gcsfuse_buckets(_load_yaml(path)) for path in sorted(_CLOUD_DIR.glob("*.yaml"))
    }
    writers = {name for name, buckets in mounts.items() if buckets}
    assert writers == {"api-service.yaml"}, (
        "gcsfuse has no file locking — no manifest other than api-service.yaml may "
        f"mount the data bucket (a second writer corrupts SQLite / ChromaDB): {mounts}"
    )
    assert not any(_load_yaml(path).get("kind") == "Job" for path in _CLOUD_DIR.glob("*.yaml")), (
        "a Cloud Run Job is back in deploy/cloud — the demo reset runs in-process (F27)"
    )


@pytest.mark.security
def test_cloud_demo_reset_token_is_secret_managed_and_needs_demo_mode(
    cloud_api: dict[str, Any],
) -> None:
    env = _env_by_name(_service_container(cloud_api))
    assert "API_DEMO_RESET_TOKEN" in env, (
        "the cloud API must configure API_DEMO_RESET_TOKEN for the scheduled reset"
    )
    assert _uses_secret_manager(env["API_DEMO_RESET_TOKEN"]), (
        "API_DEMO_RESET_TOKEN must resolve from Secret Manager (valueFrom.secretKeyRef)"
    )
    # Settings refuse the token outside demo mode — a manifest that dropped
    # demo mode would fail its own boot.
    assert env.get("API_DEMO_MODE", {}).get("value") == "true", (
        "API_DEMO_RESET_TOKEN requires API_DEMO_MODE=true on the same service"
    )


@pytest.mark.security
def test_cloud_reset_token_is_not_an_admin_credential(cloud_api: dict[str, Any]) -> None:
    env = _env_by_name(_service_container(cloud_api))
    secret_names = {
        name: (entry.get("valueFrom") or {}).get("secretKeyRef", {}).get("name")
        for name, entry in env.items()
        if _uses_secret_manager(entry)
    }
    token_secret = secret_names["API_DEMO_RESET_TOKEN"]
    assert token_secret not in {secret_names.get("API_KEY"), secret_names.get("API_ADMIN_KEY")}, (
        "the demo-reset token must be its own secret — least privilege for the scheduler"
    )


# ===========================================================================
# Cloud Run deploy workflow + Cloud Build config.
# ===========================================================================
# `.github/workflows/deploy.yml` builds the two images via Cloud Build and
# applies the Knative manifests, authenticating to GCP with KEYLESS Workload
# Identity Federation. Like the manifests it deploys, the workflow is an
# operator artefact whose security properties must not silently regress. These
# static lockers pin:
#
#   - SUPPLY CHAIN. Every `uses:` Action is pinned by a 40-hex commit SHA
#     (mirrors ci.yml); the deployed Cloud Run revision references an immutable
#     @sha256 digest, never a floating `:latest`.
#   - KEYLESS AUTH. WIF only — no `credentials_json` (no long-lived SA key);
#     `id-token: write` is granted for the OIDC exchange.
#   - CI GATE. Deploy fires only after the "CI" workflow concludes successfully.
#   - COMMAND-INJECTION GUARD. No `${{ github.event.* }}` interpolation inside a
#     `run:` shell (mirrors ci.yml's stated principle).
#   - CONTAINMENT. ci.yml carries no GCP credential surface whatsoever — every
#     GCP touch lives in deploy.yml.
#   - BUILD HYGIENE. cloudbuild.yaml builds each image with the correct context
#     (api → `.`, frontend → `frontend/`) and pushes commit-tagged refs.
#
# All assertions are on tracked, CI-visible files; nothing here needs gcloud,
# a network, or a Docker daemon.
# ---------------------------------------------------------------------------

_USES_RE = re.compile(r"uses:\s*(\S+)")
# owner/repo[/path…]@<40 hex>  — a fully SHA-pinned Action reference.
_SHA_PINNED_USES_RE = re.compile(r"^[\w.-]+/[\w.-]+(?:/[\w.-]+)*@[0-9a-f]{40}$")
_RUN_BLOCK_RE = re.compile(r"^(\s*)run:\s*[|>]")


def _run_block_bodies(workflow_text: str) -> list[str]:
    """Return the shell body of every ``run: |`` / ``run: >`` block.

    A block is delimited by indentation: lines indented deeper than the ``run:``
    key belong to the script. Used to assert no ``${{ github.event.* }}`` value
    is interpolated straight into a shell command.
    """
    bodies: list[str] = []
    lines = workflow_text.splitlines()
    index = 0
    while index < len(lines):
        match = _RUN_BLOCK_RE.match(lines[index])
        if not match:
            index += 1
            continue
        indent = len(match.group(1))
        index += 1
        body: list[str] = []
        while index < len(lines):
            line = lines[index]
            if line.strip() == "":
                body.append(line)
                index += 1
                continue
            if (len(line) - len(line.lstrip())) <= indent:
                break
            body.append(line)
            index += 1
        bodies.append("\n".join(body))
    return bodies


def _cloudbuild_step(cloudbuild: dict[str, Any], step_id: str) -> dict[str, Any]:
    for step in cloudbuild.get("steps", []):
        if step.get("id") == step_id:
            return step
    raise AssertionError(f"cloudbuild.yaml has no step id {step_id!r}")


@pytest.fixture(scope="module")
def deploy_workflow() -> str:
    return _DEPLOY_WORKFLOW.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def ci_workflow() -> str:
    return _CI_WORKFLOW.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def cloudbuild() -> dict[str, Any]:
    return yaml.safe_load(_CLOUDBUILD.read_text(encoding="utf-8"))


def test_deploy_workflow_artifacts_exist() -> None:
    assert _DEPLOY_WORKFLOW.is_file(), ".github/workflows/deploy.yml is missing"
    assert _CLOUDBUILD.is_file(), "deploy/cloudbuild.yaml is missing"


# ---------------------------------------------------------------------------
# Every workflow file — generalised supply-chain lockers
#
# These hold for EVERY file under .github/workflows/, so a new workflow (e.g.
# the scheduled dependency audit) cannot escape them: actions pinned by commit
# SHA, no `github.event.*` interpolated into a `run:` script, and no GCP /
# deployment credential outside deploy.yml.
# ---------------------------------------------------------------------------

_WORKFLOW_FILES = sorted(_WORKFLOWS_DIR.glob("*.y*ml"))
_GCP_CREDENTIAL_NEEDLES = (
    "google-github-actions",
    "workload_identity_provider",
    "credentials_json",
    "id-token",
    "gcloud",
    "secretmanager",
    "secret-manager",
)


def test_workflow_lockers_see_every_workflow() -> None:
    # The parametrised lockers below iterate this glob; if it ever matched
    # nothing they would silently pass on an empty set.
    names = {path.name for path in _WORKFLOW_FILES}
    assert {"ci.yml", "deploy.yml", "dependency-audit.yml", "lock-refresh.yml"} <= names, names


@pytest.mark.security
@pytest.mark.parametrize("workflow", _WORKFLOW_FILES, ids=lambda path: path.name)
def test_every_workflow_pins_actions_by_commit_sha(workflow: Path) -> None:
    for ref in _USES_RE.findall(workflow.read_text(encoding="utf-8")):
        assert _SHA_PINNED_USES_RE.match(ref), (
            f"{workflow.name}: Action {ref!r} is not pinned by a 40-hex commit SHA — "
            "a floating tag is a silent-substitution / supply-chain vector"
        )


@pytest.mark.security
@pytest.mark.parametrize("workflow", _WORKFLOW_FILES, ids=lambda path: path.name)
def test_no_workflow_interpolates_event_data_into_a_run_script(workflow: Path) -> None:
    # Parsed per step, so single-line `run:` values are covered as well as blocks.
    for command in _workflow_run_commands(workflow.read_text(encoding="utf-8")):
        assert "${{ github.event" not in command, (
            f"{workflow.name} interpolates a `github.event.*` value directly into a "
            "`run:` script — route it through an env var (command-injection guard)"
        )


@pytest.mark.security
@pytest.mark.parametrize(
    "workflow",
    [path for path in _WORKFLOW_FILES if path != _DEPLOY_WORKFLOW],
    ids=lambda path: path.name,
)
def test_only_the_deploy_workflow_touches_gcp(workflow: Path) -> None:
    lowered = workflow.read_text(encoding="utf-8").lower()
    for needle in _GCP_CREDENTIAL_NEEDLES:
        assert needle not in lowered, (
            f"{workflow.name} references {needle!r} — deployment/GCP credentials must "
            "live only in deploy.yml"
        )


@pytest.mark.security
def test_scheduled_lock_audit_cannot_deploy_and_uses_the_reviewed_ignores() -> None:
    """The weekly lock audit (F26 follow-up) is read-only and can never deploy.

    deploy.yml fires on `workflow_run` of the workflow named "CI", so this one
    must never take that name; it runs on a clock (plus manual dispatch) with a
    read-only token, and audits the image lock with exactly the reviewed
    chromadb ignore set — a fifth suppression here is as unreviewed as in ci.yml.
    """
    text = _AUDIT_WORKFLOW.read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    assert workflow.get("name") != "CI", (
        "the scheduled audit is named 'CI' — every scheduled run would trigger deploy.yml"
    )
    triggers = _workflow_triggers(text)
    assert isinstance(triggers, dict), "dependency-audit.yml declares no triggers"
    assert {"schedule", "workflow_dispatch"} <= set(triggers), (
        f"dependency-audit.yml must run on a schedule (+ manual dispatch): {sorted(triggers)}"
    )
    assert workflow.get("permissions") == {"contents": "read"}, (
        "dependency-audit.yml must run with a read-only token (`contents: read`)"
    )
    for name, job in workflow.get("jobs", {}).items():
        assert job.get("permissions") in (None, {"contents": "read"}), (
            f"dependency-audit.yml job {name!r} widens the token permissions"
        )
    audits = [
        command
        for command in _workflow_run_commands(text)
        if "pip_audit" in command and _API_LOCK_IN_CONTEXT in command
    ]
    assert len(audits) == 1, "dependency-audit.yml must run exactly one audit of the image lock"
    (command,) = audits
    assert "--disable-pip" in command, "the lock audit must be a pinned-version lookup"
    assert set(_IGNORE_VULN_RE.findall(command)) == _EXPECTED_PIP_AUDIT_IGNORES, (
        "the scheduled lock audit must carry exactly the reviewed chromadb ignore set"
    )


@pytest.mark.security
def test_deploy_workflow_uses_keyless_wif(deploy_workflow: str) -> None:
    assert "google-github-actions/auth@" in deploy_workflow, (
        "deploy.yml must authenticate via google-github-actions/auth"
    )
    assert "workload_identity_provider:" in deploy_workflow, (
        "deploy.yml must use Workload Identity Federation (workload_identity_provider)"
    )
    assert "service_account:" in deploy_workflow, (
        "deploy.yml WIF auth must name the service_account to impersonate"
    )
    # The entire point of WIF is to NOT store a long-lived SA JSON key.
    assert "credentials_json" not in deploy_workflow, (
        "deploy.yml carries a `credentials_json` input — WIF must be keyless; a "
        "long-lived service-account JSON key is exactly what it eliminates"
    )
    assert re.search(r"id-token:\s*write", deploy_workflow), (
        "deploy.yml must grant `id-token: write` for the OIDC → WIF exchange"
    )


@pytest.mark.security
def test_deploy_workflow_is_gated_on_ci_success(deploy_workflow: str) -> None:
    assert "workflow_run:" in deploy_workflow, (
        "deploy.yml must trigger off the CI workflow (workflow_run), not a raw push"
    )
    assert re.search(r'workflows:\s*\[\s*"CI"\s*\]', deploy_workflow), (
        'deploy.yml workflow_run must key on the "CI" workflow name'
    )
    assert "github.event.workflow_run.conclusion == 'success'" in deploy_workflow, (
        "deploy.yml must deploy ONLY when the gating CI run concluded successfully"
    )


@pytest.mark.security
def test_deploy_workflow_pins_image_digests(deploy_workflow: str) -> None:
    # The deployed revision must reference an immutable @sha256 digest resolved at
    # deploy time — never a floating `:latest` (the supply-chain analogue of the
    # SHA-pinned Actions and the digest-pinned Dockerfile bases).
    assert "image_summary.digest" in deploy_workflow, (
        "deploy.yml must resolve each pushed tag to its immutable @sha256 digest"
    )
    assert re.search(r"API_IMAGE=[^\n]*@\$", deploy_workflow), (
        "deploy.yml must build the API image ref as `…@<digest>`, never `:latest`"
    )
    assert re.search(r"FRONTEND_IMAGE=[^\n]*@\$", deploy_workflow), (
        "deploy.yml must build the frontend image ref as `…@<digest>`, never `:latest`"
    )
    assert "gcloud run services replace" in deploy_workflow, (
        "deploy.yml must apply the api/frontend Services via `gcloud run services replace`"
    )
    # F27: the demo reset runs in the API — no Job is deployed any more.
    assert "gcloud run jobs replace" not in deploy_workflow, (
        "deploy.yml deploys a Cloud Run Job again — the demo reset runs in-process (F27)"
    )


@pytest.mark.security
def test_cloudbuild_builds_both_images_with_correct_context(cloudbuild: dict[str, Any]) -> None:
    api_args = _cloudbuild_step(cloudbuild, "build-api")["args"]
    frontend_args = _cloudbuild_step(cloudbuild, "build-frontend")["args"]
    # API: Dockerfile deploy/Dockerfile.api, context the repo root `.` (the root
    # .dockerignore applies and excludes .env / data / venv / frontend).
    assert "deploy/Dockerfile.api" in api_args, "api build must use deploy/Dockerfile.api"
    assert api_args[-1] == ".", f"api build context must be the repo root `.`; got {api_args[-1]!r}"
    # Frontend: Dockerfile deploy/Dockerfile.frontend, context `frontend/` — the
    # repo-root .dockerignore excludes frontend/, so `.` would be an empty tree.
    assert "deploy/Dockerfile.frontend" in frontend_args, (
        "frontend build must use deploy/Dockerfile.frontend"
    )
    assert frontend_args[-1] == "frontend", (
        f"frontend build context must be `frontend/`, never the repo root; "
        f"got {frontend_args[-1]!r}"
    )


@pytest.mark.security
def test_cloudbuild_pushes_commit_tagged_images(cloudbuild: dict[str, Any]) -> None:
    images = cloudbuild.get("images") or []
    joined = " ".join(images)
    assert "/api:${_COMMIT_SHA}" in joined and "/frontend:${_COMMIT_SHA}" in joined, (
        "cloudbuild.yaml must push api + frontend tagged by ${_COMMIT_SHA} so the "
        f"deploy step can pin an immutable per-commit digest; got {images}"
    )
    # _COMMIT_SHA carries NO default — a missing value must fail the build loudly,
    # never silently push a mutable `latest`-shaped tag.
    assert "_COMMIT_SHA" not in (cloudbuild.get("substitutions") or {}), (
        "cloudbuild.yaml must not default _COMMIT_SHA — require it at submit time"
    )


@pytest.mark.security
def test_cloudbuild_bakes_no_secret() -> None:
    text = _CLOUDBUILD.read_text(encoding="utf-8").lower()
    assert not re.search(r"\bsk-[a-z0-9]{8,}", text), "cloudbuild.yaml contains an sk- token"
    for needle in ("bearer ", "private key", "begin certificate", "credentials_json"):
        assert needle not in text, f"cloudbuild.yaml carries secret-shaped material: {needle!r}"


# ---------------------------------------------------------------------------
# API registry layer cache on Cloud Build (F26)
#
# Cloud Build workers are ephemeral, so the API build imports/exports a BuildKit
# layer cache from Artifact Registry. A cache hit reuses a layer WITHOUT
# re-running the step that made it — including the hash-verified dependency
# install — so the cache itself is a trust input. These lockers keep it:
#
#   - SCOPED. Cache refs live in this project's own Artifact Registry repo
#     (same write boundary as the images), never a third-party registry, and
#     never under the deployable `api` image name.
#   - ROTATED. The cache tag carries ${_CACHE_EPOCH}, which has no default and
#     which deploy.yml derives from the runner's UTC clock (ISO year-week) —
#     never from event data. The first build of each epoch is cold, bounding
#     poisoned-entry persistence and apt/torch staleness to one week.
#   - COMPLETE + NON-BLOCKING. mode=max (the builder stage is not in the final
#     image, so min mode would miss the dependency install); ignore-error=true
#     (a failed export never blocks a deploy); --load (the `images:` push reads
#     the worker daemon).
#   - PINNED EXECUTOR. The BuildKit image that runs every build step is
#     digest-pinned, like the Dockerfile bases.
# ---------------------------------------------------------------------------

_ARTIFACT_REGISTRY_REPO = "${_REGION}-docker.pkg.dev/${PROJECT_ID}/${_REPO}/"


def _step_args(step: dict[str, Any]) -> list[str]:
    return [str(arg) for arg in step.get("args", [])]


def _flag_values(args: list[str], flag: str) -> list[str]:
    """Values of *flag* in an argv list, in both ``--flag v`` and ``--flag=v`` form."""
    values = [args[i + 1] for i, arg in enumerate(args[:-1]) if arg == flag]
    values += [arg.partition("=")[2] for arg in args if arg.startswith(f"{flag}=")]
    return values


def _cache_spec(value: str) -> dict[str, str]:
    """``type=registry,ref=…,mode=max`` → ``{"type": "registry", …}``."""
    return dict(part.split("=", 1) for part in value.split(",") if "=" in part)


@pytest.mark.security
def test_cloudbuild_api_layer_cache_is_scoped_rotated_and_non_blocking(
    cloudbuild: dict[str, Any],
) -> None:
    api_args = _step_args(_cloudbuild_step(cloudbuild, "build-api"))
    assert api_args[:2] == ["buildx", "build"], (
        f"build-api must run `docker buildx build` to use the registry cache; got {api_args[:2]}"
    )
    cache_from = [_cache_spec(v) for v in _flag_values(api_args, "--cache-from")]
    cache_to = [_cache_spec(v) for v in _flag_values(api_args, "--cache-to")]
    assert cache_from and len(cache_to) == 1, (
        "build-api must import (--cache-from) and export (one --cache-to) a layer cache"
    )
    for spec in [*cache_from, *cache_to]:
        ref = spec.get("ref", "")
        assert spec.get("type") == "registry", f"cache must be a registry cache: {spec}"
        assert ref.startswith(_ARTIFACT_REGISTRY_REPO), (
            f"cache ref {ref!r} is outside this project's Artifact Registry repo — a "
            "third-party cache would let an outside party feed layers into the image"
        )
        assert not ref.startswith(f"{_ARTIFACT_REGISTRY_REPO}api:"), (
            f"cache ref {ref!r} shares the deployable image's name; keep it separate"
        )
        assert ref.endswith(":${_CACHE_EPOCH}"), (
            f"cache ref {ref!r} is not keyed by ${{_CACHE_EPOCH}} — a never-rotated "
            "cache lets one poisoned or stale layer persist indefinitely"
        )
    (export,) = cache_to
    assert export.get("mode") == "max", (
        "--cache-to must use mode=max: the builder stage (the dependency install) "
        "is not in the final image, so min mode caches nothing worth having"
    )
    assert export.get("ignore-error") == "true", (
        "--cache-to must set ignore-error=true — a cache export failure must never block a deploy"
    )
    assert "--load" in api_args, (
        "build-api must --load the image into the worker daemon; the `images:` push "
        "reads it from there"
    )
    assert "_CACHE_EPOCH" not in (cloudbuild.get("substitutions") or {}), (
        "cloudbuild.yaml must not default _CACHE_EPOCH — a default is a cache that "
        "never rotates; require it at submit time"
    )


@pytest.mark.security
def test_cloudbuild_buildkit_executor_is_digest_pinned(cloudbuild: dict[str, Any]) -> None:
    steps = cloudbuild.get("steps", [])
    api_index = next(i for i, s in enumerate(steps) if s.get("id") == "build-api")
    builders = _flag_values(_step_args(steps[api_index]), "--builder")
    assert len(builders) == 1, "build-api must name its buildx builder explicitly"
    creates = [
        (i, _step_args(step))
        for i, step in enumerate(steps)
        if _step_args(step)[:2] == ["buildx", "create"]
        and builders[0] in _flag_values(_step_args(step), "--name")
    ]
    assert len(creates) == 1, f"no single step creates the {builders[0]!r} builder"
    ((create_index, create_args),) = creates
    assert create_index < api_index, "the buildx builder must be created before build-api"
    assert _flag_values(create_args, "--driver") == ["docker-container"], (
        "the builder must use the docker-container driver (the only one here that "
        "can export a registry cache)"
    )
    images = [
        opt.partition("=")[2]
        for opt in _flag_values(create_args, "--driver-opt")
        if opt.startswith("image=")
    ]
    assert images, (
        "the buildx builder does not pin its BuildKit image — buildx would pull a "
        "floating `moby/buildkit:buildx-stable-1`"
    )
    assert all(_DIGEST_RE.search(image) for image in images), (
        f"BuildKit image not digest-pinned (@sha256:...): {images}. It executes every "
        "build step; a floating tag is a silent-substitution vector"
    )


@pytest.mark.security
def test_cloudbuild_buildkit_config_only_mirrors_docker_hub_via_google(
    cloudbuild: dict[str, Any],
) -> None:
    # BuildKit's container does not inherit the worker daemon's registry
    # settings, so deploy/buildkitd.toml routes Docker Hub pulls through
    # mirror.gcr.io (anonymous shared-IP pulls hit Docker Hub's limits). The
    # file must stay exactly that one stanza: a plain-http / insecure registry,
    # a second mirror, or any daemon setting would slip in unreviewed.
    creates = [
        _step_args(step)
        for step in cloudbuild.get("steps", [])
        if _step_args(step)[:2] == ["buildx", "create"]
    ]
    assert len(creates) == 1, "expected exactly one `buildx create` step"
    assert _flag_values(creates[0], "--buildkitd-config") == ["deploy/buildkitd.toml"], (
        "the buildx builder must load deploy/buildkitd.toml (--buildkitd-config)"
    )
    config = tomllib.loads(_BUILDKITD_CONFIG.read_text(encoding="utf-8"))
    assert config == {"registry": {"docker.io": {"mirrors": ["mirror.gcr.io"]}}}, (
        f"deploy/buildkitd.toml must hold only the docker.io → mirror.gcr.io stanza; got {config}"
    )


@pytest.mark.security
def test_deploy_workflow_derives_the_cache_epoch_from_the_clock(deploy_workflow: str) -> None:
    submit = [body for body in _run_block_bodies(deploy_workflow) if "gcloud builds submit" in body]
    assert len(submit) == 1, "deploy.yml must submit exactly one Cloud Build"
    (body,) = submit
    epoch = re.search(r'^\s*(\w+)="\$\(date -u \+%G-w%V\)"\s*$', body, re.MULTILINE)
    assert epoch, (
        "deploy.yml must derive the cache epoch from the UTC ISO year-week "
        '(`epoch="$(date -u +%G-w%V)"`) — a clock-bounded key, never event data'
    )
    assert f"_CACHE_EPOCH=${epoch.group(1)}" in body, (
        "deploy.yml does not pass the clock-derived epoch as _CACHE_EPOCH"
    )


# ===========================================================================
# CI workflow supply-chain checks.
# ===========================================================================
# `deploy.yml` already has its supply-chain posture locked above (SHA-pinned
# Actions, digest-pinned deploy, command-injection guard). `ci.yml` carries the
# *other* half of the supply chain — the dependency/secret scan gates and the
# CPU-torch posture — yet, before this check, only one ci.yml invariant was
# pinned (`test_ci_workflow_stays_gcp_credential_free`). Several lockers above
# claim to "mirror ci.yml" without a test that actually holds ci.yml to it.
# These lockers close that gap and consolidate the CI supply-chain surface:
#
#   - ACTION SHA-PINNING. Every `uses:` in ci.yml is a 40-hex commit SHA — a
#     floating `@v5` tag is a silent-substitution vector (mirrors deploy.yml).
#   - SCAN GATES. The three dependency/secret scanners (pip-audit,
#     detect-secrets, pnpm audit) are non-negotiable PR blockers and must not
#     silently vanish from CI.
#   - CPU-ONLY TORCH IN CI. The CUDA torch wheel (+ GBs of nvidia-* runtime) is
#     what the deployment images ship (deploy/Dockerfile.api `TORCH_INDEX_URL`
#     defaults to …/whl/cu126); it must never enter the CI dependency set.
#   - COMMAND-INJECTION GUARD. No `${{ github.event.* }}` interpolation inside a
#     `run:` shell — ci.yml states this design principle in its own header
#     comment; this test enforces it (mirrors the deploy.yml guard).
#
# All assertions are on the tracked `.github/workflows/ci.yml`; no network,
# gcloud, or Docker daemon needed.
# ---------------------------------------------------------------------------


@pytest.mark.security
def test_ci_workflow_carries_supply_chain_scan_gates(ci_workflow: str) -> None:
    # The three dependency/secret scan gates are load-bearing PR blockers; a
    # silent removal would reopen the known-CVE / committed-secret surface. Matched
    # in the run steps' commands (WI-0.5), so a comment cannot stand in for a gate.
    commands = [
        line
        for command in _workflow_run_commands(ci_workflow)
        for line in command.splitlines()
        if not line.strip().startswith("#")
    ]
    for needle, gate in (
        ("pip_audit", "pip-audit (Python dependency CVE scan)"),
        ("detect-secrets-hook", "detect-secrets (committed-secret scan)"),
        ("audit:ci", "pnpm audit (frontend runtime-dependency CVE scan)"),
    ):
        assert any(needle in line for line in commands), (
            f"ci.yml no longer runs the {gate} gate ({needle!r} missing) — the "
            "supply-chain scan gates are non-negotiable PR blockers"
        )


# The jobs that install the project on the image lock's versions (WI-0.3, WI-0.5).
_LOCKED_INSTALL_JOBS = ("test", "mypy", "postgres", "embedder")


def _job_install_lines(job: dict[str, Any]) -> list[str]:
    return [
        line.strip()
        for step in job.get("steps", [])
        for line in str(step.get("run", "")).splitlines()
        if "pip install" in line
    ]


@pytest.mark.security
@pytest.mark.decision("D46")
def test_ci_workflow_torch_is_cpu_only(ci_workflow: str, dockerfile: str) -> None:
    # CI has no GPU: the CUDA build belongs to the deployment images. Each job that
    # needs torch installs the CPU build, from torch's own index, at the exact version
    # the image pins. Parsed from the run steps, so a comment cannot trip or satisfy it.
    pinned = re.findall(r'pip install "(torch==[0-9.]+)"', dockerfile)
    assert len(pinned) == 1, "Dockerfile.api must pin torch by exact version, once"
    expected = (
        f'python -m pip install --no-deps "{pinned[0]}" '
        "--index-url https://download.pytorch.org/whl/cpu"
    )
    jobs = yaml.safe_load(ci_workflow)["jobs"]
    by_job = {
        name: [line for line in _job_install_lines(job) if "torch" in line]
        for name, job in jobs.items()
    }
    assert {name: lines for name, lines in by_job.items() if lines} == {
        name: [expected] for name in _LOCKED_INSTALL_JOBS
    }


@pytest.mark.security
@pytest.mark.decision("D46")
def test_ci_tests_run_on_the_image_lock(ci_workflow: str) -> None:
    jobs = yaml.safe_load(ci_workflow)["jobs"]
    # Everything third-party is hash-checked and nothing resolves outside the locks, in
    # every job that installs the project: the tests, mypy, the database tests and the
    # real embedder.
    for name in _LOCKED_INSTALL_JOBS:
        runs = [step["run"] for step in jobs[name]["steps"] if "run" in step]
        installs = [line for line in _job_install_lines(jobs[name]) if "torch==" not in line]
        assert installs == [
            'python -m pip install --require-hashes --no-deps -r "$IMAGE_LOCK"',
            "python -m pip install --require-hashes --no-deps -r deploy/requirements-dev.txt",
            "python -m pip install --no-deps -e .",
        ], name
        assert any('tests/locked_env.py filter > "$IMAGE_LOCK"' in run for run in runs), name
    test_runs = [step["run"] for step in jobs["test"]["steps"] if "run" in step]
    check = test_runs.index("python tests/locked_env.py check")
    assert check < next(i for i, run in enumerate(test_runs) if run.startswith("pytest "))
    assert "python -m pip install --require-hashes --no-deps -r deploy/requirements-dev.txt" in [
        step.get("run") for step in jobs["lint"]["steps"]
    ]


def test_ci_workflow_caches_the_tiktoken_encodings(ci_workflow: str) -> None:
    # F25/F31: without a cache every CI run downloads the tiktoken encodings
    # the suite reaches (~15 s of it before F25). The pytest step's TIKTOKEN_CACHE_DIR must be
    # exactly the path an actions/cache step restores.
    steps = yaml.safe_load(ci_workflow)["jobs"]["test"]["steps"]
    cached = {
        str(step.get("with", {}).get("path", "")).strip()
        for step in steps
        if str(step.get("uses", "")).startswith("actions/cache@")
    }
    pytest_steps = [s for s in steps if "pytest" in str(s.get("run", ""))]
    assert pytest_steps, "ci.yml test job has no pytest step"
    cache_dirs = {str((s.get("env") or {}).get("TIKTOKEN_CACHE_DIR", "")) for s in pytest_steps}
    assert "" not in cache_dirs, "the pytest step does not set TIKTOKEN_CACHE_DIR"
    assert cache_dirs <= cached, (
        f"pytest TIKTOKEN_CACHE_DIR {sorted(cache_dirs)} is not restored by an "
        f"actions/cache step (cached paths: {sorted(cached)})"
    )


# ---------------------------------------------------------------------------
# Core quality gates are wired as blocking CI checks
#
# The supply-chain *scan* gates (pip-audit / detect-secrets / pnpm audit) are
# already pinned above. These comments pin the four core *quality* gates so
# none can silently vanish from CI and let a regression merge:
#
#   - PRESENCE. Each gate is invoked as a real `run:` step in ci.yml (parsed
#     from the workflow, not matched against a comment).
#   - TOOL ANCHORING. The frontend `pnpm test` / `pnpm build` indirection is
#     anchored to its actual tooling in frontend/package.json: `test` MUST run
#     Vitest in non-watch mode (`vitest run` — a watch-mode invocation would
#     hang CI and never gate), `build` MUST run `next build`.
#   - BLOCKING. No job or step is marked `continue-on-error: true` (which turns
#     a gate advisory), and the gates run on `pull_request` so they can be
#     required status checks.
#
# All assertions are on the tracked workflow + package.json; no network, no
# pnpm, no Docker daemon.
# ---------------------------------------------------------------------------


def _workflow_run_commands(workflow_text: str) -> list[str]:
    """Every step's ``run:`` script across all jobs in a parsed workflow.

    Captures both single-line (``run: ruff check .``) and block
    (``run: |`` …) step bodies, which ``_run_block_bodies`` alone would miss.
    """
    workflow = yaml.safe_load(workflow_text)
    commands: list[str] = []
    for job in workflow.get("jobs", {}).values():
        for step in job.get("steps", []):
            run = step.get("run")
            if isinstance(run, str):
                commands.append(run)
    return commands


def _workflow_triggers(workflow_text: str) -> Any:
    """The ``on:`` trigger mapping, tolerating YAML 1.1 ``on`` → ``True``."""
    workflow = yaml.safe_load(workflow_text)
    triggers = workflow.get(True)
    if triggers is None:
        triggers = workflow.get("on")
    return triggers


@pytest.fixture(scope="module")
def frontend_package_scripts() -> dict[str, str]:
    data = json.loads(_FRONTEND_PACKAGE_JSON.read_text(encoding="utf-8"))
    return data.get("scripts", {})


@pytest.mark.security
def test_ci_workflow_carries_core_quality_gates(ci_workflow: str) -> None:
    # The four quality gates are non-negotiable PR blockers; a silent
    # removal would let a lint break, a failing test, a type/Vitest regression,
    # or a broken production build merge to main.
    commands = _workflow_run_commands(ci_workflow)

    def _runs(predicate: str) -> bool:
        return any(predicate in command for command in commands)

    for predicate, gate in (
        ("ruff check", "Ruff lint"),
        ("ruff format --check", "Ruff format check"),
        ("pytest", "pytest backend suite"),
        ("mypy", "mypy type check"),
        ("python tests/openapi_schema.py check", "tracked OpenAPI schema check (D34)"),
        ("pnpm check:api-types", "generated API types check (D34)"),
        ("pnpm typecheck", "frontend type-check against the generated types (D34)"),
        ("pnpm test", "Vitest frontend suite (pnpm test)"),
        ("pnpm build", "Next.js production build (pnpm build)"),
        ("tests/ci_signing.py drill", "test-key signing drill (D112, WI-0.8)"),
        ("tests/e2e/stack.sh test", "end-to-end test on the Compose stack (D34, D129)"),
    ):
        assert _runs(predicate), (
            f"ci.yml no longer invokes the {gate} gate (no `run:` step contains "
            f"{predicate!r}) — the core quality gates are non-negotiable PR blockers"
        )


@pytest.mark.security
def test_frontend_scripts_back_core_gates_with_vitest_and_next_build(
    frontend_package_scripts: dict[str, str],
) -> None:
    # ci.yml gates the frontend through the `pnpm test` / `pnpm build` script
    # indirection. Anchor that indirection to the expected tools so the
    # gate cannot be hollowed out by rewriting the script body.
    test_script = frontend_package_scripts.get("test", "")
    assert "vitest" in test_script, (
        "frontend `test` script no longer runs Vitest — `pnpm test` is the CI "
        f"Vitest gate (got {test_script!r})"
    )
    assert "run" in test_script.split(), (
        "frontend `test` script runs Vitest in watch mode — CI needs `vitest run` "
        f"(non-watch); a watch invocation hangs the gate forever (got {test_script!r})"
    )
    build_script = frontend_package_scripts.get("build", "")
    assert "next build" in build_script, (
        "frontend `build` script no longer runs `next build` — `pnpm build` is the "
        f"CI Next.js production-build gate (got {build_script!r})"
    )


@pytest.mark.security
def test_ci_workflow_quality_gates_are_blocking(ci_workflow: str) -> None:
    # A gate marked `continue-on-error: true` reports green even when it fails —
    # advisory, not blocking. None of the CI jobs/steps may carry it.
    workflow = yaml.safe_load(ci_workflow)
    for job_name, job in workflow.get("jobs", {}).items():
        assert job.get("continue-on-error") is not True, (
            f"ci.yml job {job_name!r} is `continue-on-error: true` — a failing gate "
            "would still report success; CI gates must block the PR"
        )
        for step in job.get("steps", []):
            if step.get("continue-on-error") is True:
                label = step.get("name") or step.get("uses") or step.get("run")
                raise AssertionError(
                    f"ci.yml job {job_name!r} step {label!r} is "
                    "`continue-on-error: true` — a failing gate would still report "
                    "success; CI gates must block the PR"
                )

    # The gates must run on pull_request so they can be required status checks
    # on `main` — a push-only workflow never gates a PR before merge.
    triggers = _workflow_triggers(ci_workflow)
    assert isinstance(triggers, dict) and "pull_request" in triggers, (
        "ci.yml does not trigger on `pull_request` — the gates cannot block a PR "
        "before merge unless they run on pull_request events"
    )


@pytest.mark.security
@pytest.mark.decision("D46")
def test_ci_workflow_runs_on_main_and_development(ci_workflow: str) -> None:
    # All rebuild work lands on `development` (D46, WI-0.1): a workflow that
    # triggers on `main` only runs no gate on that work at all. Both the push
    # and the pull_request triggers must list both branches.
    triggers = _workflow_triggers(ci_workflow)
    assert isinstance(triggers, dict), "ci.yml declares no triggers"
    for event in ("push", "pull_request"):
        trigger = triggers.get(event)
        assert isinstance(trigger, dict), f"ci.yml has no `{event}` trigger mapping"
        branches = trigger.get("branches")
        assert isinstance(branches, list), f"ci.yml `{event}` trigger lists no branches"
        assert {"main", "development"} <= set(branches), (
            f"ci.yml `{event}` trigger must list both `main` and `development` "
            f"(got {branches!r}) — otherwise no gate runs on rebuild work"
        )


@pytest.mark.security
@pytest.mark.decision("D106", "D125")
def test_ci_workflow_runs_the_tracked_test_list_check(ci_workflow: str) -> None:
    # D106, D125 (WI-0.2): CI fails when a security-marked test disappears
    # without a retire-list entry. The Python side runs in the `test` job, the
    # Vitest side in the `frontend` job; both must be real `run:` steps.
    jobs = yaml.safe_load(ci_workflow).get("jobs", {})

    def runs(job: str) -> list[str]:
        return [step["run"] for step in jobs.get(job, {}).get("steps", []) if "run" in step]

    python_side = [r for r in runs("test") if "tests/check_test_lists.py" in r]
    assert python_side and "--vitest" not in python_side[0], (
        "ci.yml `test` job must run `python tests/check_test_lists.py` (Python side)"
    )
    vitest_side = [r for r in runs("frontend") if "check_test_lists.py --vitest" in r]
    assert vitest_side and "vitest list --json" in vitest_side[0], (
        "ci.yml `frontend` job must run `vitest list --json` and then "
        "`check_test_lists.py --vitest` in one step"
    )


@pytest.mark.security
@pytest.mark.decision("D106", "D125")
def test_ci_workflow_runs_the_test_list_check_on_the_full_history(ci_workflow: str) -> None:
    # The check reads every version of the inventory (owner, 2026-12-03), so each job that
    # runs it needs the whole history; a shallow checkout makes the check fail.
    workflow = yaml.safe_load(ci_workflow)
    for job in ("test", "frontend"):
        steps = workflow["jobs"][job]["steps"]
        checks = [s for s in steps if "check_test_lists.py" in s.get("run", "")]
        assert len(checks) == 1, f"ci.yml `{job}` must run the test-list check once"
        assert "if" not in checks[0] and "continue-on-error" not in checks[0]
        assert "--base-ref" not in checks[0]["run"], "the base comparison was replaced"
        checkout = next(s for s in steps if "actions/checkout@" in s.get("uses", ""))
        assert checkout["with"]["fetch-depth"] == 0, f"ci.yml `{job}` needs the full history"


# ---------------------------------------------------------------------------
# CI on PostgreSQL, the real embedder and mypy (D109, D55, D129, D115; WI-0.5)
#
#   - POSTGRESQL. A service on 18 and 19, each image by digest; the job connects
#     over TCP and fails on a server of another major version. Step 1 runs the
#     database tests against it.
#   - REAL EMBEDDER. The product's own model, fetched at a pinned revision with
#     the HF_TOKEN secret delivered as a file, kept out of every CI cache and
#     artefact, loaded offline by the product's own loader. Skips only on a fork's
#     pull request (GitHub passes no secrets there); a missing secret on any other
#     run fails (tests/ops/test_ci_embedder.py).
#   - MYPY. A blocking job; the configuration is locked by tests/ops/test_mypy.py.
#   - NO HOSTED LLM. The only secret CI reads is the Hugging Face token.
# ---------------------------------------------------------------------------

_DIGEST_PINNED_IMAGE_RE = re.compile(r"^[\w.\-/]+:[\w.\-]+@sha256:[0-9a-f]{64}$")
_MATRIX_EXPR_RE = re.compile(r"^\$\{\{\s*matrix\.(\w+)\s*\}\}$")
_FORK_SKIP = (
    "github.event_name != 'pull_request' || "
    "github.event.pull_request.head.repo.full_name == github.repository"
)


def _job_images(job: dict[str, Any]) -> list[str]:
    """Every service and container image of *job*, matrix references resolved."""
    raw: list[str] = [str(svc.get("image", "")) for svc in (job.get("services") or {}).values()]
    container = job.get("container")
    if container:
        raw.append(str(container.get("image", "") if isinstance(container, dict) else container))
    include = ((job.get("strategy") or {}).get("matrix") or {}).get("include") or []
    images: list[str] = []
    for image in raw:
        match = _MATRIX_EXPR_RE.match(image)
        if match:
            images.extend(str(row[match.group(1)]) for row in include)
        else:
            images.append(image)
    return images


@pytest.mark.security
@pytest.mark.decision("D46")
@pytest.mark.parametrize("workflow", _WORKFLOW_FILES, ids=lambda path: path.name)
def test_every_workflow_pins_service_and_container_images_by_digest(workflow: Path) -> None:
    jobs = yaml.safe_load(workflow.read_text(encoding="utf-8")).get("jobs", {})
    for name, job in jobs.items():
        for image in _job_images(job):
            assert _DIGEST_PINNED_IMAGE_RE.match(image), (
                f"{workflow.name} job {name!r} runs image {image!r} without a digest"
            )


@pytest.mark.decision("D109", "D055")
def test_ci_runs_a_postgres_service_on_18_and_19(ci_workflow: str) -> None:
    job = yaml.safe_load(ci_workflow)["jobs"]["postgres"]
    include = job["strategy"]["matrix"]["include"]
    assert job["strategy"].get("fail-fast") is False, "one major's failure must not hide the other"
    assert sorted(row["postgres"] for row in include) == ["18", "19"]
    for row in include:
        assert re.match(rf"^postgres:{row['postgres']}\.\d+-[a-z]+@sha256:", row["image"]), row
    assert job["services"]["postgres"]["image"] == "${{ matrix.image }}"
    assert "pg_isready" in job["services"]["postgres"]["options"]
    # The check connects over TCP with a password and compares the server's major
    # version with the matrix entry, so a wrong image cannot pass.
    assert job["env"]["PGHOST"] == "localhost" and "PGPASSWORD" in job["env"]
    step = _step(job, "Connect and check the server's major version")
    assert step["env"]["EXPECTED_MAJOR"] == "${{ matrix.postgres }}"
    assert "SHOW server_version_num" in step["run"] and "$EXPECTED_MAJOR" in step["run"]
    assert "if" not in job
    assert not [s.get("name") for s in job["steps"] if "if" in s or "continue-on-error" in s]
    assert "POSTGRES_HOST_AUTH_METHOD" not in str(job["services"]), "no trust authentication"


@pytest.mark.security
@pytest.mark.decision("D055", "D069", "D126")
def test_ci_runs_the_database_tests_on_every_postgres_major(ci_workflow: str) -> None:
    jobs = yaml.safe_load(ci_workflow)["jobs"]
    tests = _step(jobs["postgres"], "Run the test suite on PostgreSQL")
    # The whole default suite (WI-1.4): the tests that need the server live outside
    # tests/database too (the user tier, the integration tests).
    assert tests["run"] == "pytest -n auto"
    # With the flag a missing server fails instead of skipping; no other job sets it.
    assert tests["env"]["SEC_GS_TEST_POSTGRES"] == "1"
    assert set(tests["env"]) == {"SEC_GS_TEST_POSTGRES", "TIKTOKEN_CACHE_DIR"}
    assert "if" not in tests and "continue-on-error" not in tests
    # The suite runs the test-list check on this repository, which refuses a shallow clone.
    (checkout,) = [s for s in jobs["postgres"]["steps"] if "actions/checkout@" in s.get("uses", "")]
    assert checkout["with"]["fetch-depth"] == 0
    asking = [name for name, job in jobs.items() if "SEC_GS_TEST_POSTGRES" in str(job)]
    assert asking == ["postgres"]


@pytest.mark.security
@pytest.mark.decision("D115")
def test_ci_runs_mypy_as_a_blocking_job(ci_workflow: str) -> None:
    job = yaml.safe_load(ci_workflow)["jobs"]["mypy"]
    assert "if" not in job
    (step,) = [s for s in job["steps"] if s.get("run") == "mypy"]
    # Bare `mypy`: the files and the strict list come from pyproject.toml only.
    assert "if" not in step and "continue-on-error" not in step


@pytest.fixture(scope="module")
def embedder_job(ci_workflow: str) -> dict[str, Any]:
    return yaml.safe_load(ci_workflow)["jobs"]["embedder"]


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    (step,) = [s for s in job["steps"] if s.get("name") == name]
    return step


@pytest.mark.security
@pytest.mark.decision("D129")
def test_ci_embedder_job_skips_only_on_a_forks_pull_request(
    embedder_job: dict[str, Any],
) -> None:
    # The job-level condition is the one place it may skip; on every push it runs.
    assert embedder_job["if"] == _FORK_SKIP
    fetch = _step(embedder_job, "Fetch the pinned model")
    assert fetch["id"] == "fetch" and "if" not in fetch
    assert fetch["run"] == "python tests/ci_embedder.py fetch"
    tests = _step(embedder_job, "Run the real-embedder tests")
    # Only the fetch's own verdict (a fork without a token) may skip the tests.
    assert tests["if"] == "steps.fetch.outputs.fetched == 'true'"
    assert tests["run"] == "pytest tests/providers/test_local_real_model.py"
    assert tests["env"]["SEC_GS_TEST_REAL_EMBEDDER"] == "1"


@pytest.mark.security
@pytest.mark.decision("D129")
def test_ci_embedder_token_is_a_file_for_the_download_only(
    ci_workflow: str, embedder_job: dict[str, Any]
) -> None:
    write = _step(embedder_job, "Write the Hugging Face token to a file")
    assert write["env"]["HF_TOKEN_SECRET"] == "${{ secrets.HF_TOKEN }}"
    assert "umask 077" in write["run"]
    token_file = write["env"]["HF_TOKEN_FILE"]
    assert token_file.startswith("${{ runner.temp }}/")
    fetch = _step(embedder_job, "Fetch the pinned model")
    assert fetch["env"]["HF_TOKEN_FILE"] == token_file
    # CI reads one secret, the Hugging Face token, in exactly one step of the two jobs
    # that load the real model; no hosted-LLM key (D129). The tests run without a token.
    jobs = yaml.safe_load(ci_workflow)["jobs"]
    readers = [
        (name, step.get("name"))
        for name, job in jobs.items()
        for step in job.get("steps", [])
        if re.search(r"\$\{\{\s*secrets\.", yaml.safe_dump(step))
    ]
    assert readers == [
        ("embedder", "Write the Hugging Face token to a file"),
        ("e2e", "Write the Hugging Face token to a file"),
    ]
    assert re.findall(r"\$\{\{\s*secrets\.(\w+)", ci_workflow) == ["HF_TOKEN"] * 2
    tests = _step(embedder_job, "Run the real-embedder tests")
    assert not {"HF_TOKEN", "HF_TOKEN_FILE", "HF_TOKEN_SECRET"} & set(tests["env"])


@pytest.mark.security
@pytest.mark.decision("D129")
def test_ci_never_caches_or_uploads_the_model(
    ci_workflow: str, embedder_job: dict[str, Any]
) -> None:
    # The weights are gated under the Gemma licence: a pull request can restore caches
    # made on a branch, and an artefact is downloadable.
    hf_home = _step(embedder_job, "Fetch the pinned model")["env"]["HF_HOME"]
    assert hf_home.startswith("${{ runner.temp }}/")
    tests = _step(embedder_job, "Run the real-embedder tests")
    assert tests["env"]["HF_HOME"] == hf_home
    assert tests["env"]["HF_HUB_OFFLINE"] == "1", "the tests load the fetched files only"
    jobs = yaml.safe_load(ci_workflow)["jobs"]
    for step in [*embedder_job["steps"], *jobs["e2e"]["steps"]]:
        uses = str(step.get("uses", ""))
        assert not uses.startswith(("actions/cache", "actions/upload-artifact")), uses
    for name, job in jobs.items():
        for step in job.get("steps", []):
            if str(step.get("uses", "")).startswith("actions/cache"):
                path = str(step.get("with", {}).get("path", ""))
                assert "hf" not in path.lower() and "huggingface" not in path.lower(), name


@pytest.mark.decision("D129")
def test_only_the_embedder_job_asks_for_the_real_model(ci_workflow: str) -> None:
    # Elsewhere the real-model tests skip; in the embedder job a missing model fails.
    jobs = yaml.safe_load(ci_workflow)["jobs"]
    asking = {
        name
        for name, job in jobs.items()
        for step in job.get("steps", [])
        if "SEC_GS_TEST_REAL_EMBEDDER" in (step.get("env") or {})
    }
    assert asking == {"embedder"}
    assert "SEC_GS_TEST_REAL_EMBEDDER" not in str(jobs["embedder"].get("env", {}))


@pytest.mark.security
@pytest.mark.decision("D34", "D46")
def test_ci_fails_on_a_stale_api_schema_or_stale_frontend_types(ci_workflow: str) -> None:
    # Both links of the contract, each in the job that has its toolchain: the tracked
    # schema against the app, the generated types against the tracked schema.
    jobs = yaml.safe_load(ci_workflow)["jobs"]
    for job, command in (
        ("test", "python tests/openapi_schema.py check"),
        ("frontend", "pnpm check:api-types"),
        ("frontend", "pnpm typecheck"),
    ):
        (step,) = [s for s in jobs[job]["steps"] if command in s.get("run", "")]
        assert step["run"] == command and "if" not in step, command


# ---------------------------------------------------------------------------
# The end-to-end test on the Compose stack (D34, D129, D37; WI-0.11)
#
#   - EVERY PUSH. The `e2e` job skips only on a fork's pull request, which gets no
#     secret for the gated model; nothing else may skip, retry or soften the test.
#   - THE SHIPPED STACK. tests/e2e/stack.sh starts the two shipped Compose files plus
#     one override that holds only what a test run needs.
#   - A PINNED BROWSER. Playwright runs in its own image, by digest, at the version the
#     frontend lock holds; nothing downloads a browser.
# ---------------------------------------------------------------------------

_E2E_STACK = _REPO_ROOT / "tests" / "e2e" / "stack.sh"
_E2E_OVERRIDE = _REPO_ROOT / "tests" / "e2e" / "docker-compose.e2e.yml"
_PLAYWRIGHT_CONFIG = _REPO_ROOT / "frontend" / "playwright.config.ts"


@pytest.fixture(scope="module")
def e2e_job(ci_workflow: str) -> dict[str, Any]:
    return yaml.safe_load(ci_workflow)["jobs"]["e2e"]


@pytest.mark.security
@pytest.mark.decision("D34", "D129", "D46")
def test_ci_e2e_job_runs_the_smoke_test_on_every_push(e2e_job: dict[str, Any]) -> None:
    assert e2e_job["if"] == _FORK_SKIP
    commands = [
        step["run"] for step in e2e_job["steps"] if "tests/e2e/stack.sh" in step.get("run", "")
    ]
    assert commands == [
        f"tests/e2e/stack.sh {command}"
        for command in ("build", "fetch-model", "up", "test", "logs")
    ]
    for step in e2e_job["steps"]:
        # The logs explain a failure; no other step is conditional.
        expected = "failure()" if step.get("run") == "tests/e2e/stack.sh logs" else None
        assert step.get("if") == expected, step.get("name")
    config = _PLAYWRIGHT_CONFIG.read_text(encoding="utf-8")
    assert "retries: 0," in config and "forbidOnly: true," in config


@pytest.mark.security
@pytest.mark.decision("D129")
def test_ci_e2e_token_is_a_file_for_the_download_only(e2e_job: dict[str, Any]) -> None:
    write = _step(e2e_job, "Write the Hugging Face token to a file")
    assert write["env"]["HF_TOKEN_SECRET"] == "${{ secrets.HF_TOKEN }}"
    assert write["run"].startswith("umask 077\n")
    token_file = write["env"]["HF_TOKEN_FILE"]
    assert token_file.startswith("${{ runner.temp }}/")
    holders = [step["name"] for step in e2e_job["steps"] if "HF_TOKEN_FILE" in step.get("env", {})]
    assert holders == [write["name"], "Fetch the pinned model"]
    assert _step(e2e_job, "Fetch the pinned model")["env"] == {"HF_TOKEN_FILE": token_file}
    # The fetch is ci_embedder.py, which deletes the file, pins the revision and fails
    # without a token (tests/ops/test_ci_embedder.py). It gets no variable that could
    # make it take a missing token for a fork's.
    stack = _E2E_STACK.read_text(encoding="utf-8")
    assert "sec-gs-api:e2e /ci_embedder.py fetch" in stack
    assert not re.search(r"EVENT_NAME|HEAD_REPO|HF_TOKEN=", stack)


@pytest.mark.security
@pytest.mark.decision("D46", "D34")
def test_e2e_browser_is_the_digest_pinned_playwright_image() -> None:
    stack = _E2E_STACK.read_text(encoding="utf-8")
    (image,) = re.findall(r'^PLAYWRIGHT_IMAGE="([^"]+)"$', stack, re.M)
    assert _DIGEST_PINNED_IMAGE_RE.match(image), image
    package = json.loads(_FRONTEND_PACKAGE_JSON.read_text(encoding="utf-8"))
    version = package["devDependencies"]["@playwright/test"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", version), "an exact version"
    assert image.startswith(f"mcr.microsoft.com/playwright:v{version}-"), (
        "the image's browser belongs to another Playwright version"
    )
    for path in (_E2E_STACK, _CI_WORKFLOW):
        assert "playwright install" not in path.read_text(encoding="utf-8"), path.name


@pytest.mark.security
@pytest.mark.decision("D34", "D37", "D129")
def test_e2e_stack_is_the_shipped_compose_files_plus_test_inputs() -> None:
    stack = _E2E_STACK.read_text(encoding="utf-8")
    assert re.findall(r'-f "\$\{REPO\}/([^"]+)"', stack) == [
        "deploy/docker-compose.yml",
        "deploy/docker-compose.cpu.yml",
        "tests/e2e/docker-compose.e2e.yml",
    ]
    override = yaml.load(
        _E2E_OVERRIDE.read_text(encoding="utf-8"),
        Loader=_ComposeLoader,  # noqa: S506 — a SafeLoader subclass
    )
    services = override["services"]
    assert {name: set(service) for name, service in services.items()} == {
        "api": {"image", "env_file", "environment", "volumes"},
        "migrate": {"image"},
        "frontend": {"image"},
        "nginx": {"ports", "volumes"},
    }
    assert services["migrate"]["image"] == services["api"]["image"], "the image under test"
    # No key, pepper, provider or auth setting is slipped in beside the shipped ones.
    assert services["api"]["environment"] == {"HF_HOME": "/app/data/hf", "HF_HUB_OFFLINE": "1"}
    assert isinstance(services["api"]["env_file"], _Reset), "a local deploy/.env is never read"
    assert all(port.startswith("127.0.0.1:") for port in services["nginx"]["ports"])
    # Its secrets come from the run's own directory, never from deploy/secrets.
    shipped = yaml.safe_load(_COMPOSE.read_text(encoding="utf-8"))["secrets"]
    assert set(override["secrets"]) == set(shipped), "every shipped secret is replaced"
    for name, secret in override["secrets"].items():
        assert re.fullmatch(rf"\$\{{E2E_DIR:\?[^}}]+\}}/{name}", secret["file"]), secret


# ---------------------------------------------------------------------------
# CI's test signing with throwaway keys (D112; WI-0.8)
#
#   - EVERY RUN. The `signing` job has no condition (it needs no secret, so it runs
#     on a fork's pull request too) and needs the frontend job's build.
#   - THE BYTES BUILT. The frontend job publishes its build's SHA-256 as a job
#     output; the signing job checks the downloaded build against it before signing.
#   - OFFLINE. The drill runs in a fresh network namespace (`sudo unshare --net`),
#     dropped back to the runner user, with the system Python; the script refuses
#     to start with any route but loopback (tests/ops/test_ci_signing.py).
#   - PINNED COSIGN. cosign arrives only through `tests/ci_signing.py
#     install-cosign`, which checks the pinned SHA-256; no installer action.
#   - NOTHING LEAVES. The job reads no secret, asks for no token, uploads and caches
#     nothing: the throwaway keys die with the runner.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def signing_job(ci_workflow: str) -> dict[str, Any]:
    return yaml.safe_load(ci_workflow)["jobs"]["signing"]


@pytest.mark.security
@pytest.mark.decision("D112")
def test_ci_signing_job_runs_the_drill_offline_on_every_run(
    signing_job: dict[str, Any],
) -> None:
    assert "if" not in signing_job, "the drill needs no secret: it runs on every run"
    assert signing_job["needs"] == "frontend"
    for step in signing_job["steps"]:
        assert "if" not in step and "continue-on-error" not in step, step.get("name")
    drill = _step(signing_job, "Sign and verify offline with throwaway keys")
    command = " ".join(drill["run"].replace("\\\n", " ").split())
    assert command.startswith(
        'sudo unshare --net -- setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups -- '
        "/usr/bin/python3 tests/ci_signing.py drill "
    ), "the drill runs as the runner user in a fresh network namespace"
    assert '"$WHEEL_DIR"/*.whl "$FRONTEND_TAR"' in command, "both test builds are signed"
    assert drill["env"]["FRONTEND_TAR"] == "${{ runner.temp }}/frontend/frontend-build.tar"
    for name in ("COSIGN", "SIGNING_DIR", "WHEEL_DIR"):
        assert drill["env"][name].startswith("${{ runner.temp }}/"), name
    # The wheel is built as the image's project stage builds it.
    build = _step(signing_job, "Build the wheel")["run"]
    assert "--require-hashes --no-deps -r deploy/requirements-build.txt" in build
    assert "pip wheel --no-deps --no-build-isolation" in build


@pytest.mark.security
@pytest.mark.decision("D112")
def test_ci_signs_only_the_frontend_build_the_frontend_job_made(
    ci_workflow: str, signing_job: dict[str, Any]
) -> None:
    frontend = yaml.safe_load(ci_workflow)["jobs"]["frontend"]
    assert frontend["outputs"]["build-sha256"] == "${{ steps.pack.outputs.sha256 }}"
    (pack,) = [s for s in frontend["steps"] if s.get("id") == "pack"]
    assert ".next/standalone .next/static" in pack["run"], "what Dockerfile.frontend ships"
    assert 'sha256sum "$FRONTEND_TAR"' in pack["run"] and "$GITHUB_OUTPUT" in pack["run"]
    upload = _step(frontend, "Hand the frontend build to the signing job")
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["path"] == pack["env"]["FRONTEND_TAR"]
    assert upload["with"]["if-no-files-found"] == "error"
    assert upload["with"]["retention-days"] == 1
    fetch = _step(signing_job, "Fetch the frontend build")
    assert fetch["uses"].startswith("actions/download-artifact@")
    assert fetch["with"]["name"] == upload["with"]["name"]
    check = _step(signing_job, "Check the frontend build is the one the frontend job made")
    assert check["env"]["EXPECTED_SHA256"] == "${{ needs.frontend.outputs.build-sha256 }}"
    assert "sha256sum --check --strict" in check["run"]
    names = [step.get("name") for step in signing_job["steps"]]
    assert names.index(check["name"]) < names.index(
        "Sign and verify offline with throwaway keys"
    ), "the hash is checked before anything is signed"


@pytest.mark.security
@pytest.mark.decision("D112", "D046")
def test_ci_installs_cosign_only_through_the_pinned_helper(ci_workflow: str) -> None:
    assert "cosign-installer" not in ci_workflow
    jobs = yaml.safe_load(ci_workflow)["jobs"]
    installs = [
        (name, step["run"])
        for name, job in jobs.items()
        for step in job.get("steps", [])
        if "install-cosign" in step.get("run", "")
    ]
    assert installs == [("signing", 'python tests/ci_signing.py install-cosign "$COSIGN"')]
    for name, job in jobs.items():
        for step in job.get("steps", []):
            run = step.get("run", "")
            assert not re.search(r"\b(curl|wget)\b[^\n]*cosign", run), (name, step.get("name"))
    helper = (_REPO_ROOT / "tests" / "ci_signing.py").read_text(encoding="utf-8")
    assert re.search(r'^COSIGN_VERSION = "v\d+\.\d+\.\d+"$', helper, re.M)
    assert re.search(r'^COSIGN_SHA256 = \(\s*"[0-9a-f]{64}"', helper, re.M)


@pytest.mark.security
@pytest.mark.decision("D112")
def test_ci_signing_job_reads_no_secret_and_keeps_nothing(signing_job: dict[str, Any]) -> None:
    text = yaml.safe_dump(signing_job)
    assert "secrets." not in text, "throwaway keys need no secret"
    assert "permissions" not in signing_job, "the workflow's read-only token is enough"
    assert "id-token" not in text, "no keyless signing, no OIDC token"
    for step in signing_job["steps"]:
        uses = str(step.get("uses", ""))
        assert not uses.startswith(("actions/upload-artifact", "actions/cache")), uses


# ---------------------------------------------------------------------------
# ChromaDB attack-surface lockers
# ---------------------------------------------------------------------------
#
# The pip-audit job suppresses four chromadb advisories (CVE-2026-45829 /
# -45830 / -45831 / -45833). Every one of them lives in the Chroma **server**:
# the FastAPI HTTP surface, its tenant model, and its RBAC authorization
# provider. The suppressions are therefore only sound while this project keeps
# embedding ChromaDB as a local ``chromadb.PersistentClient`` and never serves,
# calls, or authorizes a Chroma HTTP endpoint.
#
# That precondition used to live in a workflow comment. These two lockers make
# it executable: the first fails the moment a server-surface symbol appears in
# ``src/``, the second fails the moment the ignore list drifts from the
# reviewed set. Neither needs Docker or a network.

# Client constructors that speak to a Chroma **server** rather than a local
# file. ``PersistentClient`` (the sanctioned one) is deliberately absent.
_CHROMA_SERVER_CLIENTS = frozenset({"HttpClient", "AsyncHttpClient", "CloudClient", "Client"})

# The keyword that turns a collection's embedding-function config into remote
# code execution (CVE-2026-45829 / -45833).
_CHROMA_RCE_KEYWORD = "trust_remote_code"

# Substrings identifying Chroma's authn/authz provider stack (CVE-2026-45831).
_CHROMA_AUTHZ_MARKERS = ("AuthorizationProvider", "AuthenticationProvider", "SimpleRBAC")

# The four orjson 3.13.0 advisories (SV-F13): reviewed 2026-12-11, no fixed release.
# Their preconditions are locked further down (``test_src_never_hands_orjson_…``).
_ORJSON_PIP_AUDIT_IGNORES = frozenset(
    {
        "CVE-2026-111182",
        "CVE-2026-111186",
        "CVE-2026-111189",
        "CVE-2026-120506",
    }
)

_EXPECTED_PIP_AUDIT_IGNORES = (
    frozenset(
        {
            "CVE-2026-45829",
            "CVE-2026-45830",
            "CVE-2026-45831",
            "CVE-2026-45833",
        }
    )
    | _ORJSON_PIP_AUDIT_IGNORES
)

_IGNORE_VULN_RE = re.compile(r"--ignore-vuln\s+(\S+)")


def _ignored_vulns(command: str) -> set[str]:
    """The ``--ignore-vuln`` tokens a run script passes, its shell comments skipped."""
    return {
        token
        for line in command.splitlines()
        if not line.strip().startswith("#")
        for token in _IGNORE_VULN_RE.findall(line)
    }


def _dotted_name(node: ast.AST) -> str:
    """Render an attribute/name chain as a dotted string (``a.b.c``)."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _chroma_server_surface_violations(source: str, label: str) -> list[str]:
    """Return every Chroma **server**-surface use in *source*.

    AST-based on purpose: a substring grep over the tree trips on the
    word ``PersistentClient`` inside a docstring (``database/reindex.py``
    has exactly that), and would equally miss a symbol reached through an
    ``import ... as`` alias.
    """
    violations: list[str] = []
    tree = ast.parse(source)

    # Resolve module aliases first: ``import chromadb as db`` makes
    # ``db.HttpClient(...)`` the same call as ``chromadb.HttpClient(...)``,
    # and matching the literal base name alone would sail straight past it.
    chroma_module_names = {"chromadb"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "chromadb" or alias.name.startswith("chromadb."):
                    chroma_module_names.add(alias.asname or alias.name.split(".")[0])

    for node in ast.walk(tree):
        # ``chromadb.HttpClient(...)`` / ``db.Client(...)`` for any binding
        # of the chromadb module.
        if (
            isinstance(node, ast.Attribute)
            and node.attr in _CHROMA_SERVER_CLIENTS
            and _dotted_name(node.value).split(".")[-1] in chroma_module_names
        ):
            violations.append(f"{label}:{node.lineno}: chromadb.{node.attr} (server client)")

        # ``from chromadb import HttpClient`` / ``from chromadb.auth import
        # SimpleRBACAuthorizationProvider`` (aliased or not). An import alias
        # is neither a Name nor an Attribute, so the marker sweep below can
        # never see it — both checks have to happen here.
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.startswith("chromadb"):
                for alias in node.names:
                    if alias.name in _CHROMA_SERVER_CLIENTS:
                        violations.append(
                            f"{label}:{node.lineno}: from {module} import "
                            f"{alias.name} (server client)"
                        )
            for alias in node.names:
                if any(marker in alias.name for marker in _CHROMA_AUTHZ_MARKERS):
                    violations.append(
                        f"{label}:{node.lineno}: from {module} import "
                        f"{alias.name} (Chroma authz provider)"
                    )

        # ``import chromadb.auth`` / ``import chromadb.auth as ...``
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("chromadb.auth"):
                    violations.append(
                        f"{label}:{node.lineno}: import {alias.name} (Chroma authz stack)"
                    )

        # ``trust_remote_code=True`` anywhere at all.
        if isinstance(node, ast.keyword) and node.arg == _CHROMA_RCE_KEYWORD:
            violations.append(f"{label}:{node.lineno}: {_CHROMA_RCE_KEYWORD}= (remote-code config)")

        # Any reference to Chroma's authn/authz provider stack.
        if isinstance(node, ast.Name | ast.Attribute):
            rendered = node.id if isinstance(node, ast.Name) else node.attr
            if any(marker in rendered for marker in _CHROMA_AUTHZ_MARKERS):
                violations.append(f"{label}:{node.lineno}: {rendered} (Chroma authz provider)")

    return violations


@pytest.mark.security
def test_chromadb_usage_stays_embedded_only() -> None:
    """``src/`` must never reach the Chroma server surface.

    This is the executable half of the pip-audit suppressions documented
    in ``ci.yml``. All four ignored advisories are server-side; the
    moment this project opens an ``HttpClient``, enables
    ``trust_remote_code``, or configures an authorization provider, they
    stop being unreachable and the matching ``--ignore-vuln`` MUST be
    removed in the same change.

    Scoped to ``src/`` deliberately: ``tests/`` constructs a real
    ``PersistentClient`` in many places, and widening the scan would
    force exclusions that hollow it out.
    """
    violations: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        violations.extend(
            _chroma_server_surface_violations(
                path.read_text(encoding="utf-8"),
                str(path.relative_to(_REPO_ROOT)),
            )
        )

    assert not violations, (
        "src/ reaches the ChromaDB *server* attack surface, which the pip-audit "
        "suppressions in .github/workflows/ci.yml assume is unreachable "
        "(CVE-2026-45829/-45830/-45831/-45833 are all server-side). Either revert "
        "the change or remove the matching --ignore-vuln entries in the same "
        "commit:\n  " + "\n  ".join(violations)
    )


@pytest.mark.security
def test_the_chromadb_scan_actually_finds_planted_violations() -> None:
    """Non-vacuity guard for the scan above.

    ``test_chromadb_usage_stays_embedded_only`` passes on a clean tree,
    so on its own it cannot distinguish "no violations" from "scanner is
    broken". Each planted sample below must be caught, and the
    sanctioned embedded usage must NOT be.
    """
    planted = (
        "import chromadb\nclient = chromadb.HttpClient(host='chroma')\n",
        "import chromadb as db\nclient = db.HttpClient(host='chroma')\n",
        "import chromadb.auth as ca\nprovider = ca.SimpleRBACAuthorizationProvider()\n",
        "import chromadb\nclient = chromadb.Client()\n",
        "from chromadb import HttpClient\n",
        "from chromadb import HttpClient as Remote\n",
        "collection.modify(configuration={'trust_remote_code': True})\n"
        "fn(trust_remote_code=True)\n",
        "from chromadb.auth import SimpleRBACAuthorizationProvider\n",
        "from chromadb.auth import SimpleRBACAuthorizationProvider as P\n",
        "import chromadb.auth\n",
        "provider = chromadb.auth.SimpleRBACAuthorizationProvider()\n",
    )
    for sample in planted:
        assert _chroma_server_surface_violations(sample, "<planted>"), (
            f"the ChromaDB server-surface scan missed a planted violation:\n{sample}"
        )

    # The sanctioned embedded client must stay clean — including the
    # docstring mention that a substring grep would false-positive on.
    sanctioned = (
        '"""Opens a chromadb.PersistentClient and an HttpClient-free path."""\n'
        "import chromadb\n"
        "import chromadb as db\n"
        "client = chromadb.PersistentClient(path='/app/data/chroma_db')\n"
        "other = db.PersistentClient(path='/app/data/chroma_db')\n"
    )
    assert not _chroma_server_surface_violations(sanctioned, "<sanctioned>"), (
        "the ChromaDB server-surface scan false-positives on the sanctioned "
        "embedded PersistentClient usage"
    )


@pytest.mark.security
def test_ci_pip_audit_ignore_set_is_exactly_the_reviewed_cves(ci_workflow: str) -> None:
    """Pin the ``--ignore-vuln`` set so any further suppression is a reviewed edit.

    Suppressing a CVE is a security decision with an expiry condition
    (a fixed release ships, or the reachability argument stops holding).
    Appending one quietly is exactly the failure mode this pins shut —
    the same posture as the route-inventory allow-lists.
    """
    # Parsed from the run steps (WI-0.5): a comment naming a CVE neither adds a
    # suppression nor stands in for one the audit dropped.
    found = {
        token
        for command in _workflow_run_commands(ci_workflow)
        for token in _ignored_vulns(command)
    }

    unreviewed = found - _EXPECTED_PIP_AUDIT_IGNORES
    assert not unreviewed, (
        f"ci.yml suppresses CVEs that are not in the reviewed set: {sorted(unreviewed)}. "
        "Adding a --ignore-vuln entry is a deliberate security decision: document why "
        "the advisory is unreachable AND that no fixed release exists, then add it to "
        "_EXPECTED_PIP_AUDIT_IGNORES in the same commit"
    )

    stale = _EXPECTED_PIP_AUDIT_IGNORES - found
    assert not stale, (
        f"ci.yml no longer suppresses {sorted(stale)}, but the locker still expects it. "
        "If a fixed release shipped and the ignore was dropped, drop it from "
        "_EXPECTED_PIP_AUDIT_IGNORES too (and re-audit the rest)"
    )


@pytest.mark.security
@pytest.mark.parametrize("workflow", _WORKFLOW_FILES, ids=lambda path: path.name)
def test_no_workflow_suppresses_an_unreviewed_cve(workflow: Path) -> None:
    # The reviewed set above is pinned against ci.yml; this closes the side door
    # of adding another suppression in any other workflow (e.g. the scheduled
    # lock audit).
    unreviewed = (
        set(_IGNORE_VULN_RE.findall(workflow.read_text(encoding="utf-8")))
        - _EXPECTED_PIP_AUDIT_IGNORES
    )
    assert not unreviewed, (
        f"{workflow.name} suppresses CVEs outside the reviewed set: {sorted(unreviewed)}"
    )


@pytest.mark.security
@pytest.mark.decision("D46")
def test_the_scheduled_audit_suppresses_exactly_the_reviewed_cves() -> None:
    """The weekly lock audit runs ci.yml's command with the same ignore set.

    A reviewed ignore missing there turns the scheduled run red for a reviewed
    advisory; an extra one is caught above. Pinned both ways, as for ci.yml.
    """
    found = {
        token
        for command in _workflow_run_commands(_AUDIT_WORKFLOW.read_text(encoding="utf-8"))
        if f"-r {_API_LOCK_IN_CONTEXT}" in command
        for token in _ignored_vulns(command)
    }
    assert found == _EXPECTED_PIP_AUDIT_IGNORES, (
        f"dependency-audit.yml's API-lock audit ignores {sorted(found)}; "
        f"ci.yml's reviewed set is {sorted(_EXPECTED_PIP_AUDIT_IGNORES)}"
    )


# ---------------------------------------------------------------------------
# orjson lockers (SV-F13)
# ---------------------------------------------------------------------------
#
# The image lock carries orjson 3.13.0 (chromadb and edgartools require it). Four
# advisories against it have no fixed release, so ci.yml suppresses them on two
# preconditions that these lockers make executable: nothing in ``src/`` calls
# orjson, FastAPI's ``ORJSONResponse``, or an edgartools API that decodes JSON
# whose keys a filer chooses (company facts, the full-text search); and the
# suppression holds only for the reviewed version, so the release that fixes
# them forces the re-audit.

_ORJSON_REVIEWED_VERSION = "3.13.0"

# edgartools APIs that decode filer-chosen keys (XBRL concept names in company
# facts) or arbitrary search payloads through orjson.loads.
_ORJSON_UNTRUSTED_EDGAR_NAMES = frozenset(
    {
        "get_facts",
        "get_company_facts",
        "EntityFacts",
        "facts",
        "search_filings",
        "EFTSSearch",
        "resolve_accession",
    }
)
_ORJSON_UNTRUSTED_EDGAR_MODULES = ("edgar.entity.entity_facts", "edgar.search")


def _orjson_exposure_violations(source: str, label: str) -> list[str]:
    """Every use in *source* that would hand orjson input the suppression excludes."""
    violations: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "orjson":
                    violations.append(f"{label}:{node.lineno}: import {alias.name}")
                if alias.name.startswith(_ORJSON_UNTRUSTED_EDGAR_MODULES):
                    violations.append(f"{label}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.split(".")[0] == "orjson" or module.startswith(
                _ORJSON_UNTRUSTED_EDGAR_MODULES
            ):
                violations.append(f"{label}:{node.lineno}: from {module} import ...")
            for alias in node.names:
                if alias.name == "ORJSONResponse" or (
                    module.split(".")[0] == "edgar" and alias.name in _ORJSON_UNTRUSTED_EDGAR_NAMES
                ):
                    violations.append(f"{label}:{node.lineno}: from {module} import {alias.name}")
        elif isinstance(node, ast.Name) and node.id == "ORJSONResponse":
            violations.append(f"{label}:{node.lineno}: ORJSONResponse")
        elif isinstance(node, ast.Attribute) and (
            node.attr == "ORJSONResponse" or node.attr in _ORJSON_UNTRUSTED_EDGAR_NAMES
        ):
            violations.append(f"{label}:{node.lineno}: .{node.attr}")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and (node.value == "orjson" or node.value.startswith(_ORJSON_UNTRUSTED_EDGAR_MODULES))
        ):
            # ``importlib.import_module("orjson")`` and friends.
            violations.append(f"{label}:{node.lineno}: {node.value!r} by name")
    return violations


@pytest.mark.security
@pytest.mark.decision("D46")
def test_src_never_hands_orjson_untrusted_input() -> None:
    """``src/`` stays off every orjson path the SV-F13 suppressions exclude.

    No orjson import (``dumps`` is where two of the four advisories live), no
    ``ORJSONResponse``, and none of edgartools' company-facts or full-text-search
    APIs, whose JSON keys a filer or a query can choose (the key-collision
    advisory). The moment one appears, remove the matching ignores in ci.yml and
    dependency-audit.yml in the same change.
    """
    violations: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        violations.extend(
            _orjson_exposure_violations(
                path.read_text(encoding="utf-8"), str(path.relative_to(_REPO_ROOT))
            )
        )
    assert not violations, (
        "src/ reaches orjson input that the reviewed orjson suppressions in ci.yml "
        "assume is unreachable (SV-F13). Revert the change or remove the four orjson "
        "--ignore-vuln entries in the same commit:\n  " + "\n  ".join(violations)
    )


@pytest.mark.security
@pytest.mark.decision("D46")
def test_the_orjson_scan_actually_finds_planted_violations() -> None:
    planted = (
        "import orjson\n",
        "import orjson as fast\n",
        "from orjson import dumps\n",
        "import importlib\nmod = importlib.import_module('orjson')\n",
        "from fastapi.responses import ORJSONResponse\n",
        "import fastapi.responses\nr = fastapi.responses.ORJSONResponse({})\n",
        "facts = company.get_facts()\n",
        "facts = company.facts\n",
        "from edgar.entity.entity_facts import get_company_facts\n",
        "from edgar import EntityFacts\n",
        "import edgar.search\n",
        "from edgar import search_filings\n",
        "import edgar\nhits = edgar.search_filings('revenue')\n",
    )
    for sample in planted:
        assert _orjson_exposure_violations(sample, "<planted>"), (
            f"the orjson exposure scan missed a planted violation:\n{sample}"
        )
    sanctioned = (
        '"""rather than inventing facts."""\n'
        "import json\n"
        "from edgar import Company\n"
        "filings = Company('AAPL').get_filings(form='10-K')\n"
        "html = filings[0].html()\n"
        "payload = json.loads('{}')\n"
    )
    assert not _orjson_exposure_violations(sanctioned, "<sanctioned>"), (
        "the orjson exposure scan false-positives on the product's edgartools usage"
    )


@pytest.mark.security
@pytest.mark.decision("D46")
def test_orjson_ignores_hold_only_for_the_reviewed_version(ci_workflow: str) -> None:
    """The orjson suppressions expire with orjson 3.13.0.

    When the lock refresh moves orjson (a fixed release, or a new one with new
    flaws), this goes red until the four ignores are re-audited: dropped if the
    release fixes them, or reviewed again for the new version.
    """
    found = {
        token
        for command in _workflow_run_commands(ci_workflow)
        for token in _ignored_vulns(command)
    }
    if not found & _ORJSON_PIP_AUDIT_IGNORES:
        return
    pinned = _lock_pins(_API_LOCK.read_text(encoding="utf-8")).get("orjson")
    assert pinned == _ORJSON_REVIEWED_VERSION, (
        f"the image lock pins orjson {pinned}, but ci.yml's orjson suppressions were "
        f"reviewed for {_ORJSON_REVIEWED_VERSION} only (SV-F13). Re-audit: drop the four "
        "ignores if this release fixes them, or review them again for this version"
    )


@pytest.mark.security
@pytest.mark.decision("D46")
def test_ci_workflow_audits_the_api_image_lock(ci_workflow: str) -> None:
    """Every lock is CVE-audited on every change (F26).

    They are what the image and CI install, build backends included (D46). The audit
    is also the compensating control for pinning: a pin with a new advisory turns CI
    red instead of shipping quietly.
    """
    steps = yaml.safe_load(ci_workflow)["jobs"]["dependency-scan"]["steps"]
    audits = [str(s["run"]) for s in steps if "pip_audit" in str(s.get("run", ""))]
    by_lock = {
        lock: [a for a in audits if re.search(rf"-r {re.escape(lock)}(\s|$)", a)]
        for lock in (
            _API_LOCK_IN_CONTEXT,
            "deploy/requirements-dev.txt",
            _BUILD_LOCK_IN_CONTEXT,
            _SDIST_LOCK_IN_CONTEXT,
        )
    }
    assert len(audits) == 3 and all(len(found) == 1 for found in by_lock.values()), by_lock
    assert all("--disable-pip" in command for command in audits), (
        "a lock audit must be a pure pinned-version lookup (--disable-pip)"
    )
    (image,) = by_lock[_API_LOCK_IN_CONTEXT]
    (dev,) = by_lock["deploy/requirements-dev.txt"]
    assert _ignored_vulns(image) == _EXPECTED_PIP_AUDIT_IGNORES, (
        "the lock audit must carry exactly the reviewed chromadb ignore set"
    )
    assert not _ignored_vulns(dev)
    (build,) = by_lock[_BUILD_LOCK_IN_CONTEXT]
    assert by_lock[_SDIST_LOCK_IN_CONTEXT] == [build] and not _ignored_vulns(build)
