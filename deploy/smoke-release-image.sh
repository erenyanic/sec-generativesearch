#!/usr/bin/env bash
# ===========================================================================
# smoke-release-image.sh — release-image security smoke (Phase 19.2, item 6)
# ===========================================================================
# Four assertions that a static/test-suite pass structurally cannot make,
# because each one depends on the *built image* rather than the source tree:
#
#   1. Stored key at rest     — a provider key stored with the image's own
#                               `sec-rag provider set` is ciphertext in
#                               PostgreSQL, resolves again, and is in no
#                               database dump and no log, in any form.
#   2. Boot refusal           — without the column master key the API exits
#                               before uvicorn serves, naming the setting.
#   3. Personal accounts only — the first admin, made with the image's own
#                               `sec-rag account first-admin`, signs in and
#                               reads the API's schema; nobody else does, the
#                               shared keys of earlier versions included.
#                               /docs, /redoc and /openapi.json are 404 (in
#                               the unified error envelope) for everybody.
#   4. 429 header set         — a rate-limited response still carries the
#                               full SecurityHeadersMiddleware header set
#                               plus Retry-After (SecurityHeaders sits
#                               OUTSIDE RateLimit in the middleware stack).
#
# The API needs PostgreSQL, so the script runs a throwaway server: the image
# docker-compose.yml pins, the shipped role script and secrets script, and the
# schema from the image's own `sec-rag migrate`.
#
# The image is NOT built here — build it first, then point the script at it:
#
#   docker build -f deploy/Dockerfile.api -t sec-gs-api:smoke .
#   deploy/smoke-release-image.sh sec-gs-api:smoke
#
# Requires: a container engine (docker or podman), curl and openssl.
# Everything the script needs *inside* a container is in the two images.
#
# Exit code is 0 only when all four probes pass.
# ===========================================================================
set -euo pipefail

IMAGE="${1:-${SMOKE_IMAGE:-sec-gs-api:smoke}}"
PORT="${SMOKE_PORT:-18000}"
BASE_URL="http://127.0.0.1:${PORT}"
PREFIX="sec-gs-smoke-$$"
DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The server image comes from the Compose file, so the two never differ.
POSTGRES_IMAGE="$(sed -n 's/^ *image: &postgres_image //p' "${DEPLOY_DIR}/docker-compose.yml")"
: "${POSTGRES_IMAGE:?docker-compose.yml names no postgres image}"

# Container engine: honour $CONTAINER_ENGINE, else prefer a reachable docker
# daemon, else podman.  Both drive the identical OCI image.
ENGINE="${CONTAINER_ENGINE:-}"
if [ -z "${ENGINE}" ]; then
    if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
        ENGINE=docker
    elif command -v podman >/dev/null 2>&1; then
        ENGINE=podman
    else
        echo "FATAL: no usable container engine (docker daemon down, podman absent)." >&2
        exit 2
    fi
fi

# Ephemeral secrets, generated per run — never literals in this file, and
# never reused across runs.  The database passwords, the pepper and the column
# master key come from the shipped script; probe 1 asserts that the master key
# and the stored provider key reach no log.
WORK_DIR="$(mktemp -d)"
SECRETS_DIR="${WORK_DIR}/secrets"
"${DEPLOY_DIR}/create-secrets.sh" "${SECRETS_DIR}" >/dev/null
MASTER_KEY="$(cat "${SECRETS_DIR}/db_column_master_key")"
PROVIDER_KEY="sk-smoke-$(openssl rand -hex 24)"
# What the shared keys looked like, to show that they open nothing.
OLD_KEY="$(openssl rand -hex 24)"

PASSES=0
FAILURES=0

# --------------------------------------------------------------------------
# Reporting helpers
# --------------------------------------------------------------------------
banner() { printf '\n=== %s ===\n' "$1"; }
pass()   { PASSES=$((PASSES + 1)); printf '  PASS  %s\n' "$1"; }
fail()   { FAILURES=$((FAILURES + 1)); printf '  FAIL  %s\n' "$1"; }

# check <description> <actual> <expected>
check() {
    if [ "$2" = "$3" ]; then
        pass "$1 (= $3)"
    else
        fail "$1 (expected '$3', got '$2')"
    fi
}

# check_contains <description> <haystack> <needle>
check_contains() {
    case "$2" in
        *"$3"*) pass "$1" ;;
        *)      fail "$1 (missing '$3')" ;;
    esac
}

# check_absent <description> <haystack> <needle>
check_absent() {
    case "$2" in
        *"$3"*) fail "$1 (found '$3')" ;;
        *)      pass "$1" ;;
    esac
}

# --------------------------------------------------------------------------
# Container helpers
# --------------------------------------------------------------------------
# Every container runs with --rm, so stopping it also removes it and its
# anonymous volumes; its output goes to a file that outlives it.
CONTAINER_LOG=""

cleanup() {
    local name
    for name in stored refuse accounts rate migrate postgres; do
        "${ENGINE}" stop "${PREFIX}-${name}" >/dev/null 2>&1 || true
    done
    wait
    "${ENGINE}" network rm "${PREFIX}" >/dev/null 2>&1 || true
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

# secret <file name> — the mount that puts one secret file at /run/secrets.
secret() { printf '%s:/run/secrets/%s:ro,z' "${SECRETS_DIR}/$1" "$1"; }

# start_api <name> [extra engine args...] — the image under test as the Compose
# stack runs it: the app role, on the script's own PostgreSQL.  The column
# master key is the caller's to add (with_master_key), so probe 2 can leave it out.
start_api() {
    local name="$1"; shift
    CONTAINER_LOG="${WORK_DIR}/${name}.log"
    "${ENGINE}" run --rm --name "${PREFIX}-${name}" --network "${PREFIX}" \
        -p "127.0.0.1:${PORT}:8000" \
        -v "$(secret db_app_password)" \
        -e DB_HOST="${PREFIX}-postgres" \
        -e DB_PASSWORD_FILE=/run/secrets/db_app_password \
        "$@" "${IMAGE}" >"${CONTAINER_LOG}" 2>&1 &
    API_PID=$!
}
with_master_key=(
    -v "$(secret db_column_master_key)"
    -e DB_COLUMN_MASTER_KEY_FILE=/run/secrets/db_column_master_key
)

with_pepper=(
    -v "$(secret api_auth_pepper)"
    -e API_AUTH_PEPPER_FILE=/run/secrets/api_auth_pepper
)

# stop_api <name> — stop it and wait until it is gone, so the port is free.
stop_api() {
    "${ENGINE}" stop "${PREFIX}-$1" >/dev/null 2>&1 || true
    wait "${API_PID}" 2>/dev/null || true
}

# wait_for_health — poll the unauthenticated /api/health until it answers 200,
# the container exits, or the budget runs out.
wait_for_health() {
    local attempt=0
    while [ "${attempt}" -lt 120 ]; do
        if [ "$(curl -s -o /dev/null -w '%{http_code}' "${BASE_URL}/api/health" || true)" = "200" ]; then
            return 0
        fi
        if ! kill -0 "${API_PID}" 2>/dev/null; then
            echo "FATAL: the API exited before becoming healthy. Logs:" >&2
            cat "${CONTAINER_LOG}" >&2
            return 1
        fi
        attempt=$((attempt + 1))
        sleep 0.5
    done
    echo "FATAL: the API never became healthy within 60s. Logs:" >&2
    cat "${CONTAINER_LOG}" >&2
    return 1
}

# in_postgres <command...> — run it in the server's container as its own user.
in_postgres() { "${ENGINE}" exec -u postgres "${PREFIX}-postgres" "$@"; }

# status_of <path> [extra curl args...]
status_of() {
    local path="$1"; shift
    curl -s -o /dev/null -w '%{http_code}' "$@" "${BASE_URL}${path}"
}

printf 'Release-image security smoke\n'
printf '  image  : %s\n' "${IMAGE}"
printf '  engine : %s (%s)\n' "${ENGINE}" "$("${ENGINE}" --version 2>/dev/null | head -1)"
printf '  port   : %s\n' "${PORT}"

if ! "${ENGINE}" image inspect "${IMAGE}" >/dev/null 2>&1; then
    echo "FATAL: image '${IMAGE}' not found. Build it first:" >&2
    echo "  ${ENGINE} build -f deploy/Dockerfile.api -t ${IMAGE} ." >&2
    exit 2
fi

# ==========================================================================
# PostgreSQL, the roles and the schema, as the Compose stack sets them up
# ==========================================================================
banner "0. Throwaway PostgreSQL, roles and schema"

"${ENGINE}" network create "${PREFIX}" >/dev/null
"${ENGINE}" run --rm --name "${PREFIX}-postgres" --network "${PREFIX}" \
    -v "$(secret db_owner_password)" \
    -v "$(secret db_app_password)" \
    -v "$(secret db_maintenance_password)" \
    -e POSTGRES_DB=sec_gs \
    -e POSTGRES_PASSWORD_FILE=/proc/sys/kernel/random/uuid \
    -e POSTGRES_INITDB_ARGS="--auth-local=peer --auth-host=scram-sha-256" \
    "${POSTGRES_IMAGE}" >"${WORK_DIR}/postgres.log" 2>&1 &
POSTGRES_PID=$!

# Over TCP: while it initialises, the server listens on its local socket only.
attempt=0
until in_postgres pg_isready -q -h 127.0.0.1 -d sec_gs >/dev/null 2>&1; do
    attempt=$((attempt + 1))
    # The client also ends when the image cannot be pulled or started.
    if [ "${attempt}" -ge 240 ] || ! kill -0 "${POSTGRES_PID}" 2>/dev/null; then
        echo "FATAL: PostgreSQL did not become ready. Logs:" >&2
        cat "${WORK_DIR}/postgres.log" >&2
        exit 1
    fi
    sleep 0.5
done

# Copied, not mounted: a mount would need the checkout relabelled on SELinux.
"${ENGINE}" cp "${DEPLOY_DIR}/postgres" "${PREFIX}-postgres:/opt/postgres"
in_postgres /opt/postgres/apply-roles.sh
"${ENGINE}" run --rm --name "${PREFIX}-migrate" --network "${PREFIX}" \
    --user appuser --entrypoint sec-rag \
    -v "$(secret db_owner_password)" \
    -e DB_HOST="${PREFIX}-postgres" \
    -e DB_ROLE=sec_gs_owner \
    -e DB_PASSWORD_FILE=/run/secrets/db_owner_password \
    "${IMAGE}" migrate
pass "roles applied and schema migrated from the image"

# ==========================================================================
# Probe 1 — a stored provider key is ciphertext
# ==========================================================================
banner "1. Stored provider key at rest"

start_api stored "${with_master_key[@]}" -e DB_PERSIST_PROVIDER_CREDENTIALS=true
wait_for_health

# --no-validate: the command would otherwise send the key to the provider.
if SET_OUTPUT="$(printf '%s\n' "${PROVIDER_KEY}" \
    | "${ENGINE}" exec -i -u appuser "${PREFIX}-stored" \
        sec-rag provider set openai --no-validate 2>&1)"; then
    pass "sec-rag provider set stores a key"
else
    fail "sec-rag provider set stores a key (${SET_OUTPUT})"
fi
check_absent "the command never echoes the key" "${SET_OUTPUT}" "${PROVIDER_KEY}"

# (a) The column: one value, in the envelope format (format 1, key version 1),
#     so the absence checks below are never about an empty table.
STORED="$(in_postgres psql -X -At -d sec_gs -c \
    "SELECT encode(api_key, 'hex') FROM provider_credentials WHERE provider = 'openai'")"
case "${STORED}" in
    0100000001*) pass "the column holds an encrypted value (format 1, data key 1)" ;;
    *)           fail "the column holds an encrypted value (got ${#STORED} characters)" ;;
esac

# (b) A dump of the whole database, as a thief or a backup has it: neither key,
#     as text or as pg_dump's hex of a bytea.
PROVIDER_KEY_HEX="$(printf '%s' "${PROVIDER_KEY}" | od -An -v -tx1 | tr -d ' \n')"
MASTER_KEY_HEX="$(printf '%s' "${MASTER_KEY}" | od -An -v -tx1 | tr -d ' \n')"
DUMP="$(in_postgres pg_dump sec_gs)"
check_contains "the dump includes the stored value" "${DUMP}" "${STORED:-<no stored value>}"
check_absent "the dump holds no provider key" "${DUMP}" "${PROVIDER_KEY}"
check_absent "the dump holds no provider key (hex)" "${DUMP}" "${PROVIDER_KEY_HEX}"
check_absent "the dump holds no column master key" "${DUMP}" "${MASTER_KEY}"
check_absent "the dump holds no column master key (hex)" "${DUMP}" "${MASTER_KEY_HEX}"

# (c) The image opens it again: the value is the key, not only unreadable bytes.
OPENED="$("${ENGINE}" exec -i -u appuser "${PREFIX}-stored" python - <<'PY' 2>/dev/null || true
from sec_generative_search.database.column_keys import process_key_ring
from sec_generative_search.database.credentials import EncryptedCredentialStore
from sec_generative_search.database.metadata import MetadataRegistry

registry = MetadataRegistry()
store = EncryptedCredentialStore(registry, key_ring=process_key_ring(registry.pool))
print(store.get("__admin__", "openai"))
PY
)"
if [ "$(printf '%s\n' "${OPENED}" | tail -n 1)" = "${PROVIDER_KEY}" ]; then
    pass "the image decrypts the stored key"
else
    fail "the image decrypts the stored key"
fi

# (d) Neither key in the API's log or the server's.
stop_api stored
LOGS="$(cat "${CONTAINER_LOG}" "${WORK_DIR}/postgres.log")"
check_contains "the API log was captured" "${LOGS}" "API ready"
check_absent "no log holds the provider key" "${LOGS}" "${PROVIDER_KEY}"
check_absent "no log holds the column master key" "${LOGS}" "${MASTER_KEY}"

# ==========================================================================
# Probe 2 — boot refusal without the column master key
# ==========================================================================
banner "2. Boot refusal: no column master key"

# The same boot as probe 1 but for the key.  A container that does not refuse
# would run on, so the wait is bounded.
start_api refuse -e DB_PERSIST_PROVIDER_CREDENTIALS=true
attempt=0
while kill -0 "${API_PID}" 2>/dev/null && [ "${attempt}" -lt 120 ]; do
    attempt=$((attempt + 1))
    sleep 0.5
done
if kill -0 "${API_PID}" 2>/dev/null; then
    fail "container exits — it was still running after 60s"
    stop_api refuse
elif wait "${API_PID}"; then
    fail "container exited 0 — it must refuse to boot"
else
    pass "container exits non-zero"
fi
REFUSE_OUTPUT="$(cat "${CONTAINER_LOG}")"

check_absent "uvicorn never reaches the listening state" \
    "${REFUSE_OUTPUT}" "Uvicorn running on"
# The message must name the setting the operator can act on.
check_contains "refusal names DB_COLUMN_MASTER_KEY_FILE" \
    "${REFUSE_OUTPUT}" "DB_COLUMN_MASTER_KEY_FILE"

# ==========================================================================
# Probe 3 — personal accounts are the only way in
# ==========================================================================
banner "3. Personal accounts only; no docs pages"

# Configured as an earlier version would have been: the settings are gone.
start_api accounts "${with_master_key[@]}" "${with_pepper[@]}" \
    -e API_KEY="${OLD_KEY}" -e API_ADMIN_KEY="${OLD_KEY}"
wait_for_health

SCHEMA=/api/openapi.json
check "GET ${SCHEMA} is 401 for nobody" "$(status_of "${SCHEMA}")" "401"
check "GET ${SCHEMA} is 401 with the shared keys of old" \
    "$(status_of "${SCHEMA}" -H "X-API-Key: ${OLD_KEY}" -H "X-Admin-Key: ${OLD_KEY}")" "401"

# The first admin, as an installer makes one. The link goes to the next step on its
# standard input and is not shown.
LINK="$("${ENGINE}" exec -u appuser "${PREFIX}-accounts" \
    sec-rag account first-admin smoke-admin --url "${BASE_URL}" \
    | grep -Eo 'http://[^[:space:]]+/enrol#token=[^[:space:]]+' || true)"
# The browser's part: the server sees a proof and locked values, never a password, so
# random bytes of the right shape stand in for them. Prints the session cookie.
COOKIE="$(printf '%s' "${LINK#*#token=}" | "${ENGINE}" exec -i -u appuser "${PREFIX}-accounts" \
    python -c '
import base64, json, os, sys, urllib.request

def text(value):
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()

def post(path, body):
    request = urllib.request.Request(
        "http://127.0.0.1:8000/api/auth/" + path,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request)

proof = text(os.urandom(32))
post("enrol", {
    "token": sys.stdin.read(),
    "salt_m": text(os.urandom(16)),
    "auth_proof": proof,
    "ciphertext_vault": text(b"\x01" + os.urandom(60)),
    "locked_data_key": text(b"\x01" + os.urandom(60)),
    "kdf_algo": "pbkdf2-sha256",
    "pbkdf2_iterations": 600000,
})
answer = post("login", {"username": "smoke-admin", "auth_proof": proof})
print(answer.headers["Set-Cookie"].partition(";")[0])
' || true)"
if [ -n "${COOKIE}" ]; then
    pass "the first admin enrols and signs in"
else
    fail "the first admin enrols and signs in"
fi
check "GET ${SCHEMA} is 200 for a signed-in admin" \
    "$(status_of "${SCHEMA}" -H "Cookie: ${COOKIE}")" "200"

for path in /docs /redoc /openapi.json; do
    check "GET ${path} is 404 for nobody" "$(status_of "${path}")" "404"
    check "GET ${path} is 404 for an admin" \
        "$(status_of "${path}" -H "Cookie: ${COOKIE}")" "404"
done

# The 404 must use the unified {error,message,details,hint} envelope, not
# Starlette's raw {"detail": ...} — that is the surface the Starlette
# exception handler exists to cover.
DOCS_BODY="$(curl -s "${BASE_URL}/openapi.json")"
check_contains "404 body uses the unified error envelope" "${DOCS_BODY}" '"error"'
check_absent "404 body does not leak Starlette's raw detail shape" \
    "${DOCS_BODY}" '"detail"'

stop_api accounts
ACCOUNT_LOG="$(cat "${CONTAINER_LOG}")"
check_absent "no log holds the session cookie" "${ACCOUNT_LOG}" "${COOKIE#*=}"
check_absent "no log holds the one-time link" "${ACCOUNT_LOG}" "${LINK#*#token=}"

# ==========================================================================
# Probe 4 — a 429 carries the full security-header set
# ==========================================================================
banner "4. 429 carries the security-header set + Retry-After"

# API_RATE_LIMIT_SESSION=1 makes the breach deterministic in two requests.
# The assertion is header presence on a 429, not the numeric limit, so
# lowering the bucket is faithful to what is under test.
start_api rate "${with_master_key[@]}" -e API_RATE_LIMIT_SESSION=1
wait_for_health

# Signing out works without an account, so it is limited by address and needs
# no session to provoke the 429 (D4).
curl -s -o /dev/null -X DELETE "${BASE_URL}/api/auth/session"
RATE_HEADERS="$(curl -s -D - -o /dev/null -X DELETE "${BASE_URL}/api/auth/session")"
RATE_STATUS="$(printf '%s' "${RATE_HEADERS}" | head -1 | tr -d '\r')"

# The header assertions below are only meaningful ON a 429 — every response
# carries the security-header set, so running them against a 401 would print
# passes for a property they never tested.  Gate the whole loop on the status
# line rather than letting it run past a failed status check.
RATE_HEADERS_LC="$(printf '%s' "${RATE_HEADERS}" | tr '[:upper:]' '[:lower:]')"
case "${RATE_STATUS}" in
    *429*)
        pass "second request is rate-limited (${RATE_STATUS})"
        # Header names are case-insensitive on the wire; folded above.
        for header in \
            "x-content-type-options: nosniff" \
            "x-frame-options: deny" \
            "x-xss-protection: 1; mode=block" \
            "referrer-policy: strict-origin-when-cross-origin" \
            "content-security-policy: default-src 'self'" \
            "permissions-policy: camera=()" \
            "cache-control: no-store" \
            "retry-after:"
        do
            check_contains "429 carries '${header%%:*}'" "${RATE_HEADERS_LC}" "${header}"
        done
        ;;
    *)
        fail "second request is rate-limited (got '${RATE_STATUS}')"
        fail "429 header set NOT evaluated — the response was not a 429"
        ;;
esac

# The 429 body must stay the unified envelope and must not echo what was sent.
RATE_BODY="$(curl -s -X DELETE "${BASE_URL}/api/auth/session" -H "Authorization: Bearer ${OLD_KEY}")"
check_contains "429 body uses the unified error envelope" "${RATE_BODY}" '"rate_limited"'
check_absent "429 body never echoes a credential" "${RATE_BODY}" "${OLD_KEY}"

stop_api rate

# ==========================================================================
# Verdict
# ==========================================================================
banner "Result"
printf '  passed : %d\n  failed : %d\n' "${PASSES}" "${FAILURES}"

if [ "${FAILURES}" -ne 0 ]; then
    echo "SMOKE FAILED — do not push this image." >&2
    exit 1
fi
echo "SMOKE PASSED"
