#!/usr/bin/env bash
# The stack the end-to-end test runs against (D34, D129; WI-0.11).
#
#   E2E_DIR=<new dir> E2E_HF_HOME=<hub cache> tests/e2e/stack.sh <command>
#
#   build        build the two images from the shipped Compose files (CPU torch)
#   fetch-model  download the pinned model into E2E_HF_HOME, with the token in the
#                file HF_TOKEN_FILE, which is deleted (tests/ci_embedder.py, run in the
#                API image on its locked huggingface_hub)
#   up           write throwaway secrets and a certificate, start, wait for health
#   test         create the first admin with the server command, then run Playwright in
#                its digest-pinned image against the stack; once per `up`, because the
#                command refuses once an admin exists
#   logs, down   show the logs; stop the stack and delete its volume
#
# Nothing here reaches a hosted LLM, and no page the test opens calls one.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# The browser comes with this image. Its version equals @playwright/test's in
# frontend/package.json: change the tag, the digest and the package together.
PLAYWRIGHT_IMAGE="mcr.microsoft.com/playwright:v1.65.2-noble@sha256:d25b33f3d4d72b7cdc149823ebe8ced8df5d9cd2ceb543cfc92e1bfac071d2e5"

: "${E2E_DIR:?a directory for the throwaway secrets}"
: "${E2E_HF_HOME:?a directory for the Hugging Face cache}"
export E2E_DIR E2E_HF_HOME
E2E_USERNAME="e2e-admin"

compose() {
    docker compose \
        -f "${REPO}/deploy/docker-compose.yml" \
        -f "${REPO}/deploy/docker-compose.cpu.yml" \
        -f "${REPO}/tests/e2e/docker-compose.e2e.yml" \
        "$@"
}

write_secrets() {
    mkdir -p "${E2E_DIR}/certs"
    # The shipped script, so every run checks it. Random values that live for one run.
    "${REPO}/deploy/create-secrets.sh" "${E2E_DIR}"
    openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 2 \
        -subj "/CN=localhost" -addext "subjectAltName=DNS:localhost" \
        -keyout "${E2E_DIR}/certs/privkey.pem" -out "${E2E_DIR}/certs/fullchain.pem" \
        2>/dev/null
}

case "${1:-}" in
    build)
        compose build api frontend
        ;;
    fetch-model)
        : "${HF_TOKEN_FILE:?the file holding the Hugging Face token}"
        mkdir -p "${E2E_HF_HOME}"
        # The token's directory is mounted, not the file, so the helper can delete it.
        docker run --rm --entrypoint python \
            -e HF_HOME=/hf -e HF_TOKEN_FILE="/token/$(basename "${HF_TOKEN_FILE}")" \
            -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e HF_HUB_DISABLE_TELEMETRY=1 \
            -v "${E2E_HF_HOME}:/hf" -v "$(dirname "${HF_TOKEN_FILE}"):/token" \
            -v "${REPO}/tests/ci_embedder.py:/ci_embedder.py:ro" \
            sec-gs-api:e2e /ci_embedder.py fetch
        ;;
    up)
        write_secrets
        compose up --detach --no-build --wait --wait-timeout 300
        ;;
    test)
        E2E_BASE_URL="https://localhost:${E2E_HTTPS_PORT:-8443}"
        # The command an installer runs (userdocs/install-guide.md). It prints a one-time
        # link, which goes to the test in its environment and is not shown.
        output="$(compose exec -T api sec-rag account first-admin "${E2E_USERNAME}" \
            --url "${E2E_BASE_URL}")"
        E2E_ENROL_URL="$(grep -Eo 'https://[^[:space:]]+/enrol#token=[^[:space:]]+' <<<"${output}")"
        export E2E_BASE_URL E2E_ENROL_URL E2E_USERNAME
        docker run --rm --network host --ipc host --user "$(id -u):$(id -g)" \
            -e HOME=/tmp -e CI="${CI:-}" \
            -e E2E_BASE_URL -e E2E_ENROL_URL -e E2E_USERNAME \
            -v "${REPO}/frontend:/frontend" -w /frontend \
            "${PLAYWRIGHT_IMAGE}" node_modules/.bin/playwright test
        ;;
    logs)
        compose logs --no-color
        ;;
    down)
        compose down --volumes
        ;;
    *)
        echo "usage: tests/e2e/stack.sh build|fetch-model|up|test|logs|down" >&2
        exit 2
        ;;
esac
