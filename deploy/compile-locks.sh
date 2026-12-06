#!/usr/bin/env bash
# Compile the hash-pinned dependency locks (D46). Run from anywhere:
#
#   deploy/compile-locks.sh            keep the current pins, apply input changes
#   deploy/compile-locks.sh --upgrade  move every pin to its current release
#
# requirements.txt      the API image's lock. CI and development install it too.
# requirements-dev.txt  test and lint tools, constrained to the image lock's pins.
# requirements-build.txt   the wheel's build backend (hatchling), for the image's
#                          project stage; constrained to the image lock's pins.
# requirements-sdist.txt   the build backend of the image lock's source-only
#                          package (setuptools for pysqlcipher3, until WI-1.5).
#
# The image builds with --no-build-isolation, so pip never fetches an unhashed
# build dependency; its own pip comes with the base image, pinned by digest.
#
# torch is left out on purpose: its wheel index differs per variant, so it is
# pinned by exact version in Dockerfile.api and ci.yml instead.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_version=3.12.16
platform=x86_64-manylinux_2_36

uv pip compile pyproject.toml \
    --extra encryption --extra metrics --extra local-embeddings \
    --python-version "$python_version" --python-platform "$platform" \
    --torch-backend cpu --no-emit-package torch \
    --generate-hashes --output-file deploy/requirements.txt "$@" >/dev/null

uv pip compile deploy/requirements-dev.in \
    --constraint deploy/requirements.txt \
    --python-version "$python_version" --python-platform "$platform" \
    --generate-hashes --output-file deploy/requirements-dev.txt "$@" >/dev/null

for lock in build sdist; do
    uv pip compile "deploy/requirements-$lock.in" \
        --constraint deploy/requirements.txt \
        --python-version "$python_version" --python-platform "$platform" \
        --generate-hashes --output-file "deploy/requirements-$lock.txt" "$@" >/dev/null
done
