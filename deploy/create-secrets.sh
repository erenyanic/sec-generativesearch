#!/usr/bin/env bash
# Create the secret files the Compose stack reads, each with a random value:
#
#   deploy/create-secrets.sh [directory]      (default: deploy/secrets)
#
# An existing file is never changed, so it is safe to run again. Values are never shown.
#
# Compose mounts a file with its host owner and mode, and the containers read it as their
# own unprivileged users. So the files are readable (0444) and the folder is what keeps
# the host's other users out (0700).
set -euo pipefail
umask 077

# Every secret of deploy/docker-compose.yml.
SECRETS=(
    db_encryption_key db_column_master_key api_auth_pepper
    db_owner_password db_app_password db_maintenance_password
)

directory="${1:-$(dirname "${BASH_SOURCE[0]}")/secrets}"
mkdir -p "$directory"
chmod 0700 "$directory"

for name in "${SECRETS[@]}"; do
    file="$directory/$name"
    if [ -s "$file" ]; then
        echo "kept     $name"
        continue
    fi
    if [ -e "$file" ] || [ -L "$file" ]; then
        echo "error: $name exists but is empty or not a file; remove it and run this again" >&2
        exit 1
    fi
    value="$(openssl rand -hex 32)"
    printf '%s\n' "$value" > "$file"
    chmod 0444 "$file"
    echo "created  $name"
done
