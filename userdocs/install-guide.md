# Install guide

How to install sec-generativesearch on your own server or in your own private cloud: requirements, the installer, networking, certificates and checking release signatures.

**Status: placeholder.** This document is written as the features it describes are built, and will be complete by the 1.0 release.

## Requirements

### Disk encryption

Encrypt the disk that holds the installation's data before you install. On your own server, use full-disk encryption such as LUKS. In a private cloud, use the provider's managed disk encryption.

The organisation's LLM provider keys are stored encrypted in the database: each key with AES-256-GCM under a data key, and the data keys under a master key kept in a secret file on the same server, never in the database. That protects database dumps, backups and anyone who can reach only the database. It does not protect a disk taken from the server, because the master key is on that disk too, and it does not cover the other tables (the filing registry, the ingest history, and the user accounts apart from each vault, which the browser encrypts): disk encryption covers those cases. The application cannot enforce it, so it is a requirement of the installation.

### The column master key

The master key is the secret file `db_column_master_key` (setting `DB_COLUMN_MASTER_KEY_FILE`): 64 hexadecimal characters. `deploy/create-secrets.sh` makes it with the other secret files and never changes an existing one. Only the API container mounts it.

- The API refuses to start without the file, with a file that is not 64 hexadecimal characters, or with a different master key from the one the stored keys were locked with. It never falls back to storing keys in plaintext.
- Keep a copy of the file somewhere other than your database backups. A backup without it cannot give back the stored provider keys; a backup kept together with it gives them to whoever holds both.
- Do not replace the file on a running installation: the stored keys would no longer open, and the API would refuse to start. Changing the master key is a separate, planned operation.
