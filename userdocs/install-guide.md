# Install guide

How to install sec-generativesearch on your own server or in your own private cloud: requirements, the installer, networking, certificates and checking release signatures.

**Status: placeholder.** This document is written as the features it describes are built, and will be complete by the 1.0 release.

## Requirements

### Disk encryption

Encrypt the disk that holds the installation's data before you install. On your own server, use full-disk encryption such as LUKS. In a private cloud, use the provider's managed disk encryption.

The organisation's LLM provider keys, and the copy of each vault's key that its owner's password locks, are stored encrypted in the database: each one with AES-256-GCM under a data key, and the data keys under a master key kept in a secret file on the same server, never in the database. That protects database dumps, backups and anyone who can reach only the database. It does not protect a disk taken from the server, because the master key is on that disk too, and it does not cover the other tables (the filing registry, the ingest history, and the user accounts apart from each vault, which the browser encrypts): disk encryption covers those cases. The application cannot enforce it, so it is a requirement of the installation.

### The column master key

The master key is the secret file `db_column_master_key` (setting `DB_COLUMN_MASTER_KEY_FILE`): 64 hexadecimal characters. `deploy/create-secrets.sh` makes it with the other secret files and never changes an existing one. Only the API container mounts it.

- The API refuses to start without the file, with a file that is not 64 hexadecimal characters, or with a different master key from the one the stored keys were locked with. It never falls back to storing keys in plaintext.
- Keep a copy of the file somewhere other than your database backups. A backup without it cannot give back the stored provider keys; a backup kept together with it gives them to whoever holds both.
- If the file is lost for good, the organisation's provider keys have to be entered again, and nobody can sign in with their password any more: every person needs a new password and starts with an empty vault and without their earlier chats.
- Do not replace the file on a running installation: the stored keys would no longer open, and the API would refuse to start. Changing the master key is a separate, planned operation.

## How the parts are reached

Only nginx is open to your network, on ports 80 and 443. It answers for everything on one address: it sends `/api/` and `/ws/` to the API, and every other address to the server that delivers the pages. The API, the page server and the database publish no port.

- nginx finds the API again by itself after a restart, within about five seconds. Until then an answer can be `502`.
- Failed sign-ins are limited to 20 a minute from one address, so nginx tells the API which address a caller has. It passes on the address it sees and nothing that the caller claims. If you put a load balancer or another proxy in front of nginx, everybody seems to come from that one address and shares its limit. On rootless Podman the same is true without one.

## The first admin

There is no shared key or password for the application. Every person has their own account, with the role admin or user, and nothing opens without one; programs use access tokens (operations guide, "Access tokens for machines"). The first admin is created on the server, once the stack is running:

```bash
docker compose exec api sec-rag account first-admin <username> --url https://<your installation>
```

The command prints a one-time link, valid for 30 minutes. Open it in a browser and choose a password of at least 15 characters; the page refuses well-known passwords and ones made mostly from your username. The server never sees the password.

- Use `docker compose exec`, as shown. The container engine keeps no log of its output, and the application never writes the link to a log. Treat the link as a password until it is used: whoever opens it first becomes the admin.
- The command refuses once an admin exists. Running it again before the link is used replaces the earlier link.
- A username is written in lower case, whatever you type, and an e-mail address works as one. The application never sends mail to it and does not check that it exists.
- An invitation for another person is valid for 72 hours. It carries its role, which the recipient cannot change. An admin can promote and demote accounts. The last admin can be neither demoted nor deleted.

### When an account is locked out

After 10 failed sign-ins within 15 minutes an account is locked for 15 minutes, an admin's too. It opens again by itself. To open it at once, an admin can unlock it on the Admin page, or you can run this on the server:

```bash
docker compose exec api sec-rag account unlock <username>
```

Nothing else changes: the password, the vault and the role stay as they are.

If someone has forgotten their password, an admin can make a reset link on the Admin page ("People and their accounts" in the operations guide). For the only admin, run this instead:

```bash
docker compose exec api sec-rag account recover <username> --url https://<your installation>
```

It unlocks that one account and prints a one-time link, valid for 30 minutes, to set a new password. The role stays the same. Using the link empties the account's vault, which holds the person's own provider keys and EDGAR identity: only the old password could open it. Their stored chats are locked with the old password too; they are kept for 30 days in case the person remembers it, and then deleted. It refuses a disabled account.
