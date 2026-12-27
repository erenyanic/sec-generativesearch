# Operations guide

How to run an installation day to day: what to do when something fails, backup and restore, upgrades, keys, notices, retention and offboarding.

**Status: placeholder.** This document is written as the features it describes are built, and will be complete by the 1.0 release.

## Rate limits

Every account has its own limits, admins too, so one person cannot use up another's. Whoever goes over one sees a message asking them to slow down, with the seconds to wait. Nothing needs to be reset.

| What | Per minute | Setting |
| --- | --- | --- |
| Questions to the LLM | 60 | `API_RATE_LIMIT_RAG` |
| Searches | 60 | `API_RATE_LIMIT_SEARCH` |
| Ingest requests | 10 | `API_RATE_LIMIT_INGEST` |
| Deletions and other changes by an admin | 30 | `API_RATE_LIMIT_DELETE` |
| Checks of a provider key | 10 | `API_RATE_LIMIT_VALIDATE` |
| Sign-out, password and EDGAR identity | 20 | `API_RATE_LIMIT_SESSION` |
| Everything else | 120 | `API_RATE_LIMIT_GENERAL` |
| Failed sign-ins with one username | 3 | `API_RATE_LIMIT_LOGIN_PER_USERNAME` |
| Failed sign-ins from one network address | 20 | `API_RATE_LIMIT_LOGIN` |

`0` switches a limit off; a change takes effect when the API restarts. A sign-in that works is never counted. Before somebody has signed in, their network address is counted instead of the account.

The counts survive a restart. After a crash of the database server they start again from zero, which harms nothing. The lock after 10 failed sign-ins is kept separately and survives a crash; see "When an account is locked out" in the install guide.

## The login pepper

The pepper is the secret file `api_auth_pepper` (setting `API_AUTH_PEPPER_FILE`). Every password check mixes it in, so the stored password hashes are of no use without it. Together with the column master key (install guide), it keeps whoever has only a copy of the database from trying out passwords. Both files are on the server: whoever takes them along with the database can try passwords, slowly, and a long password is the protection there. `deploy/create-secrets.sh` makes it. Without it nobody can sign in: keep a copy somewhere other than your database backups.

Replace it if somebody may have seen it. Nobody loses their password or vault:

1. Add a second line with a new pepper to the file. Leave the first line as it is.

   ```bash
   chmod u+w deploy/secrets/api_auth_pepper
   printf '2:%s\n' "$(openssl rand -hex 32)" >> deploy/secrets/api_auth_pepper
   chmod a-w deploy/secrets/api_auth_pepper
   ```

2. Restart the API, then nginx: `docker compose -f deploy/docker-compose.yml restart api`, and the same with `nginx`.
3. Each account moves to the new pepper the next time its owner signs in with their password. People who stay signed in do not move until then; "Sign out everywhere" and a new sign-in moves an account at once.
4. At each start the API log says how many accounts still use an older pepper. When it says that no account uses version 1 any more, delete the first line and restart both again. If you delete it earlier, the remaining accounts can no longer sign in with their password, and the log says how many they are. Put the line back, or let each of them set a new password with `sec-rag account recover`, which empties their vault.

The next time, use `3:` and so on. The line with the highest number is the one in use; a line without a number counts as 1. The API refuses to start if two lines have the same number.

Invitations and recovery links that are still open stop working when a new pepper comes into use. Make new ones.

## Access tokens for machines

A program that calls the installation, such as a monitoring server, has no account. It uses an access token that an admin makes for it.

- A token has a name and exactly one permission. The only permission so far is `metrics:read`, which reads the metrics.
- It opens nothing else and cannot sign in to the web interface.
- It has its own rate limit, like an account ("Everything else" in the table above). Requests over the limit are refused until the time in the answer has passed.

An admin manages tokens through the API; there is no page for it yet.

| Request | What it does |
| --- | --- |
| `POST /api/admin/tokens` | Makes a token from `{"name": "prometheus", "permission": "metrics:read"}`. Add `"expires_in_days": 90` to make it expire. |
| `GET /api/admin/tokens` | Lists every token: who made it, when it was last used (to the minute), when it expires and whether it is revoked. |
| `DELETE /api/admin/tokens/<id>` | Revokes a token. It is refused from its next request on. This cannot be undone. |

The answer to the first request holds the token, which starts with `secgs_`. **It is shown only this once.** The server keeps a hash of it and cannot show it again. Put it in a file that only the calling program can read, never on a command line or in a shared configuration file. "Monitoring" shows how Prometheus reads it.

To replace a token, make a second one with another name, change the file, check that the new token shows a last use, and revoke the old one.

A token belongs to the installation, not to the admin who made it. It keeps working when that person's account is deleted. When an admin leaves, replace the tokens they may have seen.
