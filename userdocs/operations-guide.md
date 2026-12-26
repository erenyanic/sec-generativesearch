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
