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
