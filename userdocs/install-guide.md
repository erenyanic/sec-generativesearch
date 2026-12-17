# Install guide

How to install sec-generativesearch on your own server or in your own private cloud: requirements, the installer, networking, certificates and checking release signatures.

**Status: placeholder.** This document is written as the features it describes are built, and will be complete by the 1.0 release.

## Requirements

### Disk encryption

Encrypt the disk that holds the installation's data before you install. On your own server, use full-disk encryption such as LUKS. In a private cloud, use the provider's managed disk encryption.

The organisation's LLM provider keys are stored encrypted in the database, under a master key kept in a secret file on the same server. That protects database dumps, backups and anyone who can reach only the database. It does not protect a disk taken from the server, because the master key is on that disk too: disk encryption covers that case. The application cannot enforce it, so it is a requirement of the installation.
