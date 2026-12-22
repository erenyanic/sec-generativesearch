"""User-supplied provider credential management.

The module sits alongside :mod:`core.security` in the import graph: low
in the layering, dependency-free outside of the standard library plus
``core.security``, ``core.logging``, ``core.exceptions``, and the
provider registry.  No reach into ``database`` or ``providers``
internals other than the registry's class-level look-up.

Three concerns live here:

1. **The ``CredentialStore`` protocol** — the shape every credential
   backend conforms to (the column-encrypted PostgreSQL table, a future
   remote KMS).  Stores are keyed by an opaque ``key_id``.

2. **The resolver chain** — three composable callables of the
   :data:`~sec_generative_search.providers.factory.ApiKeyResolver`
   shape that ``providers.factory.build_embedder`` /
   ``build_llm_provider`` already consume.  No new abstraction tax;
   the chain is just function composition over the existing seam.

3. **``validate_credential``** — a thin audit-logged wrapper around
    :meth:`ProviderRegistry.validate_key`.  The HTTP route handler is a
    thin adapter around this seam.

Security contracts the rest of the package relies on:

- The raw credential value MUST NOT appear in any log record, exception
  message, ``__repr__``, or persisted row.  Every audit-log call here
  passes the value through :func:`mask_secret`; the encrypted store
  (see :mod:`database.credentials`) writes each value as column
  ciphertext and never echoes the plaintext back from any read API
  except the explicit ``get`` path.
- Resolver chain stops on first hit.  A more-specific resolver
  (a request header) shadows a less-specific one (admin env);
  there is no "merge" semantics.

The ``TaskManager`` zero-key contract: any background task that needs a
provider key carries it as a field populated from the same per-request
resolver chain that the foreground handler used, and the field is
explicitly cleared in the ``finally`` block that runs on completion /
cancellation / error.  The serialised ``task_history`` row written by
:meth:`MetadataRegistry.save_task_history` MUST never carry a key — that
contract is enforced by every write site, not by this module.
"""

from __future__ import annotations

import builtins
from collections.abc import Callable
from typing import Protocol

from sec_generative_search.core.exceptions import ProviderError
from sec_generative_search.core.logging import audit_log, get_logger
from sec_generative_search.core.security import mask_secret

__all__ = [
    "ApiKeyResolver",
    "CredentialStore",
    "chain_resolvers",
    "encrypted_user_resolver",
    "validate_credential",
]


logger = get_logger(__name__)


# Re-declared locally rather than imported from ``providers.factory`` to
# keep the layering clean — ``core`` does not depend on ``providers``.
# The two declarations are validated to be identical by a security test.
ApiKeyResolver = Callable[[str], str | None]


# ---------------------------------------------------------------------------
# CredentialStore protocol
# ---------------------------------------------------------------------------


class CredentialStore(Protocol):
    """The shape every credential backend must satisfy.

    Implementations are free to differ on lifecycle (in-memory + TTL,
    persistent, remote KMS) and on what ``key_id`` represents (a stable
    ``user_id`` for the encrypted store).  The resolver chain treats every store
    identically: it asks for a value and either gets one or moves on.

    Implementations MUST NOT log, return, or otherwise echo the raw
    credential value outside the explicit :meth:`get` path.  Listing
    methods MUST return only the provider names, never the values.
    """

    def get(self, key_id: str, provider: str) -> str | None:
        """Return the stored credential, or ``None`` if absent / evicted."""

    def set(self, key_id: str, provider: str, api_key: str) -> None:
        """Store ``api_key`` for ``(key_id, provider)``, replacing any prior value."""

    def delete(self, key_id: str, provider: str) -> bool:
        """Remove the stored credential.  Returns ``True`` iff one was removed."""

    def list_providers(self, key_id: str) -> builtins.set[str]:
        """Return the provider names for which ``key_id`` has a stored credential."""

    def clear(self, key_id: str) -> int:
        """Remove every credential for ``key_id``.  Returns the count removed."""


# ---------------------------------------------------------------------------
# Resolver chain — composes callables of the ApiKeyResolver shape
# ---------------------------------------------------------------------------


def chain_resolvers(*resolvers: ApiKeyResolver) -> ApiKeyResolver:
    """Combine resolvers into a single first-hit-wins resolver.

    The returned callable iterates the resolvers in order and returns
    the first non-``None`` value.  No merge semantics — a more-specific
    resolver always shadows a less-specific one.  An empty resolver
    list returns ``None`` for every provider, which is the correct
    behaviour for "no credentials configured anywhere".

    The contract matches
    :data:`~sec_generative_search.providers.factory.ApiKeyResolver`
    exactly so the chain plugs straight into ``build_embedder`` /
    ``build_llm_provider`` without any adapter layer.
    """
    resolver_chain = tuple(resolvers)

    def chained(provider: str) -> str | None:
        for resolver in resolver_chain:
            value = resolver(provider)
            if value is not None:
                return value
        return None

    return chained


def encrypted_user_resolver(
    store: CredentialStore,
    user_id: str,
) -> ApiKeyResolver:
    """Adapt the encrypted persistent store to the ``ApiKeyResolver`` shape.

    Audit-log lines name *which* tier the credential came
    from, which matters when reasoning about whether a stored key
    should be rotated.
    """

    def resolver(provider: str) -> str | None:
        value = store.get(user_id, provider)
        if value is not None:
            audit_log(
                "credential_resolved",
                detail=(
                    f"resolver=encrypted_user "
                    f"user_id_tail={mask_secret(user_id)} "
                    f"provider={provider} "
                    f"key_tail={mask_secret(value)}"
                ),
            )
        return value

    return resolver


# ---------------------------------------------------------------------------
# Provider credential validation
# ---------------------------------------------------------------------------


def validate_credential(
    provider: str,
    surface: object,
    api_key: str,
    *,
    model: str | None = None,
) -> bool:
    """Validate ``api_key`` against ``(provider, surface)``.

    Thin audit-logged wrapper around
    :meth:`ProviderRegistry.validate_key`.  The split exists so route
    handlers can call a single canonical validation seam that already
    takes care of audit-log discipline, instead of re-creating the
    masking + logging at every call site.

    The signature accepts ``surface`` as ``object`` to keep this module
    free of an import-time dependency on ``providers.registry`` (which
    pulls in every adapter class via the registry's ``_ENTRIES``).  The
    runtime contract is that ``surface`` is a
    :class:`~sec_generative_search.providers.registry.ProviderSurface`
    member — callers pass it as keyword for clarity.

    Returns ``True`` when the provider accepts the key.  Returns
    ``False`` when the provider explicitly rejects it
    (:class:`ProviderAuthError`).  Every other ``ProviderError``
    propagates intentionally — see ``ProviderRegistry.validate_key``'s
    docstring.

    The raw key NEVER appears in the audit log; only its masked tail.
    """
    # Deferred import — see docstring for the layering rationale.
    from sec_generative_search.providers.registry import (
        ProviderRegistry,
        ProviderSurface,
    )

    if not isinstance(surface, ProviderSurface):
        raise TypeError(f"surface must be a ProviderSurface member; got {type(surface).__name__}.")

    try:
        ok = ProviderRegistry.validate_key(provider, surface, api_key, model=model)
    except ProviderError as exc:
        # Non-auth provider errors (rate limit, timeout, content filter,
        # network) should NOT be reported as a verdict on the key.
        # Audit the attempt and re-raise.
        audit_log(
            "credential_validate_error",
            detail=(
                f"provider={provider} "
                f"surface={surface.value} "
                f"key_tail={mask_secret(api_key)} "
                f"error={type(exc).__name__}"
            ),
        )
        raise

    audit_log(
        "credential_validate",
        detail=(
            f"provider={provider} "
            f"surface={surface.value} "
            f"key_tail={mask_secret(api_key)} "
            f"result={'ok' if ok else 'rejected'}"
        ),
    )
    return ok
