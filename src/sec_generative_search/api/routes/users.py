"""Admin-tier user management routes.

Surface:

- ``POST /api/admin/users`` — mint a single-use enrolment token bound
  to a username and a role. Admin shares the token (or the convenience URL) with
  the user out-of-band. **The admin never sees the user password.**
- ``POST /api/admin/users/{user_id}/role`` — promote or demote an account.
- ``DELETE /api/admin/users/{user_id}`` — wipe a user row + their
  vault. Forces fresh enrolment if the same username re-appears.
- ``POST /api/admin/users/{user_id}/unlock`` — clear the lockout state
  early (the soft lock auto-clears after 15 minutes; this is the
  operator-driven early-clear seam).

The last admin can be neither demoted nor deleted: ``409 last_admin`` (D1).

Wire contract:

- An admin account (the route policy table).  Until WI-2.9 both shared keys
  (``admin_route_dependencies``) must validate as well, where they are set.
- Routes refuse with a ``503 user_tier_disabled`` envelope when
  ``app.state.user_store`` is ``None`` (users enrolled, no pepper).
- The enrolment-token response carries the token and an opaque
  ``enrol_url`` only; the route does NOT inject the deployment
  hostname (it cannot know it reliably behind a reverse proxy) — the
  admin SPA builds the absolute URL client-side.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path

from sec_generative_search.api.dependencies import (
    admin_route_dependencies,
    get_edgar_identity_store,
    get_user_store,
    require_user_store,
)
from sec_generative_search.api.errors import database_error, http_error
from sec_generative_search.api.schemas import (
    AdminUserCreateRequest,
    AdminUserCreateResponse,
    AdminUserDeleteResponse,
    AdminUserRoleRequest,
    AdminUserRoleResponse,
    AdminUserUnlockResponse,
)
from sec_generative_search.core.edgar_identity import InMemorySessionEdgarIdentityStore
from sec_generative_search.core.exceptions import (
    AccountExistsError,
    ConfigurationError,
    DatabaseError,
    LastAdminError,
)
from sec_generative_search.database.users import UserStore

__all__ = ["router"]


# ``admin_route_dependencies`` returns ``[verify_api_key, verify_admin_key]``
# — both must hit. Attached at router-level so every route on this
# router carries the same two-tier gate.
router = APIRouter(dependencies=admin_route_dependencies())


def _last_admin() -> HTTPException:
    return http_error(
        status_code=409,
        error="last_admin",
        message="The last admin cannot be demoted or removed.",
        hint="Promote another account to admin first.",
    )


@router.post(
    "/users",
    response_model=AdminUserCreateResponse,
    status_code=201,
    summary="Mint an enrolment token for a fresh username",
)
def create_user(
    body: AdminUserCreateRequest,
    store: UserStore | None = Depends(get_user_store),
) -> AdminUserCreateResponse:
    """Mint a single-use signed enrolment token bound to the username and role.

    The token is HMAC'd under the deployment pepper and expires after
    :data:`~sec_generative_search.core.user_auth.INVITATION_TTL_SECONDS`
    (72 hours).  If the username already corresponds to
    an enrolled user, the route refuses with ``409 username_exists`` —
    the admin must DELETE the existing user first. A second invitation for
    the same username replaces the first one's link.
    """
    user_store = require_user_store(store)
    try:
        link = user_store.invite(body.username, body.role)
    except AccountExistsError:
        raise http_error(
            status_code=409,
            error="username_exists",
            message="A user with this username is already enrolled.",
            hint=("DELETE /api/admin/users/{id} first if the enrolment must be re-issued."),
        ) from None
    except ConfigurationError as exc:
        raise http_error(
            status_code=503,
            error="user_tier_disabled",
            message="Server pepper is not configured.",
        ) from exc
    except DatabaseError as exc:
        raise database_error(exc) from exc

    # ``enrol_url`` carries only the *path* portion; the SPA builds the
    # absolute URL because the API process cannot know the deployment
    # hostname reliably behind a reverse proxy.
    return AdminUserCreateResponse(
        username=link.username,
        role=link.role,
        enrolment_token=link.token,
        expires_at=link.expires_at,
        enrol_url=link.path,
    )


@router.post(
    "/users/{user_id}/role",
    response_model=AdminUserRoleResponse,
    summary="Promote or demote an account",
)
def change_role(
    body: AdminUserRoleRequest,
    user_id: int = Path(..., ge=1),
    store: UserStore | None = Depends(get_user_store),
) -> AdminUserRoleResponse:
    """Set the account's role. Idempotent; refuses to demote the last admin."""
    user_store = require_user_store(store)
    try:
        changed = user_store.set_role(user_id, body.role)
    except LastAdminError:
        raise _last_admin() from None
    except DatabaseError as exc:
        raise database_error(exc) from exc
    if not changed:
        raise http_error(
            status_code=404,
            error="user_not_found",
            message=f"User {user_id} does not exist.",
        )
    return AdminUserRoleResponse(user_id=user_id, role=body.role)


@router.delete(
    "/users/{user_id}",
    response_model=AdminUserDeleteResponse,
    summary="Delete a user row + their encrypted vault",
)
def delete_user(
    user_id: int = Path(..., ge=1),
    store: UserStore | None = Depends(get_user_store),
    edgar_store: InMemorySessionEdgarIdentityStore = Depends(get_edgar_identity_store),
) -> AdminUserDeleteResponse:
    """Hard-delete the user row.

    No undo — the encrypted vault goes with it. The recovery path is a
    fresh enrolment under the same username (which will mint a fresh
    salt + KEK, so the old ciphertext was already unreadable even if
    an attacker had it).
    """
    user_store = require_user_store(store)
    try:
        deleted = user_store.delete_user(user_id)
    except LastAdminError:
        raise _last_admin() from None
    except DatabaseError as exc:
        raise database_error(exc) from exc
    if not deleted:
        raise http_error(
            status_code=404,
            error="user_not_found",
            message=f"User {user_id} does not exist.",
        )
    # The database removed the sessions with the account; their identities go too.
    edgar_store.delete_for_user(user_id)
    return AdminUserDeleteResponse(deleted=True, user_id=user_id)


@router.post(
    "/users/{user_id}/unlock",
    response_model=AdminUserUnlockResponse,
    summary="Clear the lockout state for a user",
)
def unlock_user(
    user_id: int = Path(..., ge=1),
    store: UserStore | None = Depends(get_user_store),
) -> AdminUserUnlockResponse:
    """Clear ``failed_login_count`` + ``locked_until`` for ``user_id``.

    Idempotent — a never-locked user returns ``unlocked=True``
    regardless. A non-existent user returns 404.
    """
    user_store = require_user_store(store)
    if user_store.get_by_id(user_id) is None:
        raise http_error(
            status_code=404,
            error="user_not_found",
            message=f"User {user_id} does not exist.",
        )
    try:
        cleared = user_store.unlock(user_id)
    except DatabaseError as exc:
        raise database_error(exc) from exc
    return AdminUserUnlockResponse(unlocked=cleared, user_id=user_id)
