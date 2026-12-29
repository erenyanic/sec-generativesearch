// The accounts: invite, change a role, unlock, reset a password, disable, delete.
//
// One's own row has no buttons, so nobody locks themselves out by a slip; another
// admin can still do it. A link is shown once and kept in this section's state only.

import {
  useCallback,
  useEffect,
  useId,
  useState,
  type FormEvent,
  type JSX,
  type ReactNode,
} from "react";

import { ConfirmDialog } from "@/components/confirm-dialog";
import { OneTimeSecret } from "@/components/one-time-secret";
import { Skeleton } from "@/components/skeleton";
import {
  changeUserRole,
  createUserEnrolment,
  deleteUserEnrolment,
  issueResetLink,
  listUsers,
  setUserDisabled,
  unlockUserEnrolment,
} from "@/lib/api";
import type {
  AccountRole,
  AdminUserCreateResponse,
  AdminUserSchema,
} from "@/lib/api-types";
import { describeError } from "@/lib/describe-error";
import { currentSession } from "@/lib/user-vault";

const BUTTON =
  "rounded border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50";

type Question = "disable" | "delete" | "reset";

/** What each dialog says, and what "yes" does. */
const QUESTIONS: Record<
  Question,
  { title: (name: string) => string; confirm: string; text: ReactNode }
> = {
  disable: {
    title: (name) => `Disable ${name}?`,
    confirm: "Disable",
    text: (
      <p>
        They are signed out everywhere at once and cannot sign in, and the
        ingests they started are cancelled. Their account, provider keys and
        chats stay. You can enable the account again.
      </p>
    ),
  },
  delete: {
    title: (name) => `Delete ${name} for good?`,
    confirm: "Delete for good",
    text: (
      <>
        <p>
          They are signed out everywhere, and the ingests they started are
          cancelled. Their provider keys, their chats and every copy of the key
          that opens them are deleted. Filings they added stay.
        </p>
        <p className="font-semibold text-slate-900">
          Nobody can undo this. To keep somebody out and keep their data,
          disable the account instead.
        </p>
      </>
    ),
  },
  reset: {
    title: (name) => `Make a password reset link for ${name}?`,
    confirm: "Make the link",
    text: (
      <>
        <p>
          Only for a forgotten password. Nothing changes until the link is used.
          Then their stored provider keys and EDGAR identity are deleted, and
          their chats can only be read again with the old password, within 30
          days.
        </p>
        <p>
          Give the link to nobody else: whoever opens it first sets the
          password.
        </p>
      </>
    ),
  },
};

function when(value: string | null): string {
  return value === null ? "never" : new Date(value).toLocaleString();
}

function stateOf(user: AdminUserSchema): string {
  if (user.disabled_at !== null) {
    return `Disabled since ${when(user.disabled_at)}`;
  }
  return user.locked_until !== null
    ? `Locked until ${when(user.locked_until)}`
    : "Active";
}

export function People(): JSX.Element {
  const [users, setUsers] = useState<AdminUserSchema[] | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [asking, setAsking] = useState<{
    question: Question;
    user: AdminUserSchema;
  } | null>(null);
  const [busy, setBusy] = useState(false);
  const [link, setLink] = useState<AdminUserCreateResponse | null>(null);
  const me = currentSession()?.userId;

  const load = useCallback(async (): Promise<void> => {
    try {
      setUsers((await listUsers()).users);
    } catch (exc) {
      setProblem(`The accounts could not be listed. ${describeError(exc)}`);
    }
  }, []);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- state is set after the request
    void load();
  }, [load]);

  /** Do something, say what went wrong, and show the list as it is now. */
  const run = async (action: () => Promise<unknown>): Promise<boolean> => {
    setBusy(true);
    setProblem(null);
    try {
      await action();
      return true;
    } catch (exc) {
      setProblem(describeError(exc));
      return false;
    } finally {
      await load();
      setBusy(false);
    }
  };

  const confirmed = async (): Promise<void> => {
    if (asking === null) {
      return;
    }
    const { question, user } = asking;
    await run(async () => {
      if (question === "reset") {
        setLink(await issueResetLink(user.id));
      } else if (question === "disable") {
        await setUserDisabled(user.id, true);
      } else {
        await deleteUserEnrolment(user.id);
      }
    });
    setAsking(null);
  };

  return (
    <section
      aria-label="People"
      className="space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow"
    >
      <h2 className="text-lg font-semibold tracking-tight">People</h2>
      <InviteForm
        busy={busy}
        onInvite={(username, role) =>
          run(async () => {
            setLink(await createUserEnrolment({ username, role }));
          })
        }
      />
      {link !== null ? (
        <OneTimeSecret
          key={link.enrolment_token}
          label={`One-time link for ${link.username}`}
          value={`${window.location.origin}${link.enrol_url}`}
          onDone={() => {
            setLink(null);
          }}
        >
          <p>
            Send this link to <strong>{link.username}</strong> yourself. It works
            once, until {new Date(link.expires_at * 1000).toLocaleString()}, and
            cannot be shown again. A new link for the same person replaces it.
          </p>
        </OneTimeSecret>
      ) : null}
      {problem !== null ? (
        <p role="alert" className="text-sm text-red-700">
          {problem}
        </p>
      ) : null}
      {users === null ? (
        problem === null ? (
          <Skeleton rows={3} label="Loading the accounts…" />
        ) : null
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-xs uppercase tracking-wide text-slate-500">
              <tr>
                <th scope="col" className="py-2 pr-4">
                  Username
                </th>
                <th scope="col" className="py-2 pr-4">
                  Role
                </th>
                <th scope="col" className="py-2 pr-4">
                  Last sign-in
                </th>
                <th scope="col" className="py-2 pr-4">
                  State
                </th>
                <th scope="col" className="py-2">
                  Actions
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {users.map((user) => (
                <tr key={user.id}>
                  <th scope="row" className="py-2 pr-4 font-medium">
                    {user.username}
                  </th>
                  <td className="py-2 pr-4">{user.role}</td>
                  <td className="py-2 pr-4">{when(user.last_login)}</td>
                  <td className="py-2 pr-4">{stateOf(user)}</td>
                  <td className="py-2">
                    {user.id === me ? (
                      <span className="text-xs text-slate-500">
                        This is you. Another admin can change your account.
                      </span>
                    ) : (
                      <Actions
                        user={user}
                        busy={busy}
                        onAsk={(question) => {
                          setAsking({ question, user });
                        }}
                        onDo={(action) => {
                          void run(action);
                        }}
                      />
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {asking !== null ? (
        <ConfirmDialog
          title={QUESTIONS[asking.question].title(asking.user.username)}
          confirmLabel={QUESTIONS[asking.question].confirm}
          busy={busy}
          onConfirm={() => {
            void confirmed();
          }}
          onCancel={() => {
            setAsking(null);
          }}
        >
          {QUESTIONS[asking.question].text}
        </ConfirmDialog>
      ) : null}
    </section>
  );
}

function Actions({
  user,
  busy,
  onAsk,
  onDo,
}: {
  user: AdminUserSchema;
  busy: boolean;
  onAsk: (question: Question) => void;
  onDo: (action: () => Promise<unknown>) => void;
}): JSX.Element {
  const button = (label: string, onClick: () => void): JSX.Element => (
    <button
      type="button"
      disabled={busy}
      aria-label={`${label}: ${user.username}`}
      onClick={onClick}
      className={BUTTON}
    >
      {label}
    </button>
  );
  const other: AccountRole = user.role === "admin" ? "user" : "admin";
  return (
    <div className="flex flex-wrap gap-1">
      {button(other === "admin" ? "Make admin" : "Make user", () => {
        onDo(() => changeUserRole(user.id, { role: other }));
      })}
      {user.locked_until !== null
        ? button("Unlock", () => {
            onDo(() => unlockUserEnrolment(user.id));
          })
        : null}
      {user.disabled_at === null ? (
        <>
          {button("Reset link", () => {
            onAsk("reset");
          })}
          {button("Disable", () => {
            onAsk("disable");
          })}
        </>
      ) : (
        button("Enable", () => {
          onDo(() => setUserDisabled(user.id, false));
        })
      )}
      {button("Delete", () => {
        onAsk("delete");
      })}
    </div>
  );
}

function InviteForm({
  busy,
  onInvite,
}: {
  busy: boolean;
  onInvite: (username: string, role: AccountRole) => Promise<boolean>;
}): JSX.Element {
  const [username, setUsername] = useState("");
  const [role, setRole] = useState<AccountRole>("user");
  const id = useId();

  const handleSubmit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (await onInvite(username.trim(), role)) {
      setUsername("");
      setRole("user");
    }
  };

  return (
    <form
      aria-label="Invite somebody"
      onSubmit={(event) => {
        void handleSubmit(event);
      }}
      className="flex flex-wrap items-end gap-3"
    >
      <div className="space-y-1">
        <label
          htmlFor={`${id}-name`}
          className="block text-sm font-medium text-slate-700"
        >
          Username
        </label>
        <input
          id={`${id}-name`}
          type="text"
          value={username}
          onChange={(event) => {
            setUsername(event.target.value);
          }}
          required
          maxLength={64}
          pattern="[A-Za-z0-9][A-Za-z0-9._+@\-]*"
          title="Letters, digits and . _ + @ -, starting with a letter or digit"
          autoComplete="off"
          className="rounded border border-slate-300 px-3 py-1.5 text-sm focus:border-slate-500 focus:outline-none"
        />
      </div>
      <div className="space-y-1">
        <label
          htmlFor={`${id}-role`}
          className="block text-sm font-medium text-slate-700"
        >
          Role
        </label>
        <select
          id={`${id}-role`}
          value={role}
          onChange={(event) => {
            setRole(event.target.value === "admin" ? "admin" : "user");
          }}
          className="rounded border border-slate-300 bg-white px-3 py-1.5 text-sm"
        >
          <option value="user">user</option>
          <option value="admin">admin</option>
        </select>
      </div>
      <button
        type="submit"
        disabled={busy || username.trim() === ""}
        className="rounded bg-slate-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
      >
        Invite
      </button>
    </form>
  );
}
