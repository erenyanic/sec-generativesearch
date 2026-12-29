// Access tokens for programs that call the installation (D45).
//
// The server shows a token's value once, in the answer that makes it. This section
// keeps it in its state until "Done"; the list never has it.

import {
  useCallback,
  useEffect,
  useId,
  useState,
  type FormEvent,
  type JSX,
} from "react";

import { ConfirmDialog } from "@/components/confirm-dialog";
import { OneTimeSecret } from "@/components/one-time-secret";
import { Skeleton } from "@/components/skeleton";
import {
  createMachineToken,
  listMachineTokens,
  revokeMachineToken,
} from "@/lib/api";
import type {
  MachineTokenCreateResponse,
  MachineTokenSchema,
  TokenPermission,
} from "@/lib/api-types";
import { describeError } from "@/lib/describe-error";

const PERMISSIONS: Record<TokenPermission, string> = {
  "metrics:read": "metrics:read — read the metrics",
};

const FIELD =
  "rounded border border-slate-300 bg-white px-3 py-1.5 text-sm focus:border-slate-500 focus:outline-none";

function when(value: string | null, never: string): string {
  return value === null ? never : new Date(value).toLocaleString();
}

function inForce(token: MachineTokenSchema): boolean {
  return (
    token.revoked_at === null &&
    (token.expires_at === null || new Date(token.expires_at) > new Date())
  );
}

export function MachineTokens(): JSX.Element {
  const [tokens, setTokens] = useState<MachineTokenSchema[] | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [made, setMade] = useState<MachineTokenCreateResponse | null>(null);
  const [revoking, setRevoking] = useState<MachineTokenSchema | null>(null);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState("");
  const [permission, setPermission] = useState<TokenPermission>("metrics:read");
  const [days, setDays] = useState("");
  const id = useId();

  const load = useCallback(async (): Promise<void> => {
    try {
      setTokens((await listMachineTokens()).tokens);
    } catch (exc) {
      setProblem(`The tokens could not be listed. ${describeError(exc)}`);
    }
  }, []);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- state is set after the request
    void load();
  }, [load]);

  const run = async (action: () => Promise<void>): Promise<void> => {
    setBusy(true);
    setProblem(null);
    try {
      await action();
    } catch (exc) {
      setProblem(describeError(exc));
    } finally {
      await load();
      setBusy(false);
    }
  };

  const handleCreate = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    void run(async () => {
      setMade(
        await createMachineToken({
          name: name.trim(),
          permission,
          ...(days === "" ? {} : { expires_in_days: Number(days) }),
        }),
      );
      setName("");
      setDays("");
    });
  };

  return (
    <section
      aria-label="Machine tokens"
      className="space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow"
    >
      <div className="space-y-1">
        <h2 className="text-lg font-semibold tracking-tight">Machine tokens</h2>
        <p className="text-sm text-slate-600">
          For a program that calls this installation, such as a monitoring
          server. A token opens only what its permission names and never signs
          anybody in.
        </p>
      </div>
      <form
        aria-label="Make a token"
        onSubmit={handleCreate}
        className="flex flex-wrap items-end gap-3"
      >
        <div className="space-y-1">
          <label
            htmlFor={`${id}-name`}
            className="block text-sm font-medium text-slate-700"
          >
            Name
          </label>
          <input
            id={`${id}-name`}
            type="text"
            value={name}
            onChange={(event) => {
              setName(event.target.value);
            }}
            required
            maxLength={64}
            pattern="[A-Za-z0-9][A-Za-z0-9._\-]*"
            title="Letters, digits and . _ -, starting with a letter or digit"
            autoComplete="off"
            className={FIELD}
          />
        </div>
        <div className="space-y-1">
          <label
            htmlFor={`${id}-permission`}
            className="block text-sm font-medium text-slate-700"
          >
            Permission
          </label>
          <select
            id={`${id}-permission`}
            value={permission}
            onChange={(event) => {
              setPermission(event.target.value as TokenPermission);
            }}
            className={FIELD}
          >
            {Object.entries(PERMISSIONS).map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </div>
        <div className="space-y-1">
          <label
            htmlFor={`${id}-days`}
            className="block text-sm font-medium text-slate-700"
          >
            Expires after days (empty: never)
          </label>
          <input
            id={`${id}-days`}
            type="number"
            min={1}
            max={3650}
            step={1}
            value={days}
            onChange={(event) => {
              setDays(event.target.value);
            }}
            className={FIELD}
          />
        </div>
        <button
          type="submit"
          disabled={busy || name.trim() === ""}
          className="rounded bg-slate-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
        >
          Make token
        </button>
      </form>
      {made !== null ? (
        <OneTimeSecret
          key={made.id}
          label={`Token ${made.name}`}
          value={made.token}
          onDone={() => {
            setMade(null);
          }}
        >
          <p>
            Copy the token now: <strong>it cannot be shown again.</strong> Keep it
            in a file that only the calling program can read.
          </p>
        </OneTimeSecret>
      ) : null}
      {problem !== null ? (
        <p role="alert" className="text-sm text-red-700">
          {problem}
        </p>
      ) : null}
      {tokens === null ? (
        problem === null ? (
          <Skeleton rows={2} label="Loading the tokens…" />
        ) : null
      ) : tokens.length === 0 ? (
        <p className="text-sm text-slate-500">No tokens.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-xs uppercase tracking-wide text-slate-500">
              <tr>
                {["Name", "Permission", "Made by", "Last use", "Expires", "State"].map(
                  (title) => (
                    <th key={title} scope="col" className="py-2 pr-4">
                      {title}
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {tokens.map((token) => (
                <tr key={token.id}>
                  <th scope="row" className="py-2 pr-4 font-medium">
                    {token.name}
                  </th>
                  <td className="py-2 pr-4 font-mono text-xs">
                    {token.permission}
                  </td>
                  <td className="py-2 pr-4">
                    {token.created_by ?? "a deleted account"}
                  </td>
                  <td className="py-2 pr-4">
                    {when(token.last_used_at, "never")}
                  </td>
                  <td className="py-2 pr-4">{when(token.expires_at, "never")}</td>
                  <td className="py-2 pr-4">
                    {inForce(token) ? (
                      <button
                        type="button"
                        disabled={busy}
                        aria-label={`Revoke: ${token.name}`}
                        onClick={() => {
                          setRevoking(token);
                        }}
                        className="rounded border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                      >
                        Revoke
                      </button>
                    ) : token.revoked_at !== null ? (
                      `Revoked ${when(token.revoked_at, "")}`
                    ) : (
                      "Expired"
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {revoking !== null ? (
        <ConfirmDialog
          title={`Revoke ${revoking.name}?`}
          confirmLabel="Revoke"
          busy={busy}
          onConfirm={() => {
            void run(async () => {
              await revokeMachineToken(revoking.id);
            }).then(() => {
              setRevoking(null);
            });
          }}
          onCancel={() => {
            setRevoking(null);
          }}
        >
          <p>
            The program that uses it is refused from its next request on. This
            cannot be undone.
          </p>
        </ConfirmDialog>
      ) : null}
    </section>
  );
}
