"use client";

// One's own account: change the password.
//
// The vault and the chats stay: a password change only locks their key anew
// (`changePassword` in `user-vault.ts`). It signs the person out everywhere else.

import { useId, useState, type FormEvent, type JSX } from "react";

import { describeError } from "@/lib/describe-error";
import {
  MIN_PASSWORD_LENGTH,
  PasswordRefusedError,
  passwordProblem,
} from "@/lib/password-policy";
import { changePassword, currentSession } from "@/lib/user-vault";

const INPUT =
  "w-full rounded border border-slate-300 px-3 py-2 text-sm focus:border-slate-500 focus:outline-none";

export default function AccountPage(): JSX.Element {
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [confirm, setConfirm] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [changed, setChanged] = useState(false);
  const id = useId();
  const username = currentSession()?.username ?? "";

  const handleSubmit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (submitting) {
      return;
    }
    setChanged(false);
    const refused =
      passwordProblem(next, username) ??
      (next !== confirm
        ? "The new passwords do not match."
        : next === current
          ? "The new password is the same as the current one."
          : null);
    if (refused !== null) {
      setProblem(refused);
      return;
    }
    setProblem(null);
    setSubmitting(true);
    const [oldPassword, newPassword] = [current, next];
    setCurrent("");
    setNext("");
    setConfirm("");
    try {
      await changePassword(oldPassword, newPassword);
      setChanged(true);
    } catch (exc) {
      setProblem(
        exc instanceof PasswordRefusedError
          ? exc.message
          : `Your password was not changed. ${describeError(exc)}`,
      );
    } finally {
      setSubmitting(false);
    }
  };

  const field = (
    name: string,
    label: string,
    value: string,
    set: (value: string) => void,
    autoComplete: string,
    describedBy?: string,
  ): JSX.Element => (
    <div className="space-y-1">
      <label
        htmlFor={`${id}-${name}`}
        className="block text-sm font-medium text-slate-700"
      >
        {label}
      </label>
      <input
        id={`${id}-${name}`}
        type="password"
        value={value}
        onChange={(event) => {
          set(event.target.value);
        }}
        autoComplete={autoComplete}
        aria-describedby={describedBy}
        required
        className={INPUT}
      />
    </div>
  );

  return (
    <div className="space-y-6">
      <header className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">Account</h1>
        <p className="text-sm text-slate-600">
          You are signed in as{" "}
          <span className="font-medium text-slate-900">{username}</span>.
        </p>
      </header>
      <form
        onSubmit={(event) => {
          void handleSubmit(event);
        }}
        aria-label="Change your password"
        className="max-w-md space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow"
      >
        <h2 className="text-lg font-semibold tracking-tight">
          Change your password
        </h2>
        <p className="text-sm text-slate-600">
          Your provider keys, EDGAR identity and chats stay. You will be signed
          out everywhere except on this browser.
        </p>
        {field(
          "current",
          "Current password",
          current,
          setCurrent,
          "current-password",
        )}
        {field("new", "New password", next, setNext, "new-password", `${id}-hint`)}
        <p id={`${id}-hint`} className="text-xs text-slate-600">
          At least {MIN_PASSWORD_LENGTH} characters. A few unrelated words work
          well. If you lose it, nobody can open what it protects.
        </p>
        {field(
          "confirm",
          "Confirm new password",
          confirm,
          setConfirm,
          "new-password",
        )}
        {problem !== null ? (
          <p
            role="alert"
            className="rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700"
          >
            {problem}
          </p>
        ) : null}
        {changed ? (
          <p
            role="status"
            className="rounded border border-green-200 bg-green-50 px-3 py-2 text-sm text-green-800"
          >
            Your password is changed. Every other browser is signed out.
          </p>
        ) : null}
        <button
          type="submit"
          disabled={submitting}
          className="rounded bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
        >
          {submitting ? "Changing…" : "Change password"}
        </button>
      </form>
    </div>
  );
}
