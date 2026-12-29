// A link or token that the server shows once.
//
// It lives in the state of the section that asked for it and nowhere else: "Done", or
// leaving the page, is the end of it.

import { useState, type JSX, type ReactNode } from "react";

interface OneTimeSecretProps {
  /** What it is, for the field's label. */
  label: string;
  value: string;
  children: ReactNode;
  onDone: () => void;
}

export function OneTimeSecret({
  label,
  value,
  children,
  onDone,
}: OneTimeSecretProps): JSX.Element {
  const [copied, setCopied] = useState<"yes" | "failed" | null>(null);

  const copy = async (): Promise<void> => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied("yes");
    } catch {
      // No permission, or a page without HTTPS.
      setCopied("failed");
    }
  };

  return (
    <section
      aria-label={label}
      className="space-y-2 rounded border border-amber-300 bg-amber-50 p-4"
    >
      <div className="text-sm text-amber-900">{children}</div>
      <div className="flex gap-2">
        <input
          readOnly
          aria-label={label}
          value={value}
          onFocus={(event) => {
            event.target.select();
          }}
          className="min-w-0 flex-1 rounded border border-amber-300 bg-white px-2 py-1 font-mono text-xs text-slate-900"
        />
        <button
          type="button"
          onClick={() => {
            void copy();
          }}
          className="rounded border border-amber-300 bg-white px-3 py-1 text-sm text-amber-900 hover:bg-amber-100"
        >
          Copy
        </button>
        <button
          type="button"
          onClick={onDone}
          className="rounded border border-amber-300 bg-white px-3 py-1 text-sm text-amber-900 hover:bg-amber-100"
        >
          Done
        </button>
      </div>
      <p role="status" className="text-xs text-amber-900">
        {copied === "yes"
          ? "Copied."
          : copied === "failed"
            ? "The browser did not allow copying. Select the text and copy it yourself."
            : null}
      </p>
    </section>
  );
}
