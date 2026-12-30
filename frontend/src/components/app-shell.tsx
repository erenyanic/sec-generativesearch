"use client";

// Application shell: top navigation bar shared by every authenticated page.
//
// `LoginGate` renders the shell only once somebody has signed in, so this
// component is never visible to anonymous callers. It starts a sign-out; the gate
// shows how it goes, because the shell is gone at once.

import Link from "next/link";
import type { JSX, ReactNode } from "react";

import { NavLink } from "@/components/nav-link";
import { signOut } from "@/lib/sign-out";

interface NavItem {
  href: string;
  label: string;
}

const NAV_ITEMS: NavItem[] = [
  { href: "/dashboard", label: "Dashboard" },
  { href: "/filings", label: "Filings" },
  { href: "/ingest", label: "Ingest" },
  { href: "/rag", label: "Ask" },
  { href: "/chat", label: "Chat" },
  { href: "/providers", label: "Providers" },
  { href: "/account", label: "Account" },
];

interface AppShellProps {
  children: ReactNode;
  /** A last entry of the navigation bar that depends on who is signed in. */
  adminLink?: ReactNode;
}

export function AppShell({ children, adminLink }: AppShellProps): JSX.Element {
  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200 bg-white">
        <nav
          aria-label="Primary"
          className="mx-auto flex max-w-6xl items-center justify-between gap-6 px-6 py-3"
        >
          <div className="flex items-center gap-6">
            <Link
              href="/dashboard"
              className="text-sm font-semibold tracking-tight text-slate-900"
            >
              SEC-GenerativeSearch
            </Link>
            <ul className="flex items-center gap-1">
              {NAV_ITEMS.map((item) => (
                <NavLink key={item.href} {...item} />
              ))}
              {adminLink}
            </ul>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                void signOut(true);
              }}
              className="rounded px-3 py-1 text-sm text-slate-700 hover:bg-slate-100"
            >
              Sign out everywhere
            </button>
            <button
              type="button"
              onClick={() => {
                void signOut(false);
              }}
              className="rounded border border-slate-300 px-3 py-1 text-sm text-slate-700 hover:bg-slate-100"
            >
              Sign out
            </button>
          </div>
        </nav>
      </header>
      <main className="mx-auto max-w-6xl px-6 py-8">{children}</main>
    </div>
  );
}
