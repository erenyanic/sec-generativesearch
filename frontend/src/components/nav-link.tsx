"use client";

// One entry of the navigation bar.

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { JSX } from "react";

import { useIsAdmin } from "@/lib/use-is-admin";

export function NavLink({
  href,
  label,
}: {
  href: string;
  label: string;
}): JSX.Element {
  const pathname = usePathname();
  const active = pathname === href || pathname?.startsWith(`${href}/`);
  return (
    <li>
      <Link
        href={href}
        aria-current={active ? "page" : undefined}
        className={
          "rounded px-3 py-1 text-sm " +
          (active === true
            ? "bg-slate-900 text-white"
            : "text-slate-700 hover:bg-slate-100")
        }
      >
        {label}
      </Link>
    </li>
  );
}

/** The way to the Admin page, for admins. The server checks the role, not this. */
export function AdminNavLink(): JSX.Element | null {
  return useIsAdmin() ? <NavLink href="/admin" label="Admin" /> : null;
}
