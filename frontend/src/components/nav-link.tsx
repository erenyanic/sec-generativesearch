"use client";

// One entry of the navigation bar.

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState, type JSX } from "react";

import { getStatus } from "@/lib/api";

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
  const [isAdmin, setIsAdmin] = useState(false);
  useEffect(() => {
    let cancelled = false;
    getStatus().then(
      (status) => {
        if (!cancelled) {
          setIsAdmin(status.is_admin);
        }
      },
      () => {
        // The page can still be opened by its address.
      },
    );
    return () => {
      cancelled = true;
    };
  }, []);
  return isAdmin ? <NavLink href="/admin" label="Admin" /> : null;
}
