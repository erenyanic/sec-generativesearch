// Whether the signed-in person is an admin, as the server says.
//
// For what a page shows only: the server checks the role on every request, so a
// button that should not be there is refused, not obeyed.

import { useEffect, useState } from "react";

import { getStatus } from "@/lib/api";

/** `false` until the server has answered, and when it cannot. */
export function useIsAdmin(): boolean {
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
        // The page says what is wrong; this only leaves the admin's parts out.
      },
    );
    return () => {
      cancelled = true;
    };
  }, []);
  return isAdmin;
}
