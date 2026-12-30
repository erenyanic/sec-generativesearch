import { redirect } from "next/navigation";

// The landing surface is the Dashboard — wrapped in `LoginGate` via the
// `(app)` route group's layout. Redirecting from `/` keeps the gate in one
// location.
export default function Page(): never {
  redirect("/dashboard");
}
