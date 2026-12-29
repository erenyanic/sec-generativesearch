// The Admin page: people and machine tokens (D65, D1, D45; WI-2.8). What each action
// does is the server's and tested there; here: what is asked first, what is sent, and
// that a one-time link or token is shown once and kept nowhere.

import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent, { type UserEvent } from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("next/navigation", () => ({ usePathname: () => "/admin" }));

// `api` first: `user-vault`, `api` and `provider-keys` import each other.
import "@/lib/api";

import AdminPage from "@/app/(app)/admin/page";
import { AdminNavLink } from "@/components/nav-link";
import type { AdminUserSchema, MachineTokenSchema } from "@/lib/api-types";
import * as vault from "@/lib/user-vault";

const TOKEN = "secgs_shown-once"; // pragma: allowlist secret
const LINK = "/enrol#token=v2.shown.once";

const person = (
  id: number,
  username: string,
  change: Partial<AdminUserSchema> = {},
): AdminUserSchema => ({
  id,
  username,
  role: "user",
  created_at: "2026-12-01T08:00:00Z",
  last_login: null,
  locked_until: null,
  disabled_at: null,
  ...change,
});

let users: AdminUserSchema[];
let tokens: MachineTokenSchema[];
let sent: { route: string; body: unknown }[];
let refuse: Record<string, { status: number; error: string; message: string }>;
let user: UserEvent;

function handle(url: string, init: RequestInit = {}): Response {
  const route = `${init.method ?? "GET"} ${url.replace("/api/admin/", "")}`;
  sent.push({ route, body: JSON.parse((init.body as string | undefined) ?? "null") });
  const refusal = refuse[route];
  if (refusal !== undefined) {
    return Response.json(refusal, { status: refusal.status });
  }
  if (route === "GET admin/users") {
    return Response.json({ users });
  }
  if (route === "GET admin/tokens") {
    return Response.json({ tokens });
  }
  if (route === "POST admin/users" || route.endsWith("/reset-link")) {
    return Response.json({
      username: "newcomer",
      role: "user",
      enrolment_token: "v2.shown.once",
      expires_at: 1_798_600_000,
      enrol_url: LINK,
    });
  }
  if (route === "POST admin/tokens") {
    return Response.json({ id: 9, name: "prometheus", token: TOKEN });
  }
  return Response.json({});
}

beforeEach(() => {
  users = [
    person(1, "root", { role: "admin", last_login: "2026-12-29T08:00:00Z" }),
    person(2, "ada"),
    person(3, "bob", { disabled_at: "2026-12-20T08:00:00Z" }),
    person(4, "eve", { locked_until: "2026-12-29T09:00:00Z", role: "admin" }),
  ];
  tokens = [
    {
      id: 5,
      name: "grafana",
      permission: "metrics:read",
      created_by: "root",
      created_at: "2026-12-01T08:00:00Z",
      last_used_at: null,
      expires_at: null,
      revoked_at: null,
    },
    {
      id: 4,
      name: "old",
      permission: "metrics:read",
      created_by: null,
      created_at: "2026-11-01T08:00:00Z",
      last_used_at: "2026-11-02T08:00:00Z",
      expires_at: null,
      revoked_at: "2026-11-03T08:00:00Z",
    },
  ];
  sent = [];
  refuse = {};
  user = userEvent.setup();
  vi.stubGlobal("fetch", (url: string, init?: RequestInit) =>
    Promise.resolve(handle(url, init)),
  );
  vi.spyOn(vault, "currentSession").mockReturnValue({ userId: 1, username: "root" });
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const changes = (): string[] =>
  sent.map((r) => r.route).filter((route) => !route.startsWith("GET"));
const row = async (name: string): Promise<HTMLElement> =>
  (await screen.findByRole("rowheader", { name })).closest("tr")!;
const press = async (name: string): Promise<void> => {
  await user.click(await screen.findByRole("button", { name }));
};
const settled = (route: string): Promise<void> =>
  waitFor(() => {
    // The list is read again after every change.
    const at = sent.findIndex((r) => r.route === route);
    expect(at).toBeGreaterThan(-1);
    expect(sent.slice(at).some((r) => r.route.startsWith("GET"))).toBe(true);
  });

describe("people", () => {
  it("[D65] shows each account's state, and no button on one's own", async () => {
    render(<AdminPage />);
    expect(await row("root")).toHaveTextContent(/admin.*Active.*This is you/);
    expect(within(await row("root")).queryByRole("button")).toBeNull();
    expect(await row("ada")).toHaveTextContent(/user.*never.*Active/);
    expect(await row("bob")).toHaveTextContent(/Disabled since/);
    expect(await row("eve")).toHaveTextContent(/Locked until/);
    const buttons = async (name: string): Promise<(string | null)[]> =>
      within(await row(name)).getAllByRole("button").map((b) => b.textContent);
    expect(await buttons("ada")).toEqual(["Make admin", "Reset link", "Disable", "Delete"]);
    expect(await buttons("bob")).toEqual(["Make admin", "Enable", "Delete"]);
    expect(await buttons("eve")).toEqual([
      "Make user",
      "Unlock",
      "Reset link",
      "Disable",
      "Delete",
    ]);
  });

  it.each([
    ["Disable: ada", "Disable ada?", /stay. You can enable/, "Disable", "POST admin/users/2/disable"],
    ["Delete: ada", "Delete ada for good?", /Nobody can undo this/, "Delete for good", "DELETE admin/users/2"],
    ["Reset link: ada", /reset link for ada/, /provider keys and EDGAR identity are deleted.*old password, within 30/, "Make the link", "POST admin/users/2/reset-link"],
  ])("[D65] %s asks first, and Cancel does nothing", async (button, title, text, yes, route) => {
    render(<AdminPage />);
    await press(button);
    const dialog = screen.getByRole("dialog", { name: title });
    expect(dialog).toHaveTextContent(text);
    await press("Cancel");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(changes()).toEqual([]);
    await press(button);
    await press(yes);
    await settled(route);
    expect(changes()).toEqual([route]);
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).toBeNull();
    });
  });

  it("[D65] enables, unlocks and changes a role", async () => {
    render(<AdminPage />);
    for (const [button, route] of [
      ["Enable: bob", "POST admin/users/3/enable"],
      ["Unlock: eve", "POST admin/users/4/unlock"],
      ["Make user: eve", "POST admin/users/4/role"],
    ] as const) {
      await press(button);
      await settled(route);
    }
    expect(sent.find((r) => r.route.endsWith("/role"))?.body).toEqual({ role: "user" });
  });

  it("[D1] shows a refusal and leaves the list as the server has it", async () => {
    refuse["POST admin/users/4/role"] = {
      status: 409,
      error: "last_admin",
      message: "The last admin cannot be demoted, disabled or removed.",
    };
    render(<AdminPage />);
    await press("Make user: eve");
    expect(await screen.findByRole("alert")).toHaveTextContent(/The last admin/);
    expect(await row("eve")).toHaveTextContent("admin");
  });

  it("[D1] an invitation's link is complete, shown once and then gone", async () => {
    const written: string[] = [];
    vi.spyOn(navigator.clipboard, "writeText").mockImplementation((text) => {
      written.push(text);
      return Promise.resolve();
    });
    render(<AdminPage />);
    const form = screen.getByRole("form", { name: "Invite somebody" });
    await user.type(within(form).getByLabelText("Username"), "newcomer");
    await user.selectOptions(within(form).getByLabelText("Role"), "admin");
    await press("Invite");
    const box = await screen.findByRole("region", { name: "One-time link for newcomer" });
    const url = `${window.location.origin}${LINK}`;
    expect(within(box).getByRole("textbox")).toHaveValue(url);
    expect(sent.find((r) => r.route === "POST admin/users")?.body).toEqual({
      username: "newcomer",
      role: "admin",
    });
    await user.click(within(box).getByRole("button", { name: "Copy" }));
    await within(box).findByText("Copied.");
    expect(written).toEqual([url]);
    await press("Done");
    expect(document.body.innerHTML).not.toContain("v2.shown.once");
  });

  it("[D3] somebody without the role sees the refusal and nothing else", async () => {
    for (const route of ["GET admin/users", "GET admin/tokens"]) {
      refuse[route] = {
        status: 403,
        error: "admin_required",
        message: "Admin access is required for this operation.",
      };
    }
    render(<AdminPage />);
    expect(await screen.findAllByRole("alert")).toHaveLength(2);
    expect(screen.queryByRole("table")).toBeNull();
  });
});

describe("machine tokens", () => {
  it("[D45] shows a new token once; closing or leaving forgets it", async () => {
    const page = render(<AdminPage />);
    const form = screen.getByRole("form", { name: "Make a token" });
    await user.type(within(form).getByLabelText("Name"), "prometheus");
    await user.type(within(form).getByLabelText(/Expires after days/), "90");
    await press("Make token");
    const box = await screen.findByRole("region", { name: "Token prometheus" });
    expect(box).toHaveTextContent(/it cannot be shown again/);
    expect(within(box).getByRole("textbox")).toHaveValue(TOKEN);
    expect(sent.find((r) => r.route === "POST admin/tokens")?.body).toEqual({
      name: "prometheus",
      permission: "metrics:read",
      expires_in_days: 90,
    });
    await press("Done");
    expect(document.body.innerHTML).not.toContain(TOKEN);

    await user.type(within(form).getByLabelText("Name"), "prometheus");
    await press("Make token");
    await screen.findByRole("region", { name: "Token prometheus" });
    page.unmount();
    render(<AdminPage />);
    await row("grafana");
    expect(document.body.innerHTML).not.toContain(TOKEN);
  });

  it("[D45] a copy the browser refuses is said, and the text can be selected", async () => {
    vi.spyOn(navigator.clipboard, "writeText").mockRejectedValue(new Error("no"));
    render(<AdminPage />);
    await user.type(
      within(screen.getByRole("form", { name: "Make a token" })).getByLabelText("Name"),
      "p",
    );
    await press("Make token");
    await press("Copy");
    expect(await screen.findByText(/did not allow copying/)).toBeInTheDocument();
  });

  it("[D45] revokes after asking; a revoked one has no button", async () => {
    render(<AdminPage />);
    expect(await row("old")).toHaveTextContent(/a deleted account.*Revoked/);
    expect(within(await row("old")).queryByRole("button")).toBeNull();
    await press("Revoke: grafana");
    expect(screen.getByRole("dialog")).toHaveTextContent(/cannot be undone/);
    expect(changes()).toEqual([]);
    await press("Revoke");
    await settled("DELETE admin/tokens/5");
    expect(changes()).toEqual(["DELETE admin/tokens/5"]);
  });
});

describe("the way there", () => {
  it.each([
    [true, 1],
    [false, 0],
  ])("[D3] is in the navigation bar for admins only (%s)", async (isAdmin, links) => {
    const status = vi.fn(() => Promise.resolve(Response.json({ is_admin: isAdmin })));
    vi.stubGlobal("fetch", status);
    render(<AdminNavLink />);
    await waitFor(() => {
      expect(status).toHaveBeenCalled();
    });
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(screen.queryAllByRole("link", { name: "Admin" })).toHaveLength(links);
  });
});
