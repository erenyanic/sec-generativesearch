// The filings page: everybody reads, only admins delete (D3; owner, 2026-12-30).
//
// The backend refuses anybody else whatever a page shows
// (`tests/api/test_filings.py::TestOnlyAdminsDelete`); this holds what is shown.

import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import FilingsPage from "@/app/(app)/filings/page";

const originalFetch = globalThis.fetch;
const ACCESSIONS = ["0000320193-23-000001", "0000320193-23-000002", "0000320193-23-000003"];

function filings(accessions: string[]): string {
  return JSON.stringify({
    total: accessions.length,
    filings: accessions.map((accession_number) => ({
      ticker: "AAPL",
      form_type: "10-K",
      filing_date: "2024-09-30",
      accession_number,
      chunk_count: 142,
      ingested_at: "2024-10-01T12:34:56Z",
    })),
  });
}

/** Every request but the role question, as "METHOD address" and body. */
function serve(isAdmin: boolean, deleteStatus = 200): [string, unknown][] {
  const calls: [string, unknown][] = [];
  let stored = ACCESSIONS;
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    if (url === "/api/status/") {
      return new Response(JSON.stringify({ is_admin: isAdmin }));
    }
    const method = init.method ?? "GET";
    const body: unknown = typeof init.body === "string" ? JSON.parse(init.body) : null;
    calls.push([`${method} ${url}`, body]);
    if (method === "GET") {
      return new Response(filings(stored));
    }
    if (deleteStatus !== 200) {
      const refusal = { error: "admin_required", message: "Admin access is required." };
      return new Response(JSON.stringify(refusal), { status: deleteStatus });
    }
    const gone =
      body === null
        ? [url.slice("/api/filings/".length)]
        : (body as { accession_numbers: string[] }).accession_numbers;
    stored = stored.filter((accession) => !gone.includes(accession));
    return new Response("{}");
  }) as unknown as typeof fetch;
  return calls;
}

const LIST = "GET /api/filings/?limit=101&offset=0";

afterEach(() => {
  cleanup();
  globalThis.fetch = originalFetch;
  vi.restoreAllMocks();
});

describe("FilingsPage", () => {
  it("[D3] shows an ordinary user the list and no way to delete", async () => {
    const calls = serve(false);
    render(<FilingsPage />);
    expect(await screen.findByText(ACCESSIONS[0] ?? "")).toBeInTheDocument();
    // Let the answer about the role arrive.
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(screen.queryByRole("button", { name: /delete/i })).toBeNull();
    expect(screen.queryByRole("checkbox")).toBeNull();
    expect(calls).toEqual([[LIST, null]]);
  });

  it("[D3] an admin deletes one filing, after a question whose safe answer has the focus", async () => {
    const calls = serve(true);
    const user = userEvent.setup();
    render(<FilingsPage />);
    const [first] = await screen.findAllByRole("button", { name: "Delete" });
    await user.click(first as HTMLElement);
    const dialog = screen.getByRole("dialog", { name: "Delete this filing?" });
    expect(dialog).toHaveTextContent(ACCESSIONS[0] ?? "");
    expect(within(dialog).getByRole("button", { name: "Cancel" })).toHaveFocus();
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(calls).toHaveLength(1);

    await user.click(first as HTMLElement);
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", { name: "Delete" }),
    );
    await waitFor(() => {
      expect(screen.queryByText(ACCESSIONS[0] ?? "")).toBeNull();
    });
    expect(calls.slice(1)).toEqual([
      [`DELETE /api/filings/${ACCESSIONS[0] ?? ""}`, null],
      [LIST, null],
    ]);
  });

  it("[D3] an admin deletes the ticked rows with one request that names exactly those", async () => {
    const calls = serve(true);
    const user = userEvent.setup();
    render(<FilingsPage />);
    const all = await screen.findByRole("checkbox", { name: "Select every filing on this page" });
    expect(screen.queryByRole("button", { name: "Delete selected" })).toBeNull();
    await user.click(all);
    expect(screen.getByRole("status")).toHaveTextContent("3 selected");
    await user.click(screen.getByRole("checkbox", { name: `Select ${ACCESSIONS[1] ?? ""}` }));
    expect(all).not.toBeChecked();
    await user.click(screen.getByRole("button", { name: "Delete selected" }));
    const dialog = screen.getByRole("dialog", { name: "Delete 2 filings?" });
    await user.click(within(dialog).getByRole("button", { name: "Delete 2 filings" }));
    await waitFor(() => {
      expect(screen.getAllByRole("row")).toHaveLength(2);
    });
    expect(calls.slice(1)).toEqual([
      ["POST /api/filings/delete-by-ids", { accession_numbers: [ACCESSIONS[0], ACCESSIONS[2]] }],
      [LIST, null],
    ]);
    // Nothing stays ticked for the next delete.
    expect(screen.queryByRole("button", { name: "Delete selected" })).toBeNull();
  });

  it("[D3] forgets the ticks when the list changes", async () => {
    serve(true);
    const user = userEvent.setup();
    render(<FilingsPage />);
    await user.click(
      await screen.findByRole("checkbox", { name: `Select ${ACCESSIONS[0] ?? ""}` }),
    );
    await user.type(screen.getByLabelText("Ticker"), "AAPL");
    await user.click(screen.getByRole("button", { name: "Apply filters" }));
    await waitFor(() => {
      expect(screen.queryByRole("button", { name: "Delete selected" })).toBeNull();
    });
  });

  it("[D3] says so when the server refuses, and deletes nothing from the list", async () => {
    // Somebody demoted since the page asked for the role.
    serve(true, 403);
    const user = userEvent.setup();
    render(<FilingsPage />);
    const [first] = await screen.findAllByRole("button", { name: "Delete" });
    await user.click(first as HTMLElement);
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", { name: "Delete" }),
    );
    expect(await screen.findByRole("alert")).toHaveTextContent("Admin access is required.");
    expect(screen.getAllByRole("row")).toHaveLength(4);
  });
});
