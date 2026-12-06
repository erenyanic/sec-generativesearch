// Not-found page lock.
//
// Next's built-in not-found markup uses inline `style` attributes and a
// `<style>` element, which the CSP's `style-src 'self' 'nonce-…'` refuses,
// so the page rendered unstyled. `src/app/not-found.tsx` replaces it with
// Tailwind classes only; the fix must never be `'unsafe-inline'`. Verified
// in Chromium on the standalone build (2026-12-06): an unknown path answers
// 404 with the CSP and the page styled.

import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";

import NotFound from "@/app/not-found";

describe("not-found page", () => {
  it("[D123] renders without inline styles or a style element", () => {
    const { container } = render(<NotFound />);
    expect(container.querySelectorAll("[style]").length).toBe(0);
    expect(container.querySelectorAll("style").length).toBe(0);
    expect(screen.getByRole("heading", { name: /page not found/i })).toBeInTheDocument();
    expect(screen.getByRole("link").getAttribute("href")).toBe("/");
  });
});
