"use client";

// Administration: people's accounts and the access tokens of machines (D65, D45).
//
// The server decides who may do any of this, on every request; for anybody else the
// two sections show its refusal and nothing more.

import type { JSX } from "react";

import { MachineTokens } from "./machine-tokens";
import { People } from "./people";

export default function AdminPage(): JSX.Element {
  return (
    <div className="space-y-8">
      <header className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">Admin</h1>
        <p className="text-sm text-slate-600">
          Everything here affects the whole installation.
        </p>
      </header>
      <People />
      <MachineTokens />
    </div>
  );
}
