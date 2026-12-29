import { ApiError } from "@/lib/api";

/** What went wrong, for the person: the server's sentence and its hint. */
export function describeError(exc: unknown): string {
  if (!(exc instanceof ApiError)) {
    return "The server did not answer.";
  }
  return exc.hint === undefined || exc.hint === ""
    ? exc.message
    : `${exc.message} ${exc.hint}`;
}
