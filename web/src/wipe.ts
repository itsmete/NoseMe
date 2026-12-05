// "Verilerimi sil" (docs/API.md 3.6, RULES.md section 5): the person is told their data is gone only when it is.
// A function with no DOM so each case can be tested.
import { ApiError } from "./api";
import { t } from "./strings";

export type WipeResult = { kind: "deleted" } | { kind: "error"; message: string };

/**
 * Deleted: the API answered 204, or 404 (it is already gone). Anything else (network, 5xx) means the photos
 * may still be on the server: keep the id so the person can try again, and show why.
 */
export async function wipeOutcome(captureId: string, api: { deleteCapture(id: string): Promise<void> }): Promise<WipeResult> {
  try {
    await api.deleteCapture(captureId);
    return { kind: "deleted" };
  } catch (e) {
    if (e instanceof ApiError && e.code === "not_found") return { kind: "deleted" };
    return { kind: "error", message: e instanceof ApiError ? e.message : t.unexpectedError };
  }
}
