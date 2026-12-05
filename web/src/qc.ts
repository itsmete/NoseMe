// Sorts the QC report's warnings for the upload screen (docs/API.md 3.2, docs/ML_INTERFACE.md section 8).
import type { QcReport, QcWarning, Slot } from "./types";

const ORDER = { error: 0, warning: 1, info: 2 } as const;

/**
 * Warnings to show next to one slot, or with `slot` null the ones that belong to no slot.
 * `missing_photo` is never shown as a warning: the empty slot already says it (MC on #17).
 */
export function warningsFor(qc: QcReport | null, slot: Slot | null): QcWarning[] {
  return (qc?.warnings ?? [])
    .filter((w) => w.code !== "missing_photo" && (w.view ?? null) === slot)
    .sort((a, b) => ORDER[a.severity] - ORDER[b.severity]);
}

/** True when this slot has a warning that blocks the job. */
export function hasError(qc: QcReport | null, slot: Slot): boolean {
  return warningsFor(qc, slot).some((w) => w.severity === "error");
}
