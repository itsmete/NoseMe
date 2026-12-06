// Ölçümler rows at the end of the tool list (design #394, drafts/tool-panel.html renderRows): the panel's measures
// and the dorsal line, each with its value and a dot that is dark in band. Pure parts, so they can be tested.
import { DORSUM } from "./improve";
import { type BandSet, MEASURES, type MeasureId } from "./measure";
import { formatMeasure, formatRange } from "./measure-panel";

export type RowId = MeasureId | "dorsum";
export const ROW_IDS: RowId[] = [...MEASURES.map((m) => m.id), "dorsum"];

const unitOf = (id: RowId) => (id === "dorsum" ? "mm" : MEASURES.find((m) => m.id === id)!.unit);
export const bandOf = (id: RowId, band: BandSet): [number, number] =>
  id === "dorsum" ? DORSUM[band] : MEASURES.find((m) => m.id === id)!.bands[band];

/** The row's value as the draft writes it: degrees whole, a ratio with two digits, mm signed with one. */
export function rowValue(id: RowId, x: number | null): string {
  if (x === null || !Number.isFinite(x)) return "–";
  const unit = unitOf(id);
  if (unit === "deg") return formatMeasure(Math.round(x), "deg", 0);
  if (unit === "mm") return `${x > 0 ? "+" : ""}${formatMeasure(x, "mm")}`;
  return formatMeasure(x, unit);
}

export const rowInBand = (id: RowId, x: number | null, band: BandSet) => {
  if (x === null || !Number.isFinite(x)) return false;
  const [lo, hi] = bandOf(id, band);
  return x >= lo - 1e-6 && x <= hi + 1e-6;
};

export const rowRange = (id: RowId, band: BandSet) => formatRange(bandOf(id, band), unitOf(id));

/** The view a row turns the camera to: the widths from the front, the rest from the side. */
export const rowView = (id: RowId) => (id === "alarIntercanthal" ? "front" : "right90");
