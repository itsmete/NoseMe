// The ideal band on the open slider (design #394, drafts/tool-panel.html renderBands): with the other tools as they
// are, the stretch of this tool's values where the most measures (and the dorsal line) sit in band. The stretch that
// holds the current value, else the longest one; none when every value is as good. Pure, so it can be tested.
import { type BandSet, MEASURES } from "./measure";
import { DORSUM } from "./improve";
import type { Tool } from "./types";

type Values = Record<string, number>;
export interface IdealBand { from: number; to: number; on: boolean; best: number }
export const BAND_STEPS = 24;

// Every measure plus the dorsal line, the same set the compare screen's analysis counts (design #394).
const ROW_IDS = [...MEASURES.map((m) => m.id), "dorsum"] as const;
export const TOTAL_ROWS = ROW_IDS.length;

function inBand(id: string, x: number | null, band: BandSet): boolean {
  if (x === null || !Number.isFinite(x)) return false;
  const [lo, hi] = id === "dorsum" ? DORSUM[band] : MEASURES.find((m) => m.id === id)!.bands[band];
  return x >= lo - 1e-6 && x <= hi + 1e-6;
}

/** Each sampled value's count of measures in band, from tool.min to tool.max in BAND_STEPS steps. */
export function bandScores(tool: Tool, values: Values, measureOf: (v: Values) => Record<string, number | null>, band: BandSet): number[] {
  return Array.from({ length: BAND_STEPS + 1 }, (_, i) => {
    const mv = measureOf({ ...values, [tool.id]: tool.min + ((tool.max - tool.min) * i) / BAND_STEPS });
    return ROW_IDS.filter((id) => inBand(id, mv[id] ?? null, band)).length;
  });
}

/** The band in steps (0 to BAND_STEPS) from the scores and the current value, or null when it would cover it all. */
export function pickBand(score: number[], tool: Tool, value: number): IdealBand | null {
  const N = score.length - 1, best = Math.max(...score), runs: [number, number][] = [];
  let s = -1;
  score.forEach((c, i) => {
    if (c === best && s < 0) s = i;
    if ((c !== best || i === N) && s >= 0) { runs.push([s, c === best ? i : i - 1]); s = -1; }
  });
  const cur = ((value - tool.min) / (tool.max - tool.min)) * N;
  const run = runs.find(([a, b]) => cur >= a - 0.5 && cur <= b + 0.5) ?? [...runs].sort((p, q) => q[1] - q[0] - (p[1] - p[0]))[0]!;
  if (runs.length === 1 && run[0] === 0 && run[1] === N) return null; // every value is as good: no band to show
  return { from: run[0], to: run[1], on: cur >= run[0] - 0.5 && cur <= run[1] + 0.5, best };
}
