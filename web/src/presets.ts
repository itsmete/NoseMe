// Hazır stiller (design #394, drafts/tool-panel.html PRESETS; MC approved on 6 Dec): named shapes under the panel
// title. A press glides their tools to the preset's values in 380 ms as one undo step; pressed again, they glide back
// to where they were. Pure, so it can be tested.
import type { Tool } from "./types";

type Values = Record<string, number>;
export type PresetId = "straight" | "lifted" | "refined" | "smaller";

/** The draft's values per preset, by tool id. */
export const PRESETS: [PresetId, Values][] = [
  ["straight", { dorsal_hump: -1.5 }],
  ["lifted", { tip_rotation: 6, columella_show: 0.5 }],
  ["refined", { tip_width: -1.5, alar_base_width: -1 }],
  ["smaller", { nose_length: -2.5, tip_projection: -1.5, dorsal_hump: -1 }],
];

/** The presets this head's tools can make, each with only the tools it has, clamped to their range. */
export function usablePresets(tools: Tool[]): [PresetId, Values][] {
  return PRESETS.flatMap(([id, vals]) => {
    const own = Object.entries(vals).flatMap(([k, v]) => {
      const t = tools.find((x) => x.id === k);
      return t ? [[k, Math.min(t.max, Math.max(t.min, v))] as const] : [];
    });
    return own.length ? [[id, Object.fromEntries(own)] as [PresetId, Values]] : [];
  });
}

/** A preset shows pressed while every one of its tools sits on its value. */
export const presetOn = (values: Values, vals: Values) => Object.entries(vals).every(([k, v]) => Math.abs((values[k] ?? 0) - v) < 1e-6);

/** Where a press glides to: on, the preset's values (and what they were, to go back to); off, back to those. */
export function presetTarget(values: Values, vals: Values, on: boolean, from: Values | undefined): { to: Values; from?: Values } {
  if (on) return { to: { ...values, ...Object.fromEntries(Object.keys(vals).map((k) => [k, from?.[k] ?? 0])) } };
  return { to: { ...values, ...vals }, from: Object.fromEntries(Object.keys(vals).map((k) => [k, values[k] ?? 0])) };
}
