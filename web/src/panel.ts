// Decisions for the slider panel, kept apart from the DOM so they can be tested.
import { meshMismatch } from "./mesh";
import type { Tool, ToolsFile } from "./types";

/** Digits after the comma that a step needs: 0.1 and 0.5 need 1, 1 needs 0, 0.25 needs 2. */
export function decimals(step: number): number {
  const s = String(step);
  return s.includes("e-") ? Number(s.split("e-")[1]) : (s.split(".")[1] ?? "").length;
}

/** The value as a Turkish reader writes it: "+2,0 mm", "−1,5 mm", "5,0°", "%40". 0 has no sign. */
export function formatValue(tool: Tool, value: number): string {
  const n = Math.abs(value).toLocaleString("tr-TR", {
    minimumFractionDigits: decimals(tool.step), maximumFractionDigits: decimals(tool.step), useGrouping: false,
  });
  if (tool.unit === "percent") return `%${n}`;
  const sign = value > 0 ? "+" : value < 0 ? "−" : "";
  return tool.unit === "deg" ? `${sign}${n}°` : `${sign}${n} mm`;
}

/** Core tools first, extra tools in their own group; tools.json order inside each. */
export function splitLevels(tools: Tool[]): { core: Tool[]; extra: Tool[] } {
  return { core: tools.filter((t) => t.level === "core"), extra: tools.filter((t) => t.level === "extra") };
}

/** Whether the panel can offer sliders for this model: "ok", "empty" (no tools) or "mismatch" (wrong mesh). */
export function toolsCheck(vertexCount: number, file: ToolsFile): "ok" | "empty" | "mismatch" {
  if (file.tools.length === 0) return "empty";
  return meshMismatch(vertexCount, file) ? "mismatch" : "ok";
}
