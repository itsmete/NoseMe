// Between head.glb (meters, Float32) and the tool math (millimeters, Float64). docs/ML_INTERFACE.md section 1.
import type { ToolsFile } from "./types";

export function mmFromMeters(meters: ArrayLike<number>): Float64Array {
  const out = new Float64Array(meters.length);
  for (let i = 0; i < out.length; i++) out[i] = meters[i] * 1000;
  return out;
}

export function writeMeters(mm: ArrayLike<number>, out: Float32Array): Float32Array {
  for (let i = 0; i < out.length; i++) out[i] = mm[i] / 1000;
  return out;
}

/**
 * True when tools.json was made for another mesh: its vertex count differs from the GLB, or a tool points
 * past the last vertex. The sliders would then move the wrong points, so the editor must not offer them.
 */
export function meshMismatch(vertexCount: number, tools: ToolsFile): boolean {
  if (tools.mesh.vertex_count !== vertexCount) return true;
  return tools.tools.some((t) => t.indices.some((i) => i >= vertexCount) || t.weights.length !== t.indices.length);
}
