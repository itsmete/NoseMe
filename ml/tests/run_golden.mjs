// Runs one tool-math implementation on a golden fixture and prints the results as JSON.
// Usage: node run_golden.mjs <fixture.json> <mock|web>   (used by test_tools_golden.py)
// "web" imports web/src/tools.ts as it is, through node's built-in type stripping; it exits with 77 when
// this node cannot load a .ts file. The fixture feeds both libraries with no conversion.
import { readFileSync } from 'node:fs';

const [, , path, which] = process.argv;
const source = which === 'web' ? '../../web/src/tools.ts' : '../../mock/apply_tools.mjs';
let lib;
try {
  lib = await import(new URL(source, import.meta.url));
} catch (error) {
  console.error(String(error));
  process.exit(which === 'web' ? 77 : 1);
}
const fixture = JSON.parse(readFileSync(path, 'utf8'));
const base = Float64Array.from(fixture.base_positions_mm);
const results = fixture.cases.map((c) => {
  const positions = lib.applyTools(base, fixture.tools_json.tools, c.values);
  const normals = lib.computeNormals(positions, fixture.faces, lib.weldGroups(positions));
  return { positions: Array.from(positions), normals: Array.from(normals) };
});
console.log(JSON.stringify(results));
