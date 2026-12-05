// Loads what the editor needs from a done job (docs/API.md 3.4): head.glb, tools.json, views.json, and
// landmarks.json for the analysis, which is optional: without it the editor opens and the analysis stays away.
// Pure apart from the two loaders it is given, so every failure case can be tested.
import { ApiError } from "./api";
import { t } from "./strings";
import type { LandmarksFile } from "./measure";
import type { Job, ToolsFile, ViewsFile } from "./types";
import type { Head } from "./viewer";

export interface Loaders {
  json<T>(path: string): Promise<T>;
  head(url: string): Promise<Head>;
}

export type Loaded =
  | { kind: "ok"; head: Head; tools: ToolsFile; views: ViewsFile; landmarks: LandmarksFile | null }
  | { kind: "error"; message: string };

export async function loadEditor(job: Job, load: Loaders): Promise<Loaded> {
  const f = job.files;
  if (!f?.["head.glb"] || !f["tools.json"] || !f["views.json"]) return { kind: "error", message: t.modelLoadFailed };
  const lm = f["landmarks.json"];
  const [head, tools, views, landmarks] = await Promise.allSettled([
    load.head(f["head.glb"]), load.json<ToolsFile>(f["tools.json"]), load.json<ViewsFile>(f["views.json"]),
    lm ? load.json<LandmarksFile>(lm) : Promise.resolve(null),
  ]);
  if (head.status === "fulfilled" && tools.status === "fulfilled" && views.status === "fulfilled")
    return { kind: "ok", head: head.value, tools: tools.value, views: views.value,
      landmarks: landmarks.status === "fulfilled" && landmarks.value?.points ? landmarks.value : null };
  // The API's Turkish message when there is one (404 after a delete, network), else ours. All three are
  // awaited, so a GLB that fails first cannot hide the API's reason.
  const api = [head, tools, views].map((r) => r.status === "rejected" && r.reason).find((e) => e instanceof ApiError);
  return { kind: "error", message: api ? api.message : t.modelLoadFailed };
}
