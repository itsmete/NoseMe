// Loads what the editor needs from a done job (docs/API.md 3.4): head.glb, tools.json, views.json.
// Pure apart from the two loaders it is given, so every failure case can be tested.
import { ApiError } from "./api";
import { t } from "./strings";
import type { Job, ToolsFile, ViewsFile } from "./types";
import type { Head } from "./viewer";

export interface Loaders {
  json<T>(path: string): Promise<T>;
  head(url: string): Promise<Head>;
}

export type Loaded =
  | { kind: "ok"; head: Head; tools: ToolsFile; views: ViewsFile }
  | { kind: "error"; message: string };

export async function loadEditor(job: Job, load: Loaders): Promise<Loaded> {
  const f = job.files;
  if (!f?.["head.glb"] || !f["tools.json"] || !f["views.json"]) return { kind: "error", message: t.modelLoadFailed };
  const [head, tools, views] = await Promise.allSettled([
    load.head(f["head.glb"]), load.json<ToolsFile>(f["tools.json"]), load.json<ViewsFile>(f["views.json"]),
  ]);
  if (head.status === "fulfilled" && tools.status === "fulfilled" && views.status === "fulfilled")
    return { kind: "ok", head: head.value, tools: tools.value, views: views.value };
  // The API's Turkish message when there is one (404 after a delete, network), else ours. All three are
  // awaited, so a GLB that fails first cannot hide the API's reason.
  const api = [head, tools, views].map((r) => r.status === "rejected" && r.reason).find((e) => e instanceof ApiError);
  return { kind: "error", message: api ? api.message : t.modelLoadFailed };
}
