// Development only: the editor on the demo head from the mock API (job id "demo").
import { createEditor } from "../src/editor";
import type { LandmarksFile } from "../src/measure";
import type { ToolsFile, ViewsFile } from "../src/types";
import { loadHead } from "../src/viewer";

const files = "/api/v1/jobs/demo/files";
const json = <T>(name: string) => fetch(`${files}/${name}`).then((r) => r.json() as Promise<T>);
const [head, tools, views, landmarks] = await Promise.all([loadHead(`${files}/head.glb`), json<ToolsFile>("tools.json"),
  json<ViewsFile>("views.json"), json<LandmarksFile>("landmarks.json")]);
const editor = createEditor(head, tools, views, landmarks);
document.getElementById("app")!.append(editor.el);
Object.assign(window, { editor, head, tools, views }); // for the console while developing
