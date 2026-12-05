// Development only: the editor on the demo head from the mock API (job id "demo").
import { createEditor } from "../src/editor";
import type { ToolsFile, ViewsFile } from "../src/types";
import { loadHead } from "../src/viewer";

const files = "/api/v1/jobs/demo/files";
const json = <T>(name: string) => fetch(`${files}/${name}`).then((r) => r.json() as Promise<T>);
const [head, tools, views] = await Promise.all([loadHead(`${files}/head.glb`), json<ToolsFile>("tools.json"), json<ViewsFile>("views.json")]);
const editor = createEditor(head, tools, views);
document.getElementById("app")!.append(editor.el);
Object.assign(window, { editor, head, tools, views }); // for the console while developing
