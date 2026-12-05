// Development only: loads the demo head from the mock API (job id "demo") into the viewer.
import { createViewer, loadHead } from "../src/viewer";
import type { ViewsFile } from "../src/types";

const files = "/api/v1/jobs/demo/files";
const [head, views] = await Promise.all([
  loadHead(`${files}/head.glb`),
  fetch(`${files}/views.json`).then((r) => r.json() as Promise<ViewsFile>),
]);
const viewer = createViewer(head, views.fov_deg);
document.getElementById("app")!.append(viewer.el);
viewer.setView(views.views.find((v) => v.id === "front")!);
Object.assign(window, { viewer, head, views }); // for the console while developing
