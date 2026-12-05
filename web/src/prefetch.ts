// Speed (#115): the jury times "photos uploaded" to "editable model on screen" from the screen recording.
// So the editor code (three.js) loads while the job runs and the editor opens by itself when the job is done.
// No clock on screen (DECISIONS row 18): the time stays in the job's elapsed_ms and report.json.

type EditorModule = typeof import("./editor-screen");
let editorModule: Promise<EditorModule> | null = null;

/** The editor module, loaded once. Call it early to load it in the background; a failed load is tried again. */
export function loadEditorModule(load: () => Promise<EditorModule> = () => import("./editor-screen")): Promise<EditorModule> {
  editorModule ??= load().catch((e) => {
    editorModule = null;
    throw e;
  });
  return editorModule;
}

/** Test hook: forget the loaded module. */
export const resetEditorModule = () => { editorModule = null; };
