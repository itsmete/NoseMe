// Speed (#115): the jury times "photos uploaded" to "editable model on screen" from the screen recording.
// So the editor code (three.js) loads while the job runs, the editor opens by itself when the job is done,
// and the clock keeps running on the editor screen until the head's first frame is drawn.
import type { Job } from "./types";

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

/**
 * Where the clock starts, in ms already passed when the job is done. Now: the API's elapsed_ms, from job creation.
 * MC may move the start to the first upload (asked on the bus, #42); that change is here and only here.
 */
export const clockAtDone = (job: Job) => job.elapsed_ms;

/** A clock from `baseMs` that runs until stop(), then keeps that value. `now` in ms (performance.now). */
export function stopwatch(baseMs: number, now: () => number) {
  const t0 = now();
  let stopped: number | null = null;
  return {
    read: () => stopped ?? baseMs + (now() - t0),
    stop() {
      stopped ??= baseMs + (now() - t0);
      return stopped;
    },
    get running() { return stopped === null; },
  };
}

/**
 * The editor's clock. Only when the job was just seen finishing on the progress screen (`live`): then it runs on
 * from the job's time until the first frame. A done job resumed after a reload gets none: its elapsed_ms is
 * frozen at finished_at, so a running clock would add the reload to it and show a time that never happened.
 * Make it before any await, so a slow editor module load is counted too.
 */
export function editorClock(job: Job, live: boolean, now: () => number) {
  return live ? stopwatch(clockAtDone(job), now) : undefined;
}
