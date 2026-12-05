// Speed (#115): the jury times "photos uploaded" to "editable model on screen" from the screen recording.
// So the editor code (three.js) loads while the job runs, the editor opens by itself when the job is done,
// and the clock keeps running on the editor screen until the head's first frame is drawn.
import { t } from "./strings";
import type { Capture, Job } from "./types";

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

/** The capture's first upload in ms since 1970: the earliest `uploaded_at` (DECISIONS row 18). null with none. */
export function firstUpload(capture: Capture | null): number | null {
  const times = Object.values(capture?.inputs ?? {}).flatMap((i) => (i ? [Date.parse(i.uploaded_at)] : [])).filter(Number.isFinite);
  return times.length ? Math.min(...times) : null;
}

/**
 * The big clock: ms from the first upload to the server's "now", which is the job's created_at plus its own time
 * `job.elapsed_ms` (pass the running value between polls). Server stamps only, never the device clock, so a phone
 * set differently reads the same. Never behind the model's own time; without uploads, the model time.
 */
export function clockStart(capture: Capture | null, job: Pick<Job, "created_at" | "elapsed_ms">): number {
  const first = firstUpload(capture);
  const serverNow = Date.parse(job.created_at) + job.elapsed_ms;
  return first === null || !Number.isFinite(serverNow) ? job.elapsed_ms : Math.max(job.elapsed_ms, serverNow - first);
}

/** "İlk fotoğraftan bu yana 13,1 saniyede hazır." Tenths cut, like the clock. */
export const doneSentence = (ms: number) =>
  t.doneSinceUpload((Math.floor(Math.max(0, ms) / 100) / 10).toFixed(1).replace(".", ","));

/** What the editor's clock chip shows: none without a clock (a reload), "opening" while it runs, then "ready". */
export function chipState(clock?: { running: boolean }): "none" | "opening" | "ready" {
  return !clock ? "none" : clock.running ? "opening" : "ready";
}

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
 * from the time since the first upload until the first frame. A done job resumed after a reload gets none: its elapsed_ms is
 * frozen at finished_at, so a running clock would add the reload to it and show a time that never happened.
 * Make it before any await, so a slow editor module load is counted too. `atLeast`: what the progress screen
 * showed when it saw done. Done is seen up to one poll after finished_at, and the clock must not step back or
 * leave that wait out.
 */
export function editorClock(job: Job, live: boolean, capture: Capture | null, now: () => number, atLeast = 0) {
  return live ? stopwatch(Math.max(clockStart(capture, job), atLeast), now) : undefined;
}
