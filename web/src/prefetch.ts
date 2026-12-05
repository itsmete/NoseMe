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
 * The big clock: ms since the first upload at wall time `nowMs`. Never behind the model's own time `modelMs`
 * (the upload time comes from the server's clock, which may be set differently); without uploads, the model time.
 */
export function sinceUpload(first: number | null, nowMs: number, modelMs: number): number {
  return first === null ? modelMs : Math.max(modelMs, nowMs - first);
}

/**
 * Where the clock starts, the one place it is decided (MC's design: clockStart): ms already passed at wall time
 * `nowMs` for a job whose own time is `job.elapsed_ms`. Counted from the capture's first upload.
 */
export const clockStart = (capture: Capture | null, job: Pick<Job, "elapsed_ms">, nowMs: number) =>
  sinceUpload(firstUpload(capture), nowMs, job.elapsed_ms);

/** "İlk fotoğraftan bu yana 13,1 saniyede hazır." Tenths cut, like the clock. */
export const doneSentence = (ms: number) =>
  t.doneSinceUpload((Math.floor(Math.max(0, ms) / 100) / 10).toFixed(1).replace(".", ","));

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
 * Make it before any await, so a slow editor module load is counted too.
 */
export function editorClock(job: Job, live: boolean, capture: Capture | null, now: () => number, wall = Date.now()) {
  return live ? stopwatch(clockStart(capture, job, wall), now) : undefined;
}
