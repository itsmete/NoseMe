// Export (F12, docs/API.md 3.5): the unedited model and the changes list as a zip from the API.
// The model stays unedited (decision 9); the changes list says what the sliders did.
import { ApiError, api } from "./api";
import { h } from "./dom";
import type { Change } from "./editor-state";
import { t } from "./strings";

export type ExportFormat = "glb" | "obj";

/** Local time with its offset, like 2026-12-06T12:41:00+03:00. `offsetMin` is minutes east of UTC. */
export function localIso(date: Date, offsetMin = -date.getTimezoneOffset()): string {
  const local = new Date(date.getTime() + offsetMin * 60_000);
  const sign = offsetMin < 0 ? "-" : "+";
  const abs = Math.abs(offsetMin);
  const hh = String(Math.floor(abs / 60)).padStart(2, "0");
  const mm = String(abs % 60).padStart(2, "0");
  return `${local.toISOString().slice(0, 19)}${sign}${hh}:${mm}`;
}

/** The body of POST /export (api_export.schema.json). */
export function exportRequest(format: ExportFormat, changes: Change[], createdAt: string) {
  return {
    format,
    changes: { version: "1.0", model: "head.glb", tools_version: "1.0", created_at: createdAt, changes },
  } as const;
}

/** The file name from Content-Disposition, or a safe default. */
export function zipName(disposition: string | null): string {
  const m = disposition?.match(/filename="?([\w.-]+\.zip)"?/);
  return m ? m[1] : "noseme.zip";
}

/** The export buttons for the editor panel. A failed export shows the API's message and the buttons work again. */
export function exportPanel(jobId: string, changes: () => Change[]): HTMLElement {
  const status = h("p", { class: "status", role: "status" });
  const buttons: HTMLButtonElement[] = [];
  async function run(format: ExportFormat) {
    for (const b of buttons) b.disabled = true;
    status.className = "status busy";
    status.textContent = t.exporting;
    try {
      const { blob, disposition } = await api.exportZip(jobId, exportRequest(format, changes(), localIso(new Date())));
      const a = h("a", { href: URL.createObjectURL(blob), download: zipName(disposition) }) as HTMLAnchorElement;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
      status.className = "status ok";
      status.textContent = t.exported;
    } catch (e) {
      status.className = "status error";
      status.textContent = e instanceof ApiError ? e.message : t.unexpectedError;
    } finally {
      for (const b of buttons) b.disabled = false;
    }
  }
  for (const [format, label] of [["glb", t.exportGlb], ["obj", t.exportObj]] as const) {
    buttons.push(h("button", { type: "button", class: "ghost", onclick: () => run(format) }, label) as HTMLButtonElement);
  }
  const title = h("strong", { class: "with-ic" });
  title.innerHTML = IC_EXPORT; // fixed markup: down into a tray (design #352)
  title.append(t.exportTitle);
  return h("div", { class: "tools export" }, title, h("p", { class: "hint" }, t.exportHint),
    h("div", { class: "row" }, ...buttons), status);
}

const IC_EXPORT = '<svg class="ic" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 2.5v8.5M5.5 7.5L9 11l3.5-3.5"/><path d="M2.5 11.5v2a2 2 0 0 0 2 2h9a2 2 0 0 0 2-2v-2"/></svg>';
