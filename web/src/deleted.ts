// After "Verilerimi sil" (design answer on #723, bus #731 c; web/design/drafts/states.html?s=deleted): a check mark,
// "Verileriniz silindi", one line on what went, and one button to home. Never straight to upload, on any device;
// on a phone, home's "Başla" then opens the capture guide again.
import { stateScreen } from "./state-screen";
import { t } from "./strings";

/** Draws the deleted state into `root`; `home` opens the landing page. Returns a cleanup (nothing runs here). */
export function deletedScreen(root: HTMLElement, home: () => void): () => void {
  stateScreen(root, "deleted", { actions: [{ label: t.deletedState.action, run: home, primary: true }] });
  return () => {};
}
