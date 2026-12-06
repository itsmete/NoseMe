// Pages that keep the light tokens whatever the theme (design #392, tokens.css): the Pafta is paper, and the camera
// screen is dark either way with its own colours. While one is open the root carries data-theme="light".
let pins = 0;
let before: string | undefined;

/** Pins the light theme until the returned function is called (once; nested pins wait for the last). */
export function pinLight(root: HTMLElement = document.documentElement): () => void {
  if (pins++ === 0) { before = root.dataset.theme; root.dataset.theme = "light"; }
  let done = false;
  return () => {
    if (done) return;
    done = true;
    if (--pins > 0) return;
    if (before === undefined) delete root.dataset.theme;
    else root.dataset.theme = before;
  };
}
