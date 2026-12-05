// Sheets in the drafts: the exit motion, and the "Verilerimi sil" confirmation opened in place on every screen, as the
// app does (before, the drafts jumped to states.html). MC, 6 Dec: nothing on screen should switch without motion.
const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

// Close a .scrim with its exit motion (180 ms, components.css .scrim.out), then hide or remove it.
export function closeSheet(scrim, { remove = false, then } = {}) {
  if (!scrim || scrim.hidden || scrim.classList.contains('out')) return;
  const done = () => { scrim.classList.remove('out'); if (remove) scrim.remove(); else scrim.hidden = true; then?.(); };
  if (still()) { done(); return; }
  scrim.classList.add('out');
  scrim._closing = setTimeout(done, 180);
}
// Opening again while it closes: drop the pending close.
export function keepOpen(scrim) { clearTimeout(scrim._closing); scrim.classList.remove('out'); scrim.hidden = false; }

// The delete confirmation. S is the whole strings file; the trigger gets the focus back on close.
let del = null;
export function openDelete(S, trigger = document.querySelector('#delete')) {
  if (!del) {
    del = document.createElement('div'); del.className = 'scrim'; del.hidden = true;
    del.innerHTML = `<div class="sheet" role="alertdialog" aria-modal="true" aria-labelledby="del-title" aria-describedby="del-text">
      <h2 class="h2" id="del-title">${S.app.deleteData}</h2>
      <p class="body" id="del-text" style="margin:var(--s-8) 0 0">${S.app.deleteConfirm}</p>
      <ul class="sheet-list">${[S.app.steps.photos, S.app.steps.model, S.sheet.changes].map(x => `<li>${x}</li>`).join('')}</ul>
      <div class="sheet-foot"><button class="btn btn-quiet" data-no>${S.app.cancel}</button><button class="btn btn-primary" data-yes>${S.app.deleteDo}</button></div>
    </div>`;
    document.body.append(del);
    const close = () => closeSheet(del, { then: () => del.trigger?.focus() });
    del.addEventListener('click', e => { if (e.target === del || e.target.closest('[data-no]')) close(); });
    addEventListener('keydown', e => { if (e.key === 'Escape' && !del.hidden) close(); });
    del.querySelector('[data-yes]').onclick = async () => {   // DELETE /api/v1/captures/{id}, then the "deleted" screen
      // live.js is the local prototype's glue and is not in the repo: without it the drafts go straight to "deleted".
      const live = await import('./live.js').catch(() => null);
      if (live?.LIVE && live.store.capture) {
        await live.api('DELETE', `/captures/${live.store.capture}`).catch(() => {});
        live.store.capture = null; live.store.job = null;
      }
      location.href = 'states.html?s=deleted';
    };
  }
  del.trigger = trigger; keepOpen(del); del.querySelector('[data-no]').focus();
}
