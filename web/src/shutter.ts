// The shutter click and the hold tick, made with WebAudio: no sound file, nothing fetched. iOS Safari plays sound
// only from a context started in a tap, so unlockSound() runs in the click that opens the camera.
let audio: AudioContext | null = null;

/** Call inside a user gesture (the button that opens the camera). Safe to call again. */
export function unlockSound() {
  try {
    const Ctx = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctx) return;
    audio ??= new Ctx();
    void audio.resume();
    const silent = audio.createBufferSource(); // a silent sound inside the tap unlocks later sounds on iOS
    silent.buffer = audio.createBuffer(1, 1, audio.sampleRate);
    silent.connect(audio.destination);
    silent.start();
  } catch { /* no sound, the flash still shows */ }
}

/** A noise burst with a fast decay; `ms` long, at `level` loudness, through a band-pass at `hz`. */
function burst(ms: number, level: number, hz: number) {
  if (!audio) return;
  if (audio.state !== "running") void audio.resume();
  const length = Math.round((audio.sampleRate * ms) / 1000);
  const buffer = audio.createBuffer(1, length, audio.sampleRate);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < length; i++) data[i] = (Math.random() * 2 - 1) * (1 - i / length) ** 3;
  const source = audio.createBufferSource();
  const filter = audio.createBiquadFilter();
  const gain = audio.createGain();
  source.buffer = buffer;
  filter.type = "bandpass";
  filter.frequency.value = hz;
  gain.gain.value = level;
  source.connect(filter).connect(gain).connect(audio.destination);
  source.start();
}

/** The shot: a two-part click (the shutter opening and closing) and a short buzz where phones vibrate. */
export function playShutter() {
  burst(45, 0.9, 2400);
  setTimeout(() => burst(60, 0.6, 1400), 70);
  navigator.vibrate?.(40);
}

/** A soft tick: a hold starts, or one second of the profile 3-2-1 passes. */
export function playTick() {
  burst(12, 0.25, 3200);
}
