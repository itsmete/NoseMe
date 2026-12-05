// A HEIC photo shows no preview outside Apple browsers (#139). Only for the preview, it is decoded here to a JPEG
// by heic2any, bundled from npm as its own chunk and loaded the first time it is needed: nothing comes from a CDN.
// The original HEIC is still what gets uploaded.

/** True when the file is a HEIC/HEIF photo, by its type or, since browsers outside Apple often give none, its extension. */
export function isHeic(file: { name: string; type: string }): boolean {
  const type = file.type.toLowerCase();
  if (/^image\/hei[cf](-sequence)?$/.test(type)) return true;
  const ext = file.name.includes(".") ? file.name.split(".").pop()!.toLowerCase() : "";
  return ext === "heic" || ext === "heif";
}

const decoded = new WeakMap<Blob, Promise<Blob>>();

/** A JPEG of a HEIC photo, for the preview only; decoded once per file. Rejects when the file cannot be read. */
export function heicPreview(file: Blob): Promise<Blob> {
  let job = decoded.get(file);
  if (!job) {
    job = import("heic2any").then(async ({ default: heic2any }) => {
      const out = await heic2any({ blob: file, toType: "image/jpeg", quality: 0.8 });
      return Array.isArray(out) ? out[0]! : out;
    });
    decoded.set(file, job);
  }
  return job;
}

/** What a tile shows for its photo: the picture, or a silhouette while a HEIC decodes (breathing) or after it failed
 *  (still). A HEIC file never goes into <img> before it is decoded, so no broken-image icon shows (#811). */
export type PictureState = { kind: "img"; url: string } | { kind: "decoding" } | { kind: "failed" } | { kind: "none" };
export function pictureState(url: string | undefined, decoding: "decoding" | "failed" | undefined): PictureState {
  if (url) return { kind: "img", url };
  return decoding ? { kind: decoding } : { kind: "none" };
}

/** A picture the browser could not draw: its URL is freed and dropped and its state is failed, so every later render
 *  shows the still silhouette (pictureState) and never tries the broken <img> again (#361 review). */
export function markUnreadable<K>(urls: Map<K, string>, state: Map<K, "decoding" | "failed">, key: K, revoke = URL.revokeObjectURL) {
  const url = urls.get(key);
  if (url) revoke(url);
  urls.delete(key);
  state.set(key, "failed");
}
