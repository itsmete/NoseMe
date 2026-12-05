// Sharpness and brightness of a face crop. Same definitions as ml/src/noseme_ml/qc/metrics.py, but the
// browser resamples differently: use these to rank and to hint, the server's QC stays the judge.
export const CROP_HEIGHT = 256;

export type Point = { x: number; y: number };

export function insidePolygon(x: number, y: number, polygon: Point[]): boolean {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const a = polygon[i]!;
    const b = polygon[j]!;
    if (a.y > y !== b.y > y && x < ((b.x - a.x) * (y - a.y)) / (b.y - a.y) + a.x) inside = !inside;
  }
  return inside;
}

/** 8-bit gray from RGBA pixels. */
export function toGray(rgba: ArrayLike<number>): Float32Array {
  const gray = new Float32Array(rgba.length / 4);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = 0.299 * rgba[4 * i]! + 0.587 * rgba[4 * i + 1]! + 0.114 * rgba[4 * i + 2]!;
  }
  return gray;
}

/**
 * `sharpness`: variance of the Laplacian after a 3x3 Gaussian. `brightness`: mean luma, 0 to 1.
 * Only pixels where `mask` is true count.
 */
export function faceQuality(gray: Float32Array, width: number, height: number, mask: (x: number, y: number) => boolean) {
  const at = (src: Float32Array, x: number, y: number) =>
    src[Math.min(height - 1, Math.max(0, y)) * width + Math.min(width - 1, Math.max(0, x))]!;
  const smooth = new Float32Array(gray.length);
  const k = [1, 2, 1];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) sum += at(gray, x + dx, y + dy) * k[dy + 1]! * k[dx + 1]!;
      }
      smooth[y * width + x] = sum / 16;
    }
  }
  let n = 0, mean = 0, m2 = 0, luma = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!mask(x, y)) continue;
      const lap = at(smooth, x - 1, y) + at(smooth, x + 1, y) + at(smooth, x, y - 1) + at(smooth, x, y + 1)
        - 4 * at(smooth, x, y);
      n++;
      const d = lap - mean;
      mean += d / n;
      m2 += d * (lap - mean);
      luma += gray[y * width + x]!;
    }
  }
  return n ? { sharpness: m2 / n, brightness: luma / n / 255 } : { sharpness: 0, brightness: 0 };
}
