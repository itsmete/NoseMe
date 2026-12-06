// analyzePhoto(file): faces, head angle, sharpness and brightness, all in the browser. Nothing is uploaded.
// MediaPipe is loaded on first use from /vision/ (scripts/fetch-vision.mjs), so the main bundle stays small.
import type { FaceLandmarker } from "@mediapipe/tasks-vision";
import { CROP_HEIGHT, faceQuality, insidePolygon, toGray, type Point } from "./metrics";
import { headAngles, slotForYaw, type HeadAngles, type PhotoSlot } from "./pose";

// MediaPipe face mesh outline, same indices as the Python QC.
const FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const MAX_SIDE = 1024;

export type Analysis =
  | { faceCount: 0 }
  | { faceCount: number; angles: HeadAngles; slot: PhotoSlot | null; sharpness: number; brightness: number;
      /** Face height over image height, and in pixels of the original photo: the server's face_fraction and face_px. */
      faceFraction: number; facePx: number;
      /** The face box's middle across the image, 0 (left) to 1; the capture guide's "Yüz ortada". */
      centerX: number };

let landmarker: Promise<FaceLandmarker> | null = null;
const MODEL = "/vision/face_landmarker.task";

/** The model answer is the model: a success that is not a web page (a dev server answers index.html for a missing file). */
export const modelServed = (status: number, type: string | null) => status >= 200 && status < 300 && !/text\/html/i.test(type ?? "");

function load(): Promise<FaceLandmarker> {
  landmarker ??= (async () => {
    const head = await fetch(MODEL, { method: "HEAD" });
    if (!modelServed(head.status, head.headers.get("content-type"))) {
      const error = new Error(`${MODEL} is missing (HTTP ${head.status}); run \`npm run vision\` in web/ (web/README.md)`);
      console.error(error.message);
      throw error;
    }
    const vision = await import("@mediapipe/tasks-vision");
    const files = await vision.FilesetResolver.forVisionTasks("/vision/wasm");
    return vision.FaceLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: MODEL },
      runningMode: "IMAGE",
      numFaces: 4,
      outputFacialTransformationMatrixes: true,
    });
  })().catch((error) => {
    landmarker = null; // allow a retry
    throw error;
  });
  return landmarker;
}

function context(width: number, height: number) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return { canvas, ctx: canvas.getContext("2d", { willReadFrequently: true })! };
}

/** null when the browser cannot decode the image (HEIC outside Apple) or MediaPipe cannot load. */
export async function analyzePhoto(file: Blob): Promise<Analysis | null> {
  let bitmap: ImageBitmap | null = null;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
    const { canvas, ctx } = context(Math.round(bitmap.width * scale), Math.round(bitmap.height * scale));
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const result = (await load()).detect(canvas);
    return describe(canvas, scale, result.faceLandmarks, result.facialTransformationMatrixes.map((t) => t.data));
  } catch (error) {
    console.warn("photo analysis unavailable", error instanceof Error ? error.message : error);
    return null;
  } finally {
    bitmap?.close();
  }
}

function describe(image: HTMLCanvasElement, scale: number, faces: Point[][], transforms: number[][]): Analysis {
  const boxes = faces.map((points) => {
    const xs = points.map((p) => p.x * image.width);
    const ys = points.map((p) => p.y * image.height);
    return { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
  });
  const areas = boxes.map((b) => (b.x1 - b.x0) * (b.y1 - b.y0));
  const best = areas.indexOf(Math.max(...areas));
  const transform = transforms[best];
  if (best < 0 || !transform) return { faceCount: 0 };

  const box = boxes[best]!;
  const mx = 0.05 * (box.x1 - box.x0), my = 0.05 * (box.y1 - box.y0);
  const x0 = Math.max(0, Math.floor(box.x0 - mx)), y0 = Math.max(0, Math.floor(box.y0 - my));
  const w = Math.max(1, Math.min(image.width, Math.ceil(box.x1 + mx)) - x0);
  const h = Math.max(1, Math.min(image.height, Math.ceil(box.y1 + my)) - y0);
  const zoom = CROP_HEIGHT / h;
  const crop = context(Math.max(1, Math.round(w * zoom)), CROP_HEIGHT);
  crop.ctx.drawImage(image, x0, y0, w, h, 0, 0, crop.canvas.width, CROP_HEIGHT);
  const oval = FACE_OVAL.map((i) => faces[best]![i]!)
    .map((p) => ({ x: (p.x * image.width - x0) * zoom, y: (p.y * image.height - y0) * zoom }));
  const inset = CROP_HEIGHT / 40; // stay off the outline, where the background edge looks sharp
  const mask = (x: number, y: number) => [[0, 0], [inset, 0], [-inset, 0], [0, inset], [0, -inset]]
    .every(([dx, dy]) => insidePolygon(x + dx!, y + dy!, oval));
  const gray = toGray(crop.ctx.getImageData(0, 0, crop.canvas.width, CROP_HEIGHT).data);

  const angles = headAngles(transform);
  const faceHeight = box.y1 - box.y0;
  return { faceCount: faces.length, angles, slot: slotForYaw(angles.yaw),
    faceFraction: faceHeight / image.height, facePx: faceHeight / scale, centerX: (box.x0 + box.x1) / 2 / image.width,
    ...faceQuality(gray, crop.canvas.width, CROP_HEIGHT, mask) };
}

/** Whether the face model loads here (its files are served, MediaPipe starts). A false answer is not the photo's fault:
 *  several photos then say so instead of "this browser cannot read the photo" (MC's dev server without /vision/, #408). */
export async function visionReady(): Promise<boolean> {
  try { await load(); return true; } catch { return false; }
}
