// HTTP client for docs/API.md v1.0. Every failure becomes an ApiError whose message is Turkish and safe to show.
import type { ApiErrorBody, Capture, Health, Job, Limits, Slot } from "./types";
import { t } from "./strings";

export class ApiError extends Error {
  constructor(
    readonly code: string,
    message: string,
    readonly status = 0,
    readonly params: Record<string, unknown> = {},
  ) {
    super(message);
  }
}

async function request<T>(method: string, path: string, body?: BodyInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { method, body });
  } catch {
    throw new ApiError("network", t.networkError);
  }
  if (res.status === 204) return undefined as T;
  const data: unknown = await res.json().catch(() => null);
  if (!res.ok) {
    const err = (data as ApiErrorBody | null)?.error;
    throw new ApiError(err?.code ?? "internal", err?.message ?? t.unexpectedError, res.status, err?.params ?? {});
  }
  return data as T;
}

export const api = {
  health: () => request<Health>("GET", "/healthz"),
  limits: () => request<Limits>("GET", "/api/v1/limits"),
  createCapture: () => request<Capture>("POST", "/api/v1/captures"),
  getCapture: (id: string) => request<Capture>("GET", `/api/v1/captures/${id}`),
  upload(id: string, slot: Slot, file: Blob, name: string) {
    const form = new FormData();
    form.append("file", file, name);
    return request<Capture>("PUT", `/api/v1/captures/${id}/inputs/${slot}`, form);
  },
  removeInput: (id: string, slot: Slot) => request<Capture>("DELETE", `/api/v1/captures/${id}/inputs/${slot}`),
  startJob: (id: string) => request<Job>("POST", `/api/v1/captures/${id}/jobs`),
  getJob: (id: string) => request<Job>("GET", `/api/v1/jobs/${id}`),
  /** A JSON result file, by the link in job.files (docs/API.md 3.4). */
  jsonFile: <T>(path: string) => request<T>("GET", path),
  deleteCapture: (id: string) => request<void>("DELETE", `/api/v1/captures/${id}`),
};
