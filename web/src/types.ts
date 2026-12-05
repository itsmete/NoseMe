// Types for docs/API.md v1.0. The JSON schemas in shared/contracts/ are the source of truth.

export const SLOTS = ["front", "right45", "left45", "right90", "left90", "video"] as const;
export type Slot = (typeof SLOTS)[number];
export const REQUIRED_SLOTS: readonly Slot[] = ["front", "right45", "left45"];

export const STAGES = ["qc", "landmarks", "fit", "nose", "texture", "tools", "export"] as const;
export type Stage = (typeof STAGES)[number];

export interface Limits {
  photo: { max_bytes: number; types: string[] };
  video: { max_bytes: number; max_seconds: number; types: string[] };
  job_timeout_s: number;
  poll_ms: number;
}

export interface Health {
  status: "ok";
  api_version: string;
  pipeline: "real" | "fake";
  ready: boolean;
  queue: { running: number; waiting: number };
}

export type Severity = "error" | "warning" | "info";

export interface QcWarning {
  code: string;
  severity: Severity;
  view?: Slot;
  message: string;
  params?: Record<string, string | number>;
}

export interface QcReport {
  version: "1.0";
  ok: boolean;
  photos: { view: Slot; face_found: boolean; [key: string]: unknown }[];
  warnings: QcWarning[];
}

export interface Input {
  type: string;
  bytes: number;
  uploaded_at: string;
}

export interface Capture {
  id: string;
  created_at: string;
  inputs: Record<Slot, Input | null>;
  qc: QcReport | null;
  ready: boolean;
  job_id: string | null;
}

export type JobStatus = "queued" | "running" | "done" | "failed";

export interface Job {
  id: string;
  capture_id: string;
  status: JobStatus;
  queue_position: number;
  stage: Stage | null;
  stage_progress: number | null;
  progress: number;
  message: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  elapsed_ms: number;
  error: { code: string; stage: Stage | null; message: string } | null;
  files: Record<string, string> | null;
}

export interface ApiErrorBody {
  error: { code: string; message: string; params?: Record<string, unknown> };
}
