// The messages between the page (index.ts) and the model's worker.

import type { Device, Transcript } from "./engine.ts";
import type { Config } from "./weights.ts";

export type ToWorker =
  | { type: "load"; config: Config; file: ArrayBuffer; device?: Device }
  | { type: "transcribe"; id: number; wav: Float32Array; boost?: string[] | Record<string, number>; boostScore?: number }
  | { type: "cancel"; id: number }
  | { type: "open"; stream: number; boost?: string[] | Record<string, number>; boostScore?: number }
  | { type: "feed"; id: number; stream: number; wav: Float32Array }
  | { type: "finish"; id: number; stream: number }
  | { type: "close"; stream: number };

export type FromWorker =
  | { type: "ready"; device: Device }
  | { type: "progress"; id: number; done: number; total: number }
  // no transcript: a feed that made nothing final
  | { type: "result"; id: number; transcript?: Transcript }
  | { type: "error"; id?: number; name: string; message: string };
