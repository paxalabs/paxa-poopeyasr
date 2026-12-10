// Paxa PoopeyASR in the browser: speech to text for Thai, English and
// the two mixed, on the visitor's device. The model runs in a worker on
// WebGPU where the browser has it, else on the CPU in WebAssembly.

import type { Device, Transcript, TranscribeOptions } from "./engine.ts";
import { fetchModel, MODEL_URL } from "./fetch.ts";
import type { FromWorker, ToWorker } from "./protocol.ts";

export type { Device, Transcript, TranscribeOptions } from "./engine.ts";
export type { Timed } from "./text.ts";
export { cues, toSrt, toVtt, words, type CueOptions } from "./subtitles.ts";
export { MODEL_URL };

/** The credit the weights' licence (CC BY-SA 4.0) asks of an app that
 * uses them. */
export const ATTRIBUTION =
  "Paxa PoopeyASR by Paxa Labs (https://paxalabs.com/models/paxa-poopeyasr), CC BY-SA 4.0";

const SR = 16000;

export interface LoadOptions {
  /** The folder holding config.json and model.int8.safetensors; Paxa's
   * copy unless given. */
  url?: string;
  /** "webgpu" or "cpu"; WebGPU where the browser has an adapter, else the
   * CPU, unless given. */
  device?: Device;
  /** Download progress in bytes (total 0 when the server sends no
   * length). A visit after the first loads from the browser's cache. */
  onProgress?: (loaded: number, total: number) => void;
}

/** An audio or video file's sound as 16 kHz mono samples, its channels
 * averaged: what the recognizer reads. */
export async function decodeAudio(audio: Blob | ArrayBuffer): Promise<Float32Array> {
  // decodeAudioData takes the buffer over, so it gets its own copy
  const data = audio instanceof Blob ? await audio.arrayBuffer() : audio.slice(0);
  const buf = await new OfflineAudioContext(1, 1, SR).decodeAudioData(data);
  const out = new Float32Array(buf.length);
  for (let c = 0; c < buf.numberOfChannels; c++) {
    const ch = buf.getChannelData(c);
    for (let i = 0; i < out.length; i++) out[i] += ch[i];
  }
  if (buf.numberOfChannels > 1) for (let i = 0; i < out.length; i++) out[i] /= buf.numberOfChannels;
  return out;
}

class Failure extends Error {
  constructor(m: { name: string; message: string }) {
    super(m.message);
    this.name = m.name;
  }
}

interface Job {
  resolve(t: Transcript): void;
  reject(e: unknown): void;
  options: TranscribeOptions;
}

/** The model, loaded in a worker. */
export class Recognizer {
  private next = 0;
  private readonly waiting = new Map<number, Job>();

  /** @internal */
  constructor(
    private readonly worker: Worker,
    /** Where the model runs: "webgpu" or "cpu". */
    readonly device: Device,
  ) {
    worker.addEventListener("message", ({ data }: MessageEvent<FromWorker>) => {
      if (!("id" in data) || data.id === undefined) return;
      const job = this.waiting.get(data.id);
      if (!job) return;
      if (data.type === "progress") return job.options.onProgress?.(data.done, data.total);
      this.waiting.delete(data.id);
      if (data.type === "result") job.resolve(data.transcript);
      else if (data.type === "error") job.reject(new Failure(data));
    });
    // The worker failed outside a transcription: none waiting will hear back.
    worker.addEventListener("error", (e) => this.stop(new Error(e.message || "The model's worker stopped")));
  }

  /** An audio or video file, or 16 kHz mono samples -> the transcript,
   * each word and syllable with its start and end in seconds. Recordings
   * longer than 30 seconds are cut at pauses and read piece by piece;
   * onProgress hears of each piece. */
  async transcribe(audio: Blob | ArrayBuffer | Float32Array, options: TranscribeOptions = {}): Promise<Transcript> {
    const { signal, boost, boostScore } = options;
    signal?.throwIfAborted();
    const wav = audio instanceof Float32Array ? audio.slice() : await decodeAudio(audio);
    signal?.throwIfAborted();
    const id = this.next++;
    return new Promise<Transcript>((resolve, reject) => {
      const abort = () => {
        if (!this.waiting.delete(id)) return;
        this.post({ type: "cancel", id });
        reject(signal!.reason);
      };
      const settle = <T>(then: (v: T) => void) => (v: T) => {
        signal?.removeEventListener("abort", abort);
        then(v);
      };
      this.waiting.set(id, { resolve: settle(resolve), reject: settle(reject), options });
      signal?.addEventListener("abort", abort, { once: true });
      this.post({ type: "transcribe", id, wav, boost, boostScore }, [wav.buffer]);
    });
  }

  /** Stops the worker and frees the model's memory. */
  dispose(): void {
    this.stop(new DOMException("The recognizer was disposed", "AbortError"));
  }

  private stop(e: Error): void {
    this.worker.terminate();
    for (const job of this.waiting.values()) job.reject(e);
    this.waiting.clear();
  }

  private post(m: ToWorker, transfer: Transferable[] = []): void {
    this.worker.postMessage(m, transfer);
  }
}

/** Downloads the model (or reads it from the browser's cache) and starts
 * it in a worker. */
export async function load({ url, device, onProgress }: LoadOptions = {}): Promise<Recognizer> {
  // Fetched and kept by the page, not the worker: a WebKit worker's
  // Cache Storage has been seen to end with the worker.
  const { config, file } = await fetchModel(url, onProgress);
  const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module", name: "poopeyasr" });
  return new Promise((resolve, reject) => {
    const failed = (e: ErrorEvent) => {
      worker.terminate();
      reject(new Error(e.message || "The model's worker could not start"));
    };
    const listen = ({ data }: MessageEvent<FromWorker>) => {
      if (data.type === "ready" || (data.type === "error" && data.id === undefined)) {
        worker.removeEventListener("message", listen);
        worker.removeEventListener("error", failed);
        if (data.type === "ready") resolve(new Recognizer(worker, data.device));
        else {
          worker.terminate();
          reject(new Failure(data));
        }
      }
    };
    worker.addEventListener("message", listen);
    worker.addEventListener("error", failed);
    worker.postMessage({ type: "load", config, file, device } satisfies ToWorker, [file]);
  });
}
