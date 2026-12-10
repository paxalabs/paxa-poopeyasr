// The recognizer over a backend, as the Python package's api.py reads a
// recording: cut at pauses into pieces of at most 30 seconds, each piece
// read whole, its last syllable ended where its speech ends. It runs
// wherever the backend does: a browser worker, Bun, Deno or Node.

import { Boost, SCORE, Search } from "./boost.ts";
import { Cpu } from "./cpu.ts";
import { Gpu } from "./gpu.ts";
import { mel, SR } from "./mel.ts";
import { places, type Backend, type Matrix } from "./net.ts";
import { tidy, words } from "./subtitles.ts";
import { best, round2, text, type Timed } from "./text.ts";
import { readWeights, type Config, type Weights } from "./weights.ts";

// The longest clip the model was trained and tested on, in seconds.
const MAX_S = 30.0;
// A long recording is cut at its quietest point between MIN_S and MAX_S
// into each piece.
const MIN_S = 15.0;

export type Device = "webgpu" | "cpu";

export interface Transcript {
  text: string;
  words: Timed[];
  syllables: Timed[];
}

export interface TranscribeOptions {
  /** Words to favour, such as names and terms: a list, or a record word
   * -> score. */
  boost?: string[] | Record<string, number>;
  /** What each character of a listed boost word is worth; 2 unless given. */
  boostScore?: number;
  /** Called after each piece of up to 30 seconds is read. */
  onProgress?: (done: number, total: number) => void;
  signal?: AbortSignal;
}

/** Root mean square of each whole window of `hop` samples. */
function levels(x: Float32Array, hop: number): Float32Array {
  const e = new Float32Array(Math.floor(x.length / hop));
  for (let w = 0; w < e.length; w++) {
    let s = 0;
    for (let i = w * hop; i < (w + 1) * hop; i++) s += x[i] * x[i];
    e[w] = Math.sqrt(s / hop);
  }
  return e;
}

/** Sample positions [0, ..., wav.length] that cut a long recording into
 * pieces of at most maxS seconds, each cut at the quietest winS window
 * between minS and maxS into its piece. */
export function cutPoints(wav: Float32Array, maxS = MAX_S, minS = MIN_S, winS = 0.1): number[] {
  const n = wav.length;
  const hop = Math.trunc(SR * winS);
  const cuts = [0];
  while (n - cuts[cuts.length - 1] > maxS * SR) {
    const at = cuts[cuts.length - 1];
    const a = at + Math.trunc(minS * SR);
    const b = at + Math.trunc(maxS * SR) - hop;
    const e = levels(wav.subarray(a, b - ((b - a) % hop)), hop);
    let quiet = 0;
    for (let i = 1; i < e.length; i++) if (e[i] < e[quiet]) quiet = i;
    cuts.push(a + quiet * hop + Math.floor(hop / 2));
  }
  return [...cuts, n];
}

/** numpy's percentile with linear interpolation. */
function percentile(x: Float32Array, q: number): number {
  const s = Float64Array.from(x).sort();
  const at = (q / 100) * (s.length - 1);
  const lo = Math.floor(at);
  const t = at - lo;
  const [a, b] = [s[lo], s[Math.min(lo + 1, s.length - 1)]];
  return t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t;
}

/** The time (seconds) speech stops in wav between start and end: holdS
 * after the last winS window louder than halfway (in dB) between the
 * recording's quiet and the loudest window from start to end. The quiet
 * is the 10th percentile of the 30 s before end, digital silence left
 * out; the bar is at least 6 dB above it and at most 40 dB under the
 * loudest. */
export function speechEnd(wav: Float32Array, start: number, end: number, winS = 0.02, holdS = 0.1): number {
  const hop = Math.trunc(SR * winS);
  const level = (a: number, b: number) =>
    levels(wav.subarray(Math.max(0, Math.trunc(a * SR)), Math.max(0, Math.trunc(b * SR))), hop);
  const e = level(start, end);
  let top = 0;
  for (const v of e) top = Math.max(top, v);
  if (e.length < 2 || !top) return end;
  // digital silence (padding) is not the room's quiet
  const ctx = level(end - 30, end).filter((v) => v > 1e-6);
  const quiet = ctx.length ? percentile(ctx, 10) : 0;
  const bar = Math.max(top * 0.01, 2 * quiet, Math.sqrt(top * quiet));
  let loud = -1;
  for (let i = 0; i < e.length; i++) if (e[i] >= bar) loud = i;
  // nothing stands out from the quiet: leave the end as it is
  if (loud < 0) return end;
  return Math.min(end, round2(start + (loud + 1) * winS + holdS));
}

/** The model's last syllable runs to the end of the audio: end it where
 * its speech ends. */
function endAtSpeech(syl: Timed[], wav: Float32Array): Timed[] {
  if (!syl.length) return syl;
  const last = syl[syl.length - 1];
  return [...syl.slice(0, -1), { ...last, end: speechEnd(wav, last.start, last.end) }];
}

const aborted = (signal?: AbortSignal) => signal?.reason ?? new DOMException("The transcription was cancelled", "AbortError");

/** The model on a device, ready to transcribe. */
export class Engine {
  private constructor(
    private readonly weights: Weights,
    private backend: Backend<Matrix>,
    private dev: Device,
  ) {}

  /** The model from its config.json and safetensors file, on `device`:
   * WebGPU where there is an adapter, else the CPU, unless given. */
  static async create(config: Config, file: ArrayBuffer, device?: Device): Promise<Engine> {
    const weights = readWeights(config, file);
    if (device !== "cpu") {
      const gpu = await Gpu.create(weights);
      if (gpu) return new Engine(weights, gpu, "webgpu");
      if (device === "webgpu") throw new Error("This environment has no WebGPU adapter");
    }
    return new Engine(weights, await Cpu.create(weights), "cpu");
  }

  /** Where the model runs: "webgpu" or "cpu". */
  get device(): Device {
    return this.dev;
  }

  /** 16 kHz mono samples -> the transcript, each word and syllable with
   * its start and end in seconds. Recordings longer than 30 seconds are
   * cut at pauses and read piece by piece. A WebGPU failure moves the
   * model to the CPU and reads the recording again. */
  async transcribe(wav: Float32Array, options: TranscribeOptions = {}): Promise<Transcript> {
    try {
      return await this.read(wav, options);
    } catch (e) {
      if (this.dev !== "webgpu" || options.signal?.aborted) throw e;
      this.dispose();
      this.backend = await Cpu.create(this.weights);
      this.dev = "cpu";
      return this.read(wav, options);
    }
  }

  /** Frees the device's memory. */
  dispose(): void {
    if (this.backend instanceof Gpu) this.backend.destroy();
  }

  private async read(wav: Float32Array, { boost, boostScore = SCORE, onProgress, signal }: TranscribeOptions) {
    const { chars, nch } = this.weights.config;
    const listed = boost && (Array.isArray(boost) ? boost.length : Object.keys(boost).length);
    const bst = listed ? new Boost(boost!, chars, boostScore) : null;
    const cuts = cutPoints(wav);
    const texts: string[] = [];
    const syl: Timed[] = [];
    for (let i = 0; i + 1 < cuts.length; i++) {
      if (signal?.aborted) throw aborted(signal);
      const [a, b] = [cuts[i], cuts[i + 1]];
      const piece = wav.subarray(a, b);
      const m = mel(piece);
      const p = await places(this.backend, this.weights, m.x, m.rows, m.n);
      let r: { text: string; syllables: Timed[] } = { text: "", syllables: [] };
      if (p && bst) {
        const search = new Search(bst);
        search.extend(p.logits, nch + 1);
        r = text(chars, search.path(), p.slot, p.spans);
      } else if (p) {
        r = text(chars, best(p.logits, nch + 1), p.slot, p.spans);
      }
      if (r.text) texts.push(r.text.trim());
      // a piece's last frame may reach past its cut
      const [t0, t1] = [a / SR, b / SR];
      for (const s of endAtSpeech(r.syllables, piece)) {
        syl.push({ start: round2(Math.min(s.start + t0, t1)), end: round2(Math.min(s.end + t0, t1)), text: s.text });
      }
      onProgress?.(i + 1, cuts.length - 1);
      // lets a waiting cancel in before the next piece
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    const tidied = tidy(syl);
    return { text: texts.join(" "), words: words({ syllables: tidied }), syllables: tidied };
  }
}
