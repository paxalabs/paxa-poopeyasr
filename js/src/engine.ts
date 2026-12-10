// The recognizer over a backend, as the Python package's api.py reads a
// recording: cut at pauses into pieces of at most 30 seconds, each piece
// read whole, its last syllable ended where its speech ends. It runs
// wherever the backend does: a browser worker, Bun, Deno or Node.

import { Boost, SCORE, Search } from "./boost.ts";
import { Cpu } from "./cpu.ts";
import { Gpu } from "./gpu.ts";
import { cutPoints, endAtSpeech } from "./levels.ts";
import { mel, SR } from "./mel.ts";
import { places, type Backend, type Matrix } from "./net.ts";
import { Stream } from "./stream.ts";
import { tidy, words } from "./subtitles.ts";
import { best, round2, text, type Timed } from "./text.ts";
import { readWeights, type Config, type Weights } from "./weights.ts";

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

const aborted = (signal?: AbortSignal) => signal?.reason ?? new DOMException("The transcription was cancelled", "AbortError");

/** The model on a device, ready to transcribe. */
export class Engine {
  private constructor(
    private readonly weights: Weights,
    private backend: Backend<Matrix>,
    private dev: Device,
  ) {}

  /** The model from its config.json and safetensors file, on `device`:
   * WebGPU where there is a hardware adapter, else the CPU, unless given. */
  static async create(config: Config, file: ArrayBuffer, device?: Device): Promise<Engine> {
    const weights = readWeights(config, file);
    if (device !== "cpu") {
      const gpu = await Gpu.create(weights);
      if (gpu) return new Engine(weights, gpu, "webgpu");
      if (device === "webgpu") throw new Error("This environment has no hardware WebGPU adapter");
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
      await this.leaveGpu();
      return this.read(wav, options);
    }
  }

  /** A live stream (stream.ts): feed() it 16 kHz mono samples as they
   * come. A WebGPU failure ends it and moves the model to the CPU for
   * the streams and recordings after it. */
  stream(options: Pick<TranscribeOptions, "boost" | "boostScore"> = {}): Stream {
    const bst = this.boost(options);
    return new Stream(this.backend, this.weights, bst && new Search(bst), () => this.leaveGpu());
  }

  /** Frees the device's memory. */
  dispose(): void {
    if (this.backend instanceof Gpu) this.backend.destroy();
  }

  private async leaveGpu(): Promise<void> {
    if (this.dev !== "webgpu") return;
    this.dispose();
    this.dev = "cpu";
    this.backend = await Cpu.create(this.weights);
  }

  /** The boost words of a transcription's options, or null when they
   * list none. */
  private boost({ boost, boostScore = SCORE }: TranscribeOptions): Boost | null {
    const listed = boost && (Array.isArray(boost) ? boost.length : Object.keys(boost).length);
    return listed ? new Boost(boost!, this.weights.config.chars, boostScore) : null;
  }

  private async read(wav: Float32Array, options: TranscribeOptions) {
    const { onProgress, signal } = options;
    const { chars, nch } = this.weights.config;
    const bst = this.boost(options);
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
