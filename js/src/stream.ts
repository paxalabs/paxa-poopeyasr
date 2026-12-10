// A live stream, read as the Python package's infer.py Stream reads one:
// 640 ms chunks, each through the frame net twice (when it arrives, and
// again with the chunk after it, over the q, k and v of the 12 chunks
// before), the syllables cut on the states of that moment, and the
// syllables heard in a chunk read with the 8 before them and final one
// chunk later. api.py's _Boosted picks the characters with the boost
// words, and its Live keeps the words. What a stream holds is bounded:
// the last minute of sound, and the frames the next reading looks back
// to. A syllable is read from its last CAP frames, where infer.py reads
// all of one that a long pause began: its transcripts were the same with
// caps down to 64 frames on the recordings compared.

import type { Search } from "./boost.ts";
import type { Transcript } from "./engine.ts";
import { endAtSpeech } from "./levels.ts";
import { HOP, melRows, NFFT, NMEL, SR } from "./mel.ts";
import { block, cuts, syllables, type Backend, type Matrix, type Part, type Span } from "./net.ts";
import { spans, tidy, word } from "./subtitles.ts";
import { best, text, type Timed } from "./text.ts";
import type { Weights } from "./weights.ts";

// A chunk's frames read the keys of the BACK chunks before their own.
const BACK = 12;
// The syllables heard in a chunk are read with the SLOTS before them.
const SLOTS = 8;
// Words more than OPEN syllables back are kept, not split again.
const OPEN = 50;
// The most 20 ms frames a syllable is read from: past the 63 its length
// embedding tells apart and the 36 that give it the most places.
const CAP = 250;
// The sound held: speechEnd reads the 30 s before the end, and a pause
// can put the last syllable's start further back.
const KEEP = 60 * SR;
// The features' frames reach this many samples either side of their own.
const HALF = NFFT / 2;

/** A live stream: feed() it 16 kHz mono samples as they come, for the
 * transcript made final so far (the same object until its text
 * changes); finish() for all of it. Calls run one at a time, in the
 * order made. */
export class Stream {
  private readonly ch: number;
  // the sound: samples off .. n - 1, the first at wav[0]
  private wav = new Float32Array(5 * SR);
  private off = 0;
  private n = 0;
  private done = false;
  // the log mel rows from row m0 on, unscaled, and the loudest value so far
  private mel = new Float32Array(0);
  private m0 = 0;
  private peak = -1e9;
  // the next chunk to read
  private s = 0;
  // the front's outputs before the next chunk, which its positions read
  private proj: Matrix | null = null;
  // each frame block's q, k and v of the final frames from frame cf on
  private readonly cache: (Matrix | null)[];
  private cf = 0;
  // the final frame states of each chunk the next reading looks back to
  private readonly states = new Map<number, Matrix>();
  // the frames that end a syllable, those before the last reading's
  // first verdict final
  private readonly ends: number[] = [];
  private readonly tokens: number[] = [];
  private readonly slots: number[] = [];
  private readonly spans: Span[] = [];
  // the words kept, and the syllable after them
  private readonly kept: Timed[] = [];
  private k = 0;
  private result: Transcript = { text: "", words: [], syllables: [] };
  private closed = false;
  private last: Promise<unknown> = Promise.resolve();

  /** failed runs after a call fails, before it throws. */
  constructor(
    private readonly b: Backend<Matrix>,
    private readonly w: Weights,
    private readonly search: Search | null,
    private readonly failed: () => Promise<void>,
  ) {
    this.ch = w.config.chunk_ms / 20;
    this.cache = w.fblocks.map(() => null);
  }

  /** 16 kHz mono samples -> the transcript made final so far. */
  feed(samples: Float32Array): Promise<Transcript> {
    return this.run(async () => {
      this.append(samples);
      const before = this.s;
      // chunk s is read once its frames' features are whole: frames up
      // to u1 - 1 look at mel row 2 u1 + 1
      while ((2 * (this.s + 1) * this.ch + 1) * HOP + HALF <= this.n) await this.read((this.s + 1) * this.ch, false);
      if (this.s > before) {
        this.trim();
        const r = this.transcript(this.text());
        if (r.text !== this.result.text) this.result = r;
      }
      return this.result;
    });
  }

  /** The whole transcript; the stream ends. */
  finish(): Promise<Transcript> {
    return this.run(async () => {
      this.done = true;
      const n = Math.floor(this.n / HOP);
      const olen = n >= 2 ? Math.floor((n - 1) / 2) + 1 : 0;
      const chunks = olen ? Math.floor((olen - 1) / this.ch) + 1 : 0;
      while (this.s < chunks) await this.read(Math.min((this.s + 1) * this.ch, olen), this.s === chunks - 1);
      const { text, syllables } = this.text();
      // the last syllable runs to the end of the sound: it ends where its speech does
      const r = this.transcript({ text, syllables: endAtSpeech(syllables, this.wav.subarray(0, this.n - this.off), this.off) });
      this.close();
      return r;
    });
  }

  /** Frees what the stream holds on the device: it takes no more calls. */
  close(): void {
    if (this.closed) return;
    this.closed = true;
    for (const m of [this.proj, ...this.states.values(), ...this.cache]) if (m) this.b.free(m);
  }

  private run(step: () => Promise<Transcript>): Promise<Transcript> {
    const out = this.last.then(async () => {
      if (this.closed) throw new Error("The stream has ended");
      try {
        return await step();
      } catch (e) {
        this.close();
        await this.failed();
        throw e;
      }
    });
    this.last = out.catch(() => {});
    return out;
  }

  private append(samples: Float32Array): void {
    const held = this.n - this.off;
    if (held + samples.length > this.wav.length) {
      const wav = new Float32Array(Math.max(2 * this.wav.length, held + samples.length));
      wav.set(this.wav.subarray(0, held));
      this.wav = wav;
    }
    this.wav.set(samples, held);
    this.n += samples.length;
  }

  /** Drops the sound before the last KEEP samples and before what the
   * next feature row reads, once 10 s of it has gathered. */
  private trim(): void {
    const from = Math.min(this.n - KEEP, (this.m0 + this.mel.length / NMEL) * HOP - HALF);
    if (from - this.off < 10 * SR) return;
    this.wav.copyWithin(0, from - this.off, this.n - this.off);
    this.off = from;
  }

  /** The features' rows m0 .. upto - 1, floored 8 under the loudest so
   * far (the training's were floored under each clip's loudest), then
   * zero rows to `rows` rows. */
  private features(m0: number, upto: number, rows: number): Float32Array {
    const have = this.m0 + this.mel.length / NMEL;
    if (upto > have) {
      // the sound after the start's reflection; once done, zeros to a
      // whole second and the end's reflection after it
      const whole = Math.ceil(this.n / SR) * SR;
      const fresh = melRows(
        (i) => {
          let j = i - HALF;
          if (j < 0) j = -j;
          else if (this.done && j >= whole) j = 2 * whole - 2 - j;
          return j < this.n ? this.wav[j - this.off] : 0;
        },
        have,
        upto,
      );
      for (const v of fresh) if (v > this.peak) this.peak = v;
      const mel = new Float32Array(this.mel.length + fresh.length);
      mel.set(this.mel);
      mel.set(fresh, this.mel.length);
      this.mel = mel;
    }
    this.mel = this.mel.subarray((m0 - this.m0) * NMEL);
    this.m0 = m0;
    const x = new Float32Array(rows * NMEL);
    const floor = Math.fround(this.peak - 8);
    for (let i = 0; i < (upto - m0) * NMEL; i++) x[i] = (Math.max(this.mel[i], floor) + 4) / 4;
    return x;
  }

  /** Reads chunk s with the frames up to u1 (the stream's end, if last). */
  private async read(u1: number, last: boolean): Promise<void> {
    const { b, w, ch, s } = this;
    const u0 = Math.max(0, (s - 1) * ch);

    // The front for frames u0 .. u1 - 1, from mel row 2 u0 - 4: frames
    // base and base + 1 lack the rows before it and are left out, and
    // frame u1 feeds only the second convolution.
    const m0 = Math.max(0, 2 * u0 - 4);
    const base = m0 / 2;
    const rows = 2 * (u1 + 1) - m0;
    const upto = last ? Math.min(Math.floor(this.n / HOP), 2 * u1 + 2) : 2 * u1 + 2;
    const fr = b.front(this.features(m0, upto, rows), rows, (last ? u1 : u1 + 1) - base, w.c1, w.c2);
    const fu = b.join([[fr, u0 - base, u1 - base]]);
    const p = b.linear(fu, w.proj);
    b.free(fr, fu);

    // The positions look back over the front's outputs before u0.
    const back = w.pos.size - 1;
    const pr = this.proj ? b.join([[this.proj, 0, this.proj.rows], [p, 0, p.rows]]) : p;
    const lo = u0 - (this.proj?.rows ?? 0);
    const pc = b.convGelu(pr, w.pos, back);
    let h = b.join([[pc, u0 - lo, u1 - lo]]);
    if (this.proj) b.free(this.proj);
    const pf = Math.max(0, s * ch - back);
    this.proj = s * ch > pf ? b.join([[pr, pf - lo, s * ch - lo]]) : null;
    b.free(pc, p);
    if (pr !== p) b.free(pr);

    // The frame net: chunk s - 1 read again (its frames final), chunk s
    // for the first time, each frame also reading the cached keys from
    // the BACK chunks before its own on.
    const fin = Math.max(0, Math.min(u1, s * ch) - u0);
    const first = this.cache[0]
      ? Int32Array.from({ length: u1 - u0 }, (_, r) => Math.max(0, (Math.floor((u0 + r) / ch) - BACK) * ch - this.cf))
      : undefined;
    const cf = this.cache[0] ? Math.max(this.cf, (s - BACK) * ch) : u0;
    w.fblocks.forEach((layer, i) => {
      const past = this.cache[i];
      const { out, qkv } = block(b, h, layer, past ?? undefined, first);
      const parts: Part[] = [];
      if (past && cf - this.cf < past.rows) parts.push([past, cf - this.cf, past.rows]);
      if (fin) parts.push([qkv, 0, fin]);
      this.cache[i] = parts.length ? b.join(parts) : null;
      b.free(h, qkv, ...(past ? [past] : []));
      h = out;
    });
    this.cf = cf;
    const hn = b.norm(h, w.fnorm);
    b.free(h);
    if (fin) this.states.set(s - 1, b.join([[hn, 0, fin]]));
    // frames f0 .. f1 - 1: the final states before chunk s, the moment's in it
    const frames = (f0: number, f1: number): Part[] => {
      const parts: Part[] = [];
      for (let t = f0; t < Math.min(f1, s * ch); ) {
        const c = Math.floor(t / ch);
        const end = Math.min(f1, s * ch, (c + 1) * ch);
        parts.push([this.states.get(c)!, t - c * ch, end - c * ch]);
        t = end;
      }
      if (f1 > s * ch) parts.push([hn, Math.max(f0, s * ch) - u0, f1 - u0]);
      return parts;
    };

    // The cut on the states of the moment: the verdicts from the frame
    // before chunk s - 1 on are new (their next frames are), the earlier
    // ones kept. A verdict needs the next frame, so the last waits
    // unless the stream has ended.
    const w0 = Math.max(0, (s - 1) * ch - 1);
    const moment = b.join(frames(w0, u1));
    const cut = await cuts(b, w, moment);
    b.free(moment);
    while (this.ends.length && this.ends[this.ends.length - 1] >= w0) this.ends.pop();
    for (let t = 0; t < u1 - w0; t++) if (cut[2 * t + 1] > 0 && (last || t < u1 - w0 - 1)) this.ends.push(w0 + t);

    // The reading that makes the syllables heard in chunk s - 1 final
    // (all of them at the end): syllables a .. z - 1, read with the
    // SLOTS before them and those after them that have ended.
    const ends = last && !this.ends.length ? [u1 - 1] : this.ends;
    const below = (f: number) => {
      let k = ends.length;
      while (k && ends[k - 1] + 1 >= f) k--;
      return k;
    };
    const m = last ? ends.length : below(u1);
    const a = s ? below((s - 1) * ch) : 0;
    const z = last ? m : s ? below(s * ch) : 0;
    const span = (k: number): Span => [k ? ends[k - 1] + 1 : 0, k < m - 1 || !last ? ends[k] + 1 : u1];
    // the frames a syllable is read from
    const read = (k: number): Span => {
      const [f0, f1] = span(k);
      return [Math.max(f0, f1 - CAP), f1];
    };
    if (z > a) {
      const s0 = Math.max(a - SLOTS, 0);
      const runs: Span[] = [];
      const rel: Span[] = [];
      for (let k = s0, at = 0; k < m; k++) {
        const [f0, f1] = read(k);
        const run = runs[runs.length - 1];
        if (run && run[1] === f0) run[1] = f1;
        else runs.push([f0, f1]);
        rel.push([at, (at += f1 - f0)]);
      }
      const st = b.join(runs.flatMap(([f0, f1]) => frames(f0, f1)));
      const got = await syllables(b, w, st, rel);
      b.free(st);
      let i0 = 0;
      while (i0 < got.slot.length && got.slot[i0] < a - s0) i0++;
      let i1 = i0;
      while (i1 < got.slot.length && got.slot[i1] < z - s0) i1++;
      const classes = w.config.nch + 1;
      const logits = got.logits.subarray(i0 * classes, i1 * classes);
      if (this.search) this.search.extend(logits, classes);
      else this.tokens.push(...best(logits, classes));
      for (let i = i0; i < i1; i++) this.slots.push(got.slot[i] + s0);
      for (let k = a; k < z; k++) this.spans.push(span(k));
    }
    b.free(hn);

    // The next reading looks back to the frame before chunk s, to the
    // SLOTS syllables before its first new one, and to the CAP frames
    // before chunk s of the syllable still open.
    if (!last) {
      const need = Array.from({ length: Math.min(z, SLOTS) }, (_, j) => read(z - 1 - j));
      need.push([Math.max(z ? ends[z - 1] + 1 : 0, s * ch - CAP), Infinity]);
      for (const [c, x] of this.states) {
        if (need.some(([f0, f1]) => f0 < (c + 1) * ch && f1 > c * ch)) continue;
        b.free(x);
        this.states.delete(c);
      }
    }
    this.s = s + 1;
  }

  /** The final places' characters: the text and its syllables. */
  private text(): { text: string; syllables: Timed[] } {
    return text(this.w.config.chars, this.search ? this.search.path() : this.tokens, this.slots, this.spans);
  }

  /** The syllables tidied, with their words: those more than OPEN
   * syllables back kept as they were split. */
  private transcript(r: { text: string; syllables: Timed[] }): Transcript {
    const syl = tidy(r.syllables);
    const fresh = spans(syl, this.k);
    const words = [...this.kept, ...fresh.map(([a, b]) => word(syl, a, b))];
    for (const [a, b] of fresh) {
      if (b > syl.length - OPEN) break;
      this.kept.push(word(syl, a, b));
      this.k = b;
    }
    return { text: r.text, words, syllables: syl };
  }
}
