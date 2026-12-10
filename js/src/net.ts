// The network's forward pass over a backend (the CPU or WebGPU), as the
// Python package's infer.py runs a whole clip: the frame net, the
// syllable cuts, then each syllable read into a few character places.
// stream.ts runs the same parts a chunk at a time.

import type { Block, Conv1d, Conv2d, Linear, Norm, Weights } from "./weights.ts";

/** Row-major [rows][cols] float32 matrices living on a backend. */
export interface Matrix {
  rows: number;
  cols: number;
}

export interface Backend<M extends Matrix = Matrix> {
  upload(data: Float32Array, rows: number, cols: number): M;
  download(x: M): Promise<Float32Array>;
  /** The convolutions before the frame net: mel rows [rows][128] -> the
   * frames 0 .. olen - 1 [olen][32 x 32], channel-major. */
  front(mel: Float32Array, rows: number, olen: number, c1: Conv2d, c2: Conv2d): M;
  /** x W^T + b, then GELU when asked, then plus `residual`. */
  linear(x: M, layer: Linear, gelu?: boolean, residual?: M): M;
  norm(x: M, layer: Norm): M;
  /** Attention: qkv [rows][3 d] -> [rows - from][d], the queries being
   * rows from on. Query from + r reads the keys from lo[r] on (every key
   * without lo). */
  attention(qkv: M, heads: number, from?: number, lo?: Int32Array): M;
  /** Each part's rows, one part after another. */
  join(parts: Part<M>[]): M;
  /** x + GELU(conv(x)) over time, `left` frames of zeros before. */
  convGelu(x: M, layer: Conv1d, left: number): M;
  /** Each row beside the next one (zeros after the last): [rows][2 cols]. */
  pairs(x: M): M;
  /** Each span's rows of x averaged by the softmax over the span of each
   * column of w: [spans][w.cols x x.cols]. */
  pool(x: M, w: M, spans: Span[]): M;
  /** Row i: x's row slot[i] plus rep's row place[i]. */
  expand(x: M, slot: Int32Array, place: Int32Array, rep: Float32Array): M;
  free(...xs: M[]): void;
}

/** One syllable's frames, start inclusive and end exclusive. */
export type Span = [number, number];

/** Rows r0 .. r1 - 1 of a matrix. */
export type Part<M extends Matrix = Matrix> = [M, number, number];

export interface Places {
  /** [places][nch + 1] character logits. */
  logits: Float32Array;
  /** The syllable each place is in. */
  slot: Int32Array;
  spans: Span[];
}

/** A transformer block over x. With past (the q, k, v rows of earlier
 * frames), x's rows also read past's keys, each from lo[r] on; then
 * x's own q, k, v rows are returned beside the output, unfreed. */
export function block<M extends Matrix>(
  b: Backend<M>,
  x: M,
  layer: Block,
  past?: M,
  lo?: Int32Array,
): { out: M; qkv: M } {
  const y = b.norm(x, layer.n1);
  const qkv = b.linear(y, layer.qkv);
  const keys = past ? b.join([[past, 0, past.rows], [qkv, 0, qkv.rows]]) : qkv;
  const a = b.attention(keys, layer.heads, past?.rows ?? 0, lo);
  const x2 = b.linear(a, layer.o, false, x);
  const y2 = b.norm(x2, layer.n2);
  const f = b.linear(y2, layer.f1, true);
  const out = b.linear(f, layer.f2, false, x2);
  b.free(y, a, y2, f);
  if (past) b.free(keys);
  return { out, qkv };
}

function blocks<M extends Matrix>(b: Backend<M>, x: M, layers: Block[]): M {
  for (const layer of layers) {
    const { out, qkv } = block(b, x, layer);
    b.free(x, qkv);
    x = out;
  }
  return x;
}

/** A clip's mel rows (n of them sound) -> each place's character logits,
 * the syllable it is in, and each syllable's frames; null when the clip
 * holds fewer than two rows of sound. */
export async function places<M extends Matrix>(
  b: Backend<M>,
  w: Weights,
  mel: Float32Array,
  rows: number,
  n: number,
): Promise<Places | null> {
  if (n < 2) return null;
  const olen = Math.floor((n - 1) / 2) + 1;

  // The frame net. Frames from olen on never reach an earlier frame:
  // the convolutions see them zeroed, the position convolution looks
  // back only, and attention leaves them out.
  const fr = b.front(mel, rows, olen, w.c1, w.c2);
  const p0 = b.linear(fr, w.proj);
  const p1 = b.convGelu(p0, w.pos, w.pos.size - 1);
  b.free(fr, p0);
  const hb = blocks(b, p1, w.fblocks);
  const h = b.norm(hb, w.fnorm);
  b.free(hb);

  // A syllable ends where the whole clip's logit is above 0.
  const cut = await cuts(b, w, h);
  const ends: number[] = [];
  for (let t = 0; t < olen; t++) if (cut[t * 2] > 0) ends.push(t);
  if (!ends.length) ends.push(olen - 1);
  const k = ends.length;
  const spans: Span[] = ends.map((e, j) => [j ? ends[j - 1] + 1 : 0, j < k - 1 ? e + 1 : olen]);
  const read = await syllables(b, w, h, spans);
  b.free(h);
  return { ...read, spans };
}

/** The cut's two logits for each frame of h, read beside the next one's
 * (zeros after the last): [rows][2], the first for a whole clip, the
 * second for a stream. */
export async function cuts<M extends Matrix>(b: Backend<M>, w: Weights, h: M): Promise<Float32Array> {
  let c = b.pairs(h);
  w.cut.forEach((layer, i) => {
    const next = b.linear(c, layer, i < w.cut.length - 1);
    b.free(c);
    c = next;
  });
  const out = await b.download(c);
  b.free(c);
  return out;
}

/** Frame states h and the syllables' frames (rows of h) -> each place's
 * character logits and the syllable it is in. */
export async function syllables<M extends Matrix>(
  b: Backend<M>,
  w: Weights,
  h: M,
  spans: Span[],
): Promise<Omit<Places, "spans">> {
  const { db, up, upmax, nch } = w.config;
  const k = spans.length;
  const frames = spans.map(([f0, f1]) => f1 - f0);
  const dur = new Float32Array(k * db);
  frames.forEach((nf, j) => dur.set(w.dur.subarray(Math.min(nf, 63) * db, (Math.min(nf, 63) + 1) * db), j * db));
  // Each syllable is read into up + 2 per 12 frames places, upmax at most.
  const count = frames.map((nf) => Math.min(up + 2 * Math.floor(nf / 12), upmax));
  const total = count.reduce((a, v) => a + v, 0);
  const slot = new Int32Array(total);
  const place = new Int32Array(total);
  let at = 0;
  count.forEach((nc, j) => {
    for (let r = 0; r < nc; r++, at++) {
      slot[at] = j;
      place[at] = r;
    }
  });

  // The syllable net: each syllable's frames pooled by nq softmax
  // queries, plus the embedding of its length.
  const wq = b.linear(h, w.q);
  const pooled = b.pool(h, wq, spans);
  b.free(wq);
  const du = b.upload(dur, k, db);
  const z0 = b.linear(pooled, w.toB, false, du);
  b.free(pooled, du);
  const z1 = b.convGelu(z0, w.bpos, (w.bpos.size - 1) / 2);
  b.free(z0);
  const zb = blocks(b, z1, w.bblocks);
  const zn = b.norm(zb, w.bnorm);
  const zp = b.linear(zn, w.cproj);
  b.free(zb, zn);

  // The character net over every place.
  const pl = b.expand(zp, slot, place, w.rep);
  b.free(zp);
  const pb = blocks(b, pl, w.cblocks);
  const pn = b.norm(pb, w.cnorm);
  const lg = b.linear(pn, w.ch);
  b.free(pb, pn);
  const logits = await b.download(lg);
  b.free(lg);
  if (logits.length !== total * (nch + 1)) throw new Error("The character head gave the wrong shape");
  return { logits, slot };
}
