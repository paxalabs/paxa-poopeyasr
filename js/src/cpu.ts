// The network's operations on the CPU: the kernels of wasm/kernels.c in
// WebAssembly SIMD, over matrices in the module's memory.

import { KERNELS } from "./kernels.ts";
import type { Backend, Matrix, Part, Span } from "./net.ts";
import type { Conv1d, Conv2d, Linear, Norm, Weights } from "./weights.ts";

export interface CpuMatrix extends Matrix {
  /** The byte address of row 0. */
  ptr: number;
}

interface Kernels {
  __heap_base: WebAssembly.Global;
  linear8(...a: number[]): void;
  linear32(...a: number[]): void;
  norm(...a: number[]): void;
  attention(...a: number[]): void;
  conv_gelu(...a: number[]): void;
  front(...a: number[]): void;
}

const PAGE = 65536;
const align = (bytes: number) => Math.max(16, Math.ceil(bytes / 16) * 16);

/** The kernels with the weights in their memory. */
export class Cpu implements Backend<CpuMatrix> {
  private readonly at = new WeakMap<object, number>();
  // Free ranges [address, bytes] in address order, below top.
  private readonly holes: [number, number][] = [];
  private top: number;

  private constructor(
    private readonly memory: WebAssembly.Memory,
    private readonly k: Kernels,
    weights: Weights,
  ) {
    this.top = align(k.__heap_base.value as number);
    const put = (key: object, data: Int8Array | Float32Array) => {
      const ptr = this.alloc(data.byteLength);
      new Uint8Array(this.memory.buffer, ptr, data.byteLength).set(
        new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
      );
      this.at.set(key, ptr);
    };
    const blocks = [...weights.fblocks, ...weights.bblocks, ...weights.cblocks];
    const linears = [weights.proj, ...weights.cut, weights.q, weights.toB, weights.cproj, weights.ch];
    for (const l of [...linears, ...blocks.flatMap((b) => [b.qkv, b.o, b.f1, b.f2])]) {
      put(l.q ?? l.w!, l.q ?? l.w!);
      put(l.bias, l.bias);
      if (l.scale) put(l.scale, l.scale);
    }
    for (const n of [weights.fnorm, weights.bnorm, weights.cnorm, ...blocks.flatMap((b) => [b.n1, b.n2])]) {
      if (n.weight.length % 4) throw new Error("A norm's width is not a multiple of 4");
      put(n.weight, n.weight);
      put(n.bias, n.bias);
    }
    const { c1, c2 } = weights;
    put(c1.weight, c1.weight);
    put(c1.bias, c1.bias);
    // [out][288] -> [288][out]
    const w2t = new Float32Array(c2.weight.length);
    for (let o = 0; o < c2.out; o++) for (let i = 0; i < 288; i++) w2t[i * c2.out + o] = c2.weight[o * 288 + i];
    put(c2.weight, w2t);
    put(c2.bias, c2.bias);
    for (const c of [weights.pos, weights.bpos]) {
      // [out][in][tap] -> [group][tap][in][out rounded up to 16]
      const per = c.channels / c.groups;
      const per16 = Math.ceil(per / 16) * 16;
      if (per % 4) throw new Error("A convolution group's width is not a multiple of 4");
      const t = new Float32Array(c.groups * c.size * per * per16);
      for (let g = 0; g < c.groups; g++) {
        for (let o = 0; o < per; o++) {
          for (let i = 0; i < per; i++) {
            for (let k = 0; k < c.size; k++) {
              t[((g * c.size + k) * per + i) * per16 + o] = c.weight[((g * per + o) * per + i) * c.size + k];
            }
          }
        }
      }
      put(c.weight, t);
      put(c.bias, c.bias);
    }
  }

  static async create(weights: Weights): Promise<Cpu> {
    const memory = new WebAssembly.Memory({ initial: 16 });
    const bytes = Uint8Array.from(atob(KERNELS), (c) => c.charCodeAt(0));
    const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });
    return new Cpu(memory, instance.exports as unknown as Kernels, weights);
  }

  private alloc(bytes: number): number {
    const size = align(bytes);
    const i = this.holes.findIndex(([, n]) => n >= size);
    if (i >= 0) {
      const [ptr, n] = this.holes[i];
      if (n === size) this.holes.splice(i, 1);
      else this.holes[i] = [ptr + size, n - size];
      return ptr;
    }
    const ptr = this.top;
    this.top += size;
    const short = this.top - this.memory.buffer.byteLength;
    if (short > 0) this.memory.grow(Math.ceil(short / PAGE));
    return ptr;
  }

  private release(ptr: number, bytes: number): void {
    let start = ptr;
    let size = align(bytes);
    let i = this.holes.findIndex(([a]) => a > ptr);
    if (i < 0) i = this.holes.length;
    const before = this.holes[i - 1];
    if (before && before[0] + before[1] === start) {
      start = before[0];
      size += before[1];
      this.holes.splice(--i, 1);
    }
    const after = this.holes[i];
    if (after && start + size === after[0]) {
      size += after[1];
      this.holes.splice(i, 1);
    }
    if (start + size === this.top) this.top = start;
    else this.holes.splice(i, 0, [start, size]);
  }

  /** Runs with a scratch of `bytes`, then frees it. */
  private scratch(bytes: number, run: (ptr: number) => void): void {
    const ptr = this.alloc(bytes);
    run(ptr);
    this.release(ptr, bytes);
  }

  private weight(key: object): number {
    const ptr = this.at.get(key);
    if (ptr === undefined) throw new Error("A weight is not in the CPU backend's memory");
    return ptr;
  }

  private output(rows: number, cols: number): CpuMatrix {
    return { rows, cols, ptr: this.alloc(rows * cols * 4) };
  }

  private view(x: CpuMatrix): Float32Array {
    return new Float32Array(this.memory.buffer, x.ptr, x.rows * x.cols);
  }

  upload(data: Float32Array, rows: number, cols: number): CpuMatrix {
    const m = this.output(rows, cols);
    this.view(m).set(data);
    return m;
  }

  async download(x: CpuMatrix): Promise<Float32Array> {
    return this.view(x).slice();
  }

  front(mel: Float32Array, rows: number, olen: number, c1: Conv2d, c2: Conv2d): CpuMatrix {
    const x = this.upload(mel, rows, 128);
    const y = this.output(olen, 1024);
    this.scratch((olen * 2048 + 32 * 288) * 4, (s) =>
      this.k.front(x.ptr, rows, olen, this.weight(c1.weight), this.weight(c1.bias), this.weight(c2.weight),
        this.weight(c2.bias), y.ptr, s),
    );
    this.free(x);
    return y;
  }

  linear(x: CpuMatrix, l: Linear, gelu = false, residual?: CpuMatrix): CpuMatrix {
    const y = this.output(x.rows, l.out);
    const [w, b, r, g] = [this.weight(l.q ?? l.w!), this.weight(l.bias), residual?.ptr ?? 0, gelu ? 1 : 0];
    this.scratch(l.in * 64, (s) => {
      if (l.scale) this.k.linear8(x.ptr, x.rows, l.in, l.out, w, this.weight(l.scale), b, r, g, y.ptr, s);
      else this.k.linear32(x.ptr, x.rows, l.in, l.out, w, b, r, g, y.ptr, s);
    });
    return y;
  }

  norm(x: CpuMatrix, { weight, bias }: Norm): CpuMatrix {
    const y = this.output(x.rows, x.cols);
    this.k.norm(x.ptr, x.rows, x.cols, this.weight(weight), this.weight(bias), y.ptr);
    return y;
  }

  attention(qkv: CpuMatrix, heads: number, from = 0, lo?: Int32Array): CpuMatrix {
    const t = qkv.rows;
    const d = qkv.cols / 3;
    const y = this.output(t - from, d);
    const t16 = Math.ceil(t / 16) * 16;
    const at = lo ? this.alloc(lo.byteLength) : 0;
    if (lo) new Int32Array(this.memory.buffer, at, lo.length).set(lo);
    this.scratch((d / heads + 64) * t16 * 4, (s) => this.k.attention(qkv.ptr, t, d, heads, from, at, y.ptr, s));
    if (lo) this.release(at, lo.byteLength);
    return y;
  }

  join(parts: Part<CpuMatrix>[]): CpuMatrix {
    const y = this.output(parts.reduce((n, [, r0, r1]) => n + r1 - r0, 0), parts[0][0].cols);
    const to = this.view(y);
    let at = 0;
    for (const [x, r0, r1] of parts) {
      to.set(this.view(x).subarray(r0 * x.cols, r1 * x.cols), at);
      at += (r1 - r0) * x.cols;
    }
    return y;
  }

  convGelu(x: CpuMatrix, { channels, groups, size, weight, bias }: Conv1d, left: number): CpuMatrix {
    const y = this.output(x.rows, channels);
    const per16 = Math.ceil(channels / groups / 16) * 16;
    this.scratch(x.rows * per16 * 4, (s) =>
      this.k.conv_gelu(x.ptr, x.rows, channels, groups, size, left, this.weight(weight), this.weight(bias), y.ptr, s),
    );
    return y;
  }

  pairs(x: CpuMatrix): CpuMatrix {
    const y = this.output(x.rows, 2 * x.cols);
    const [from, to] = [this.view(x), this.view(y)];
    for (let t = 0; t < x.rows; t++) {
      to.set(from.subarray(t * x.cols, Math.min(t + 2, x.rows) * x.cols), t * 2 * x.cols);
    }
    to.fill(0, (x.rows * 2 - 1) * x.cols);
    return y;
  }

  pool(x: CpuMatrix, w: CpuMatrix, spans: Span[]): CpuMatrix {
    const d = x.cols;
    const nq = w.cols;
    const y = this.output(spans.length, nq * d);
    const [h, a, out] = [this.view(x), this.view(w), this.view(y).fill(0)];
    spans.forEach(([f0, f1], j) => {
      for (let q = 0; q < nq; q++) {
        let top = -Infinity;
        for (let t = f0; t < f1; t++) top = Math.max(top, a[t * nq + q]);
        let sum = 0;
        for (let t = f0; t < f1; t++) sum += Math.exp(a[t * nq + q] - top);
        const at = (j * nq + q) * d;
        for (let t = f0; t < f1; t++) {
          const p = Math.exp(a[t * nq + q] - top) / sum;
          for (let i = 0; i < d; i++) out[at + i] += p * h[t * d + i];
        }
      }
    });
    return y;
  }

  expand(x: CpuMatrix, slot: Int32Array, place: Int32Array, rep: Float32Array): CpuMatrix {
    const d = x.cols;
    const y = this.output(slot.length, d);
    const [from, to] = [this.view(x), this.view(y)];
    for (let i = 0; i < slot.length; i++) {
      for (let c = 0; c < d; c++) to[i * d + c] = from[slot[i] * d + c] + rep[place[i] * d + c];
    }
    return y;
  }

  free(...xs: CpuMatrix[]): void {
    for (const x of xs) this.release(x.ptr, x.rows * x.cols * 4);
  }
}
