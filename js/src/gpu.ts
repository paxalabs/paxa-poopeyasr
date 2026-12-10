// The network's operations on WebGPU. Nearly all of the work is one
// matrix product kernel, specialised by how it reads its two inputs and
// writes its output: the linear layers, attention's scores and sums, and
// both convolutions read as products. Every operation of a stage goes
// into one compute pass; a stage ends where the CPU needs its result.

/// <reference types="@webgpu/types" />
import type { Backend, Matrix, Part, Span } from "./net.ts";
import type { Conv1d, Conv2d, Linear, Norm, Weights } from "./weights.ts";

export interface GpuMatrix extends Matrix {
  buf: GPUBuffer;
}

// Most workgroups one dimension of a dispatch may have.
const MAX_GROUPS = 65535;
// A thread an element: element i of 64-thread groups dispatched over x then y.
const FLAT = /* wgsl */ `
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) l: vec3u, @builtin(workgroup_id) g: vec3u) {
  let i = (g.y * ${MAX_GROUPS}u + g.x) * 64u + l.x;
  if (i < p.size) { at(i); }
}`;

const GELU = /* wgsl */ `
fn erf_(x: f32) -> f32 {
  // Abramowitz and Stegun 7.1.26, as wasm/kernels.c computes it
  let a = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return sign(x) * y;
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_(x * 0.70710678118654752)); }
`;

/** A matrix product C [m][n] = sum over k of a(m, k) b(n, k), batched
 * over workgroup z, from WGSL that reads a and b and writes C. */
interface Product {
  /** P's fields after m, n, k. */
  fields: string[];
  bindings: string;
  a: string;
  /** The body of b(n, k), or "int8": W [n][k] as int8, four to a u32. */
  b: string;
  /** Whether consecutive n (not consecutive k) of b are neighbours. */
  bNear?: boolean;
  put: string;
}

// 64 x 64 of C a workgroup and 4 x 4 a thread, k 16 at a time through
// workgroup memory. Rows of 65 words keep the 16 threads that write a
// column of a tile on 16 different banks.
const product = (s: Product) => /* wgsl */ `
${GELU}
struct P { m: u32, n: u32, k: u32, ${s.fields.join(", ")} }
@group(0) @binding(0) var<uniform> p: P;
${s.bindings}
var<workgroup> xs: array<f32, 1040>;   // [16 k][65]: the tile's rows
var<workgroup> ws: array<f32, 1040>;   // [16 k][65]: column c at (c % 4) * 16 + c / 4
var<private> bz: u32;

fn a(m: u32, k: u32) -> f32 { ${s.a} }
${s.b === "int8" ? "" : `fn b(n: u32, k: u32) -> f32 { ${s.b} }`}
fn put(m: u32, n: u32, v: f32) { ${s.put} }
fn out(m: u32, n: u32, v: vec4<f32>) {
  if (m >= p.m) { return; }
  if (n < p.n) { put(m, n, v.x); }
  if (n + 1u < p.n) { put(m, n + 1u, v.y); }
  if (n + 2u < p.n) { put(m, n + 2u, v.z); }
  if (n + 3u < p.n) { put(m, n + 3u, v.w); }
}

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) g: vec3u) {
  bz = g.z;
  let m0 = g.y * 64u;
  let n0 = g.x * 64u;
  var c0 = vec4<f32>();
  var c1 = vec4<f32>();
  var c2 = vec4<f32>();
  var c3 = vec4<f32>();
  for (var k0 = 0u; k0 < p.k; k0 += 16u) {
    for (var e = 0u; e < 4u; e++) {
      let i = li + e * 256u;
      let r = i / 16u;
      let kk = i % 16u;
      var v = 0.0;
      if (m0 + r < p.m && k0 + kk < p.k) { v = a(m0 + r, k0 + kk); }
      xs[kk * 65u + r] = v;
    }
${
  s.b === "int8"
    ? `    {
      let c = li / 4u;
      let kq = (li % 4u) * 4u;
      var word = 0u;
      if (n0 + c < p.n) { word = W[((n0 + c) * p.k + k0 + kq) / 4u]; }
      let at = (c % 4u) * 16u + c / 4u;
      ws[kq * 65u + at] = f32(bitcast<i32>(word << 24u) >> 24u);
      ws[(kq + 1u) * 65u + at] = f32(bitcast<i32>(word << 16u) >> 24u);
      ws[(kq + 2u) * 65u + at] = f32(bitcast<i32>(word << 8u) >> 24u);
      ws[(kq + 3u) * 65u + at] = f32(bitcast<i32>(word) >> 24u);
    }`
    : `    for (var e = 0u; e < 4u; e++) {
      let i = li + e * 256u;
      let c = ${s.bNear ? "i % 64u" : "i / 16u"};
      let kk = ${s.bNear ? "i / 64u" : "i % 16u"};
      var v = 0.0;
      if (n0 + c < p.n && k0 + kk < p.k) { v = b(n0 + c, k0 + kk); }
      ws[kk * 65u + (c % 4u) * 16u + c / 4u] = v;
    }`
}
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      let xo = kk * 65u + l.y * 4u;
      let wo = kk * 65u + l.x;
      let bv = vec4<f32>(ws[wo], ws[wo + 16u], ws[wo + 32u], ws[wo + 48u]);
      c0 += xs[xo] * bv;
      c1 += xs[xo + 1u] * bv;
      c2 += xs[xo + 2u] * bv;
      c3 += xs[xo + 3u] * bv;
    }
    workgroupBarrier();
  }
  let m = m0 + l.y * 4u;
  let n = n0 + l.x * 4u;
  out(m, n, c0);
  out(m + 1u, n, c1);
  out(m + 2u, n, c2);
  out(m + 3u, n, c3);
}`;

const LINEAR_IO = /* wgsl */ `
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read> R: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;`;

// flags: 1 GELU, 2 plus the residual R
const linearPut = (scale: string) => /* wgsl */ `
  var x = v${scale} + B[n];
  if ((p.flags & 1u) != 0u) { x = gelu(x); }
  if ((p.flags & 2u) != 0u) { x += R[m * p.n + n]; }
  Y[m * p.n + n] = x;`;

const SHADERS: Record<string, () => string> = {
  linear8: () =>
    product({
      fields: ["flags: u32"],
      bindings: `${LINEAR_IO}
@group(0) @binding(5) var<storage, read> W: array<u32>;
@group(0) @binding(6) var<storage, read> S: array<f32>;`,
      a: "return X[m * p.k + k];",
      b: "int8",
      put: linearPut(" * S[n]"),
    }),
  linear32: () =>
    product({
      fields: ["flags: u32"],
      bindings: `${LINEAR_IO}
@group(0) @binding(5) var<storage, read> W: array<f32>;`,
      a: "return X[m * p.k + k];",
      b: "return W[n * p.k + k];",
      put: linearPut(""),
    }),
  // Attention scores of head h0 + z for queries q0 on: S [z][m][s] =
  // q_(q0 + m) . k_s / sqrt(dh), from qkv [t][3 d] (q, k, v, each head's
  // dh columns in turn).
  scores: () =>
    product({
      fields: ["d: u32", "dh: u32", "h0: u32", "q0: u32", "scale: f32"],
      bindings: `@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;`,
      a: "return Q[(p.q0 + m) * 3u * p.d + (p.h0 + bz) * p.dh + k];",
      b: "return Q[n * 3u * p.d + p.d + (p.h0 + bz) * p.dh + k];",
      put: "Y[(bz * p.m + m) * p.n + n] = v * p.scale;",
    }),
  // Attention's sums: out [q0 + m][(h0 + z) dh + i] = sum over s of
  // S [z][m][s] v_s.
  sums: () =>
    product({
      fields: ["d: u32", "dh: u32", "h0: u32", "q0: u32"],
      bindings: `@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read> Q: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;`,
      a: "return S[(bz * p.m + m) * p.k + k];",
      b: "return Q[k * 3u * p.d + 2u * p.d + (p.h0 + bz) * p.dh + n];",
      bNear: true,
      put: "Y[(p.q0 + m) * p.d + (p.h0 + bz) * p.dh + n] = v;",
    }),
  // x + GELU(a grouped convolution over time), group z: a(t, k) is the
  // input at time t + k / per - left, channel k % per of the group; the
  // weights are laid out [out][time][in] on upload.
  conv: () =>
    product({
      fields: ["c: u32", "per: u32", "left: u32"],
      bindings: `@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;`,
      a: `let r = i32(m + k / p.per) - i32(p.left);
  if (r < 0 || r >= i32(p.m)) { return 0.0; }
  return X[u32(r) * p.c + bz * p.per + k % p.per];`,
      b: "return W[(bz * p.per + n) * p.k + k];",
      put: `let o = bz * p.per + n;
  Y[m * p.c + o] = X[m * p.c + o] + gelu(v + B[o]);`,
    }),
  // The front's second convolution (3 x 3, stride 2 in frequency, ReLU):
  // a(t 32 + f, ci 9 + dy 3 + dx) reads the first one's output
  // [frames][32][64] at frame t + dy - 1, bin 2 f + dx - 1.
  front2: () =>
    product({
      fields: ["frames: u32"],
      bindings: `@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;`,
      a: `let r = i32(m / 32u + (k / 3u) % 3u) - 1;
  let c = i32(2u * (m % 32u) + k % 3u) - 1;
  if (r < 0 || r >= i32(p.frames) || c < 0 || c >= 64) { return 0.0; }
  return X[(u32(r) * 32u + k / 9u) * 64u + u32(c)];`,
      b: "return W[n * p.k + k];",
      put: "Y[(m / 32u) * 1024u + n * 32u + m % 32u] = max(v + B[n], 0.0);",
    }),
  // The front's first convolution (one input channel, 3 x 3, stride 2,
  // ReLU): mel [rows][128] -> [frames][32][64], a thread an output.
  front1: () => /* wgsl */ `
struct P { rows: u32, frames: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let f = id.x;
  let o = id.y;
  let t = id.z;
  var s = B[o];
  for (var dy = 0u; dy < 3u; dy++) {
    let r = i32(2u * t + dy) - 1;
    if (r < 0 || r >= i32(p.rows)) { continue; }
    for (var dx = 0u; dx < 3u; dx++) {
      let c = i32(2u * f + dx) - 1;
      if (c < 0 || c >= 128) { continue; }
      s += W[(o * 3u + dy) * 3u + dx] * X[u32(r) * 128u + u32(c)];
    }
  }
  Y[(t * 32u + o) * 64u + f] = max(s, 0.0);
}`,
  // Each row beside the next one, zeros after the last.
  pairs: () => /* wgsl */ `
struct P { size: u32, rows: u32, cols: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
fn at(i: u32) {
  let t = i / (2u * p.cols) + select(0u, 1u, i % (2u * p.cols) >= p.cols);
  Y[i] = select(0.0, X[t * p.cols + i % p.cols], t < p.rows);
}
${FLAT}`,
  // Row i: X's row slot[i] plus R's row place[i].
  expand: () => /* wgsl */ `
struct P { size: u32, cols: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> R: array<f32>;
@group(0) @binding(3) var<storage, read> I: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
fn at(i: u32) {
  let r = i / p.cols;
  let c = i % p.cols;
  Y[i] = X[I[2u * r] * p.cols + c] + R[I[2u * r + 1u] * p.cols + c];
}
${FLAT}`,
  // Each span's rows of X averaged by the softmax over the span of each
  // column of A, a workgroup a (span, column): Y [span][column][d].
  pool: () => /* wgsl */ `
struct P { nq: u32, d: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read> Sp: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) l: vec3u, @builtin(workgroup_id) g: vec3u) {
  let q = g.y;
  let f0 = Sp[2u * g.x];
  let f1 = Sp[2u * g.x + 1u];
  var top = -3.0e38;
  for (var t = f0 + l.x; t < f1; t += 64u) { top = max(top, A[t * p.nq + q]); }
  red[l.x] = top;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (l.x < s) { red[l.x] = max(red[l.x], red[l.x + s]); }
    workgroupBarrier();
  }
  top = red[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var t = f0 + l.x; t < f1; t += 64u) { sum += exp(A[t * p.nq + q] - top); }
  red[l.x] = sum;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (l.x < s) { red[l.x] += red[l.x + s]; }
    workgroupBarrier();
  }
  let inv = 1.0 / red[0];
  for (var i = l.x; i < p.d; i += 64u) {
    var acc = 0.0;
    for (var t = f0; t < f1; t++) { acc += exp(A[t * p.nq + q] - top) * inv * X[t * p.d + i]; }
    Y[(g.x * p.nq + q) * p.d + i] = acc;
  }
}`,
  // Softmax of each row in place, a row a workgroup. With masked set,
  // row r (query l0 + r % m) reads the columns from L[l0 + r % m] on,
  // the ones before it zeroed.
  softmax: () => /* wgsl */ `
struct P { rows: u32, cols: u32, m: u32, l0: u32, masked: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read> L: array<u32>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) l: vec3u, @builtin(workgroup_id) g: vec3u) {
  let row = g.y * ${MAX_GROUPS}u + g.x;
  if (row >= p.rows) { return; }
  let base = row * p.cols;
  var j0 = 0u;
  if (p.masked != 0u) { j0 = L[p.l0 + row % p.m]; }
  var top = -3.0e38;
  for (var i = j0 + l.x; i < p.cols; i += 64u) { top = max(top, S[base + i]); }
  red[l.x] = top;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (l.x < s) { red[l.x] = max(red[l.x], red[l.x + s]); }
    workgroupBarrier();
  }
  top = red[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var i = j0 + l.x; i < p.cols; i += 64u) { sum += exp(S[base + i] - top); }
  red[l.x] = sum;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (l.x < s) { red[l.x] += red[l.x + s]; }
    workgroupBarrier();
  }
  let inv = 1.0 / red[0];
  for (var i = l.x; i < p.cols; i += 64u) { S[base + i] = select(0.0, exp(S[base + i] - top) * inv, i >= j0); }
}`,
  // LayerNorm, a row a workgroup.
  norm: () => /* wgsl */ `
struct P { cols: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> red: array<f32, 64>;

fn total(v: f32, i: u32) -> f32 {
  red[i] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (i < s) { red[i] += red[i + s]; }
    workgroupBarrier();
  }
  let out = red[0];
  workgroupBarrier();
  return out;
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) l: vec3u, @builtin(workgroup_id) g: vec3u) {
  let base = g.x * p.cols;
  var s = 0.0;
  for (var i = l.x; i < p.cols; i += 64u) { s += X[base + i]; }
  let mean = total(s, l.x) / f32(p.cols);
  var v = 0.0;
  for (var i = l.x; i < p.cols; i += 64u) { let d = X[base + i] - mean; v += d * d; }
  let inv = inverseSqrt(total(v, l.x) / f32(p.cols) + 1e-5);
  for (var i = l.x; i < p.cols; i += 64u) { Y[base + i] = (X[base + i] - mean) * inv * G[i] + B[i]; }
}`,
};

/** A WebGPU device ready for the network: its weights uploaded and its
 * pipelines compiled. */
export class Gpu implements Backend<GpuMatrix> {
  private readonly pipelines = new Map<string, GPUComputePipeline>();
  private readonly onDevice = new WeakMap<object, GPUBuffer>();
  private readonly dummy: GPUBuffer;
  private encoder: GPUCommandEncoder | null = null;
  private pass: GPUComputePassEncoder | null = null;
  // Buffers freed while commands that use them are not yet submitted.
  private released: GPUBuffer[] = [];

  private constructor(
    private readonly device: GPUDevice,
    weights: Weights,
  ) {
    this.dummy = this.buffer(16);
    const put = (key: object, data: ArrayBufferView) => {
      const buf = this.buffer(data.byteLength);
      device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
      this.onDevice.set(key, buf);
    };
    for (const l of linears(weights)) {
      // the int8 product reads a row's 16 weights of a step as 4 words
      if (l.q && l.in % 16) throw new Error("An int8 layer's input width is not a multiple of 16");
      put(l.q ?? l.w!, l.q ?? l.w!);
      put(l.bias, l.bias);
      if (l.scale) put(l.scale, l.scale);
    }
    for (const n of norms(weights)) {
      put(n.weight, n.weight);
      put(n.bias, n.bias);
    }
    put(weights.rep, weights.rep);
    for (const c of [weights.c1, weights.c2]) {
      put(c.weight, c.weight);
      put(c.bias, c.bias);
    }
    for (const c of [weights.pos, weights.bpos]) {
      // [out][in][time] -> [out][time][in], as the conv product reads them
      const per = c.channels / c.groups;
      const t = new Float32Array(c.weight.length);
      for (let o = 0; o < c.channels; o++) {
        for (let i = 0; i < per; i++) {
          for (let k = 0; k < c.size; k++) t[(o * c.size + k) * per + i] = c.weight[(o * per + i) * c.size + k];
        }
      }
      put(c.weight, t);
      put(c.bias, c.bias);
    }
  }

  static async create(weights: Weights): Promise<Gpu | null> {
    const adapter = await globalThis.navigator?.gpu?.requestAdapter({ powerPreference: "high-performance" });
    // a fallback adapter runs on the CPU, slower than the WebAssembly kernels
    if (!adapter || adapter.info?.isFallbackAdapter) return null;
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    const gpu = new Gpu(device, weights);
    // Compiled now, so the first clip does not wait on them.
    await Promise.all(Object.keys(SHADERS).map((key) => gpu.compile(key)));
    return gpu;
  }

  private async compile(key: string): Promise<void> {
    const pipeline = await this.device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: this.device.createShaderModule({ code: SHADERS[key]() }), entryPoint: "main" },
    });
    this.pipelines.set(key, pipeline);
  }

  private buffer(size: number): GPUBuffer {
    return this.device.createBuffer({
      size: Math.max(16, Math.ceil(size / 4) * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
  }

  private weight(key: object): GPUBuffer {
    const buf = this.onDevice.get(key);
    if (!buf) throw new Error("A weight is not on the device");
    return buf;
  }

  /** Integers for the commands to come, freed with them. */
  private ints(data: Int32Array): GPUBuffer {
    const buf = this.buffer(data.byteLength);
    this.device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
    this.released.push(buf);
    return buf;
  }

  /** One dispatch: its uniforms (words, then floats), its buffers from
   * binding 1, its workgroup counts. */
  private dispatch(key: string, words: number[], floats: number[], buffers: GPUBuffer[], groups: number[]): void {
    const uniform = this.device.createBuffer({
      size: Math.ceil((words.length + floats.length) / 4) * 16,
      usage: GPUBufferUsage.UNIFORM,
      mappedAtCreation: true,
    });
    const range = uniform.getMappedRange();
    new Uint32Array(range).set(words);
    new Float32Array(range).set(floats, words.length);
    uniform.unmap();
    this.released.push(uniform);
    const pipeline = this.pipelines.get(key)!;
    const bind = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [uniform, ...buffers].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    this.encoder ??= this.device.createCommandEncoder();
    this.pass ??= this.encoder.beginComputePass();
    this.pass.setPipeline(pipeline);
    this.pass.setBindGroup(0, bind);
    this.pass.dispatchWorkgroups(groups[0], groups[1] ?? 1, groups[2] ?? 1);
  }

  private output(rows: number, cols: number): GpuMatrix {
    return { rows, cols, buf: this.buffer(rows * cols * 4) };
  }

  upload(data: Float32Array, rows: number, cols: number): GpuMatrix {
    const m = this.output(rows, cols);
    this.device.queue.writeBuffer(m.buf, 0, data.buffer, data.byteOffset, data.byteLength);
    return m;
  }

  async download(x: GpuMatrix): Promise<Float32Array> {
    const size = x.rows * x.cols * 4;
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.pass?.end();
    this.pass = null;
    const encoder = this.encoder ?? this.device.createCommandEncoder();
    this.encoder = null;
    encoder.copyBufferToBuffer(x.buf, 0, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);
    for (const b of this.released) b.destroy();
    this.released = [];
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(staging.getMappedRange().slice(0));
    staging.destroy();
    return out;
  }

  front(mel: Float32Array, rows: number, olen: number, c1: Conv2d, c2: Conv2d): GpuMatrix {
    const x = this.upload(mel, rows, 128);
    const h1 = this.output(olen, 32 * 64);
    this.dispatch("front1", [rows, olen], [], [x.buf, this.weight(c1.weight), this.weight(c1.bias), h1.buf],
      [1, 32, olen]);
    const h2 = this.output(olen, 32 * 32);
    this.dispatch("front2", [olen * 32, 32, 288, olen], [],
      [h1.buf, this.weight(c2.weight), this.weight(c2.bias), h2.buf], [1, Math.ceil((olen * 32) / 64)]);
    this.free(x, h1);
    return h2;
  }

  linear(x: GpuMatrix, l: Linear, gelu = false, residual?: GpuMatrix): GpuMatrix {
    const y = this.output(x.rows, l.out);
    const buffers = [x.buf, this.weight(l.bias), residual?.buf ?? this.dummy, y.buf, this.weight(l.q ?? l.w!)];
    if (l.scale) buffers.push(this.weight(l.scale));
    this.dispatch(l.q ? "linear8" : "linear32", [x.rows, l.out, l.in, (gelu ? 1 : 0) | (residual ? 2 : 0)], [],
      buffers, [Math.ceil(l.out / 64), Math.ceil(x.rows / 64)]);
    return y;
  }

  norm(x: GpuMatrix, { weight, bias }: Norm): GpuMatrix {
    const y = this.output(x.rows, x.cols);
    this.dispatch("norm", [x.cols], [], [x.buf, this.weight(weight), this.weight(bias), y.buf], [x.rows]);
    return y;
  }

  attention(qkv: GpuMatrix, heads: number, from = 0, lo?: Int32Array): GpuMatrix {
    const t = qkv.rows;
    const d = qkv.cols / 3;
    const dh = d / heads;
    const nq = t - from;
    const y = this.output(nq, d);
    // As many heads, then queries, at a time as SCORES bytes of scores hold.
    const fit = Math.floor(Math.min(SCORES, this.device.limits.maxStorageBufferBindingSize) / (t * 4));
    const per = Math.max(1, Math.min(heads, Math.floor(fit / nq)));
    const qb = Math.min(nq, fit);
    const scores = this.output(per * qb, t);
    const first = lo ? this.ints(lo) : this.dummy;
    for (let h0 = 0; h0 < heads; h0 += per) {
      const n = Math.min(per, heads - h0);
      for (let q0 = 0; q0 < nq; q0 += qb) {
        const m = Math.min(qb, nq - q0);
        this.dispatch("scores", [m, t, dh, d, dh, h0, from + q0], [1 / Math.sqrt(dh)], [qkv.buf, scores.buf],
          [Math.ceil(t / 64), Math.ceil(m / 64), n]);
        const rows = n * m;
        this.dispatch("softmax", [rows, t, m, q0, lo ? 1 : 0], [], [scores.buf, first],
          [Math.min(rows, MAX_GROUPS), Math.ceil(rows / MAX_GROUPS)]);
        this.dispatch("sums", [m, dh, t, d, dh, h0, q0], [], [scores.buf, qkv.buf, y.buf],
          [Math.ceil(dh / 64), Math.ceil(m / 64), n]);
      }
    }
    this.free(scores);
    return y;
  }

  join(parts: Part<GpuMatrix>[]): GpuMatrix {
    const y = this.output(parts.reduce((n, [, r0, r1]) => n + r1 - r0, 0), parts[0][0].cols);
    // copies go between compute passes
    this.pass?.end();
    this.pass = null;
    this.encoder ??= this.device.createCommandEncoder();
    const row = y.cols * 4;
    let at = 0;
    for (const [x, r0, r1] of parts) {
      this.encoder.copyBufferToBuffer(x.buf, r0 * row, y.buf, at * row, (r1 - r0) * row);
      at += r1 - r0;
    }
    return y;
  }

  convGelu(x: GpuMatrix, { channels, groups, size, weight, bias }: Conv1d, left: number): GpuMatrix {
    const per = channels / groups;
    const y = this.output(x.rows, channels);
    this.dispatch("conv", [x.rows, per, per * size, channels, per, left], [],
      [x.buf, this.weight(weight), this.weight(bias), y.buf], [Math.ceil(per / 64), Math.ceil(x.rows / 64), groups]);
    return y;
  }

  pairs(x: GpuMatrix): GpuMatrix {
    const y = this.output(x.rows, 2 * x.cols);
    const size = x.rows * 2 * x.cols;
    this.dispatch("pairs", [size, x.rows, x.cols], [], [x.buf, y.buf], flat(size));
    return y;
  }

  pool(x: GpuMatrix, a: GpuMatrix, spans: Span[]): GpuMatrix {
    const y = this.output(spans.length, a.cols * x.cols);
    this.dispatch("pool", [a.cols, x.cols], [], [x.buf, a.buf, this.ints(Int32Array.from(spans.flat())), y.buf],
      [spans.length, a.cols]);
    return y;
  }

  expand(x: GpuMatrix, slot: Int32Array, place: Int32Array, rep: Float32Array): GpuMatrix {
    const y = this.output(slot.length, x.cols);
    const index = new Int32Array(2 * slot.length);
    slot.forEach((s, i) => {
      index[2 * i] = s;
      index[2 * i + 1] = place[i];
    });
    const size = slot.length * x.cols;
    this.dispatch("expand", [size, x.cols], [], [x.buf, this.weight(rep), this.ints(index), y.buf], flat(size));
    return y;
  }

  free(...xs: GpuMatrix[]): void {
    for (const x of xs) this.released.push(x.buf);
  }

  /** Frees the device and everything on it. */
  destroy(): void {
    this.device.destroy();
  }
}

// The most bytes of attention scores held at once.
const SCORES = 1 << 26;

/** Workgroups for a thread an element over size elements. */
const flat = (size: number): number[] => {
  const groups = Math.ceil(size / 64);
  return [Math.min(groups, MAX_GROUPS), Math.ceil(groups / MAX_GROUPS)];
};

function linears(w: Weights): Linear[] {
  const blocks = [...w.fblocks, ...w.bblocks, ...w.cblocks];
  return [w.proj, ...w.cut, w.q, w.toB, w.cproj, w.ch, ...blocks.flatMap((b) => [b.qkv, b.o, b.f1, b.f2])];
}

function norms(w: Weights): Norm[] {
  const blocks = [...w.fblocks, ...w.bblocks, ...w.cblocks];
  return [w.fnorm, w.bnorm, w.cnorm, ...blocks.flatMap((b) => [b.n1, b.n2])];
}
