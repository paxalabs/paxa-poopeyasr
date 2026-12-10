// The model's configuration and weights, read from config.json and a
// safetensors file. The int8 file stores each linear layer's weight as
// int8 with one scale an output channel (the weight is the byte times
// its channel's scale); everything else is float32.

export interface Config {
  df: number;
  lf: number;
  hf: number;
  db: number;
  lb: number;
  hb: number;
  dc: number;
  lc: number;
  hc: number;
  nq: number;
  up: number;
  upmax: number;
  nch: number;
  chars: string[];
  cut: { hidden: number[] };
  chunk_ms: number;
  sample_rate: number;
}

/** A linear layer, y = x W^T + b: int8 bytes with a scale an output
 * channel (q, scale), or float32 (w). */
export interface Linear {
  out: number;
  in: number;
  q?: Int8Array;
  scale?: Float32Array;
  w?: Float32Array;
  bias: Float32Array;
}

export interface Norm {
  weight: Float32Array;
  bias: Float32Array;
}

/** A grouped 1-D convolution over time, weight [channels, channels /
 * groups, size]. */
export interface Conv1d {
  channels: number;
  groups: number;
  size: number;
  weight: Float32Array;
  bias: Float32Array;
}

/** A 2-D convolution with a 3 x 3 kernel, weight [out, in, 3, 3]. */
export interface Conv2d {
  out: number;
  in: number;
  weight: Float32Array;
  bias: Float32Array;
}

export interface Block {
  heads: number;
  n1: Norm;
  qkv: Linear;
  o: Linear;
  n2: Norm;
  f1: Linear;
  f2: Linear;
}

export interface Weights {
  config: Config;
  c1: Conv2d;
  c2: Conv2d;
  proj: Linear;
  pos: Conv1d;
  fblocks: Block[];
  fnorm: Norm;
  cut: Linear[];
  q: Linear;
  toB: Linear;
  dur: Float32Array;
  bpos: Conv1d;
  bblocks: Block[];
  bnorm: Norm;
  cproj: Linear;
  rep: Float32Array;
  cblocks: Block[];
  cnorm: Norm;
  ch: Linear;
}

interface Tensor {
  dtype: string;
  shape: number[];
  bytes: Uint8Array;
}

/** The tensors of a safetensors file by name. */
export function readSafetensors(file: ArrayBuffer): Map<string, Tensor> {
  const view = new DataView(file);
  const size = Number(view.getBigUint64(0, true));
  const header = JSON.parse(
    new TextDecoder().decode(new Uint8Array(file, 8, size)),
  ) as Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>;
  const tensors = new Map<string, Tensor>();
  for (const [name, entry] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const [start, end] = entry.data_offsets;
    tensors.set(name, {
      dtype: entry.dtype,
      shape: entry.shape,
      bytes: new Uint8Array(file, 8 + size + start, end - start),
    });
  }
  return tensors;
}

const count = (shape: number[]) => shape.reduce((a, b) => a * b, 1);

class Reader {
  constructor(private readonly tensors: Map<string, Tensor>) {}

  private take(name: string, dtype: string, shape: number[]): Uint8Array {
    const t = this.tensors.get(name);
    if (!t) throw new Error(`The weights lack ${name}`);
    if (t.dtype !== dtype || t.shape.join() !== shape.join()) {
      throw new Error(
        `${name} is ${t.dtype} [${t.shape.join(", ")}], not ${dtype} [${shape.join(", ")}]`,
      );
    }
    this.tensors.delete(name);
    return t.bytes;
  }

  // A copy, since a typed array needs its offset aligned to its element.
  f32(name: string, shape: number[]): Float32Array {
    const bytes = this.take(name, "F32", shape);
    const out = new Float32Array(count(shape));
    new Uint8Array(out.buffer).set(bytes);
    return out;
  }

  linear(name: string, out: number, inp: number): Linear {
    const bias = this.f32(`${name}.bias`, [out]);
    if (this.tensors.get(`${name}.weight`)?.dtype === "I8") {
      return {
        out,
        in: inp,
        q: new Int8Array(this.take(`${name}.weight`, "I8", [out, inp]).slice().buffer),
        scale: this.f32(`${name}.weight_scale`, [out]),
        bias,
      };
    }
    return { out, in: inp, w: this.f32(`${name}.weight`, [out, inp]), bias };
  }

  norm(name: string, d: number): Norm {
    return { weight: this.f32(`${name}.weight`, [d]), bias: this.f32(`${name}.bias`, [d]) };
  }

  conv1d(name: string, channels: number, groups: number, size: number): Conv1d {
    return {
      channels,
      groups,
      size,
      weight: this.f32(`${name}.weight`, [channels, channels / groups, size]),
      bias: this.f32(`${name}.bias`, [channels]),
    };
  }

  conv2d(name: string, out: number, inp: number): Conv2d {
    return {
      out,
      in: inp,
      weight: this.f32(`${name}.weight`, [out, inp, 3, 3]),
      bias: this.f32(`${name}.bias`, [out]),
    };
  }

  blocks(name: string, layers: number, d: number, heads: number): Block[] {
    return Array.from({ length: layers }, (_, i) => ({
      heads,
      n1: this.norm(`${name}.${i}.n1`, d),
      qkv: this.linear(`${name}.${i}.qkv`, 3 * d, d),
      o: this.linear(`${name}.${i}.o`, d, d),
      n2: this.norm(`${name}.${i}.n2`, d),
      f1: this.linear(`${name}.${i}.f1`, 4 * d, d),
      f2: this.linear(`${name}.${i}.f2`, d, 4 * d),
    }));
  }

  rest(): string[] {
    return [...this.tensors.keys()];
  }
}

const NMEL = 128;

/** The network's weights, each checked against the configuration. */
export function readWeights(config: Config, file: ArrayBuffer): Weights {
  const { df, db, dc, nq, upmax, nch } = config;
  if (config.chars.length !== nch + 1) {
    throw new Error(`config.json lists ${config.chars.length} characters for nch ${nch}`);
  }
  const r = new Reader(readSafetensors(file));
  const hidden = config.cut.hidden;
  const widths = [2 * df, ...hidden, 2];
  const w: Weights = {
    config,
    c1: r.conv2d("c1", 32, 1),
    c2: r.conv2d("c2", 32, 32),
    proj: r.linear("proj", df, 32 * Math.floor((Math.floor((NMEL + 1) / 2) + 1) / 2)),
    pos: r.conv1d("pos", df, 16, 31),
    fblocks: r.blocks("fblocks", config.lf, df, config.hf),
    fnorm: r.norm("fnorm", df),
    cut: widths.slice(1).map((out, i) => r.linear(`cut.l${i + 1}`, out, widths[i])),
    q: r.linear("q", nq, df),
    toB: r.linear("to_b", db, nq * df),
    dur: r.f32("dur.weight", [64, db]),
    bpos: r.conv1d("bpos", db, 16, 15),
    bblocks: r.blocks("bblocks", config.lb, db, config.hb),
    bnorm: r.norm("bnorm", db),
    cproj: r.linear("cproj", dc, db),
    rep: r.f32("rep", [upmax, dc]),
    cblocks: r.blocks("cblocks", config.lc, dc, config.hc),
    cnorm: r.norm("cnorm", dc),
    ch: r.linear("ch", nch + 1, dc),
  };
  const left = r.rest();
  if (left.length) throw new Error(`The weights hold tensors the network lacks: ${left.join(", ")}`);
  return w;
}
