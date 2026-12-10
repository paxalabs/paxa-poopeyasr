// Live sound as 16 kHz mono samples, from a MediaStream such as the
// microphone's. An AudioWorklet takes the device's rate to 16 kHz
// itself: Firefox cannot connect a microphone to a context at a rate
// other than the device's.

/** A resampler from `rate` to 16 kHz: a windowed sinc (Kaiser, beta 8)
 * cut off at 7.6 kHz (or 95% of half the input's rate, if lower), with
 * 32 zero crossings either side. The function it returns takes the input
 * as it comes and calls emit with each output sample it makes final. It
 * uses nothing outside itself: the worklet takes it in as source text. */
export function resampler(rate: number, emit: (v: number) => void): (x: Float32Array) => void {
  const step = rate / 16000;
  // cycles per input sample, and the input samples either side
  const cut = Math.min(7600, 0.475 * rate) / rate;
  const half = Math.ceil(16 / cut);
  // the kernel at RES points per input sample
  const RES = 128;
  const i0 = (x: number) => {
    let s = 1;
    let t = 1;
    for (let k = 1; k < 32; k++) s += t *= (x / (2 * k)) ** 2;
    return s;
  };
  const kernel = new Float32Array(half * RES + 2);
  for (let i = 0; i < half * RES; i++) {
    const x = i / RES;
    const sinc = x ? Math.sin(2 * Math.PI * cut * x) / (Math.PI * x) : 2 * cut;
    kernel[i] = (sinc * i0(8 * Math.sqrt(1 - (x / half) ** 2))) / i0(8);
  }
  // the input held, its first sample being input sample `base`
  const held = new Float32Array(2 * half + 4096);
  let len = 0;
  let base = 0;
  let made = 0;
  return (x) => {
    for (let i = 0; i < x.length; ) {
      const take = Math.min(x.length - i, held.length - len);
      held.set(x.subarray(i, i + take), len);
      len += take;
      i += take;
      for (let t = made * step; t + half < base + len; t = ++made * step) {
        let s = 0;
        for (let k = Math.max(base, Math.ceil(t - half)); k <= t + half; k++) {
          const d = Math.abs(t - k) * RES;
          const j = d | 0;
          s += held[k - base] * (kernel[j] + (d - j) * (kernel[j + 1] - kernel[j]));
        }
        emit(s);
      }
      // from the first sample the next output reads
      const drop = Math.min(len, Math.max(0, Math.ceil(made * step - half) - base));
      held.copyWithin(0, drop, len);
      len -= drop;
      base += drop;
    }
  };
}

// Posts 100 ms of 16 kHz samples at a time; a message asks for the rest,
// which it posts before null.
const WORKLET = `const resampler = ${resampler.toString()};
registerProcessor("poopeyasr", class extends AudioWorkletProcessor {
  constructor() {
    super();
    let out = new Float32Array(1600);
    let n = 0;
    this.push = resampler(sampleRate, (v) => {
      out[n++] = v;
      if (n < out.length) return;
      this.port.postMessage(out, [out.buffer]);
      out = new Float32Array(1600);
      n = 0;
    });
    this.port.onmessage = () => {
      this.port.postMessage(out.slice(0, n));
      this.port.postMessage(null);
      n = 0;
    };
  }
  process([input]) {
    if (input.length) this.push(input[0]);
    return true;
  }
});`;

/** Calls onSamples with media's sound as 16 kHz mono samples, 100 ms at a
 * time, through context (made by the caller, so it can be made inside
 * the click that asks for it). The function it resolves to stops and
 * closes the context once the last samples have gone to onSamples. */
export async function microphone(
  context: AudioContext,
  media: MediaStream,
  onSamples: (wav: Float32Array) => void,
): Promise<() => Promise<void>> {
  const url = URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" }));
  try {
    await context.audioWorklet.addModule(url);
  } finally {
    URL.revokeObjectURL(url);
  }
  const source = context.createMediaStreamSource(media);
  const node = new AudioWorkletNode(context, "poopeyasr", {
    numberOfOutputs: 0,
    channelCount: 1,
    channelCountMode: "explicit",
  });
  let flushed = () => {};
  node.port.onmessage = ({ data }: MessageEvent<Float32Array | null>) => {
    if (!data) flushed();
    else if (data.length) onSamples(data);
  };
  source.connect(node);
  await context.resume();
  return async () => {
    source.disconnect();
    if (context.state === "running") {
      await new Promise<void>((resolve) => {
        flushed = resolve;
        node.port.postMessage(0);
      });
    }
    await context.close();
  };
}
