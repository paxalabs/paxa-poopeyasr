// The microphone's resampler: what it keeps and what it takes out.

import { expect, test } from "bun:test";
import { resampler } from "../src/microphone.ts";

/** A tone of f Hz, one second at `rate`, fed 128 samples at a time as
 * the worklet feeds it -> its 16 kHz samples. */
function resample(rate: number, f: number): Float32Array {
  const out: number[] = [];
  const push = resampler(rate, (v) => out.push(v));
  const x = Float32Array.from({ length: rate }, (_, i) => Math.sin((2 * Math.PI * f * i) / rate));
  for (let i = 0; i < x.length; i += 128) push(x.subarray(i, i + 128));
  return Float32Array.from(out);
}

const rms = (x: Float32Array) => Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length);

for (const rate of [8000, 22050, 44100, 48000, 96000]) {
  test(`${rate} Hz: a 1 kHz tone comes through at 16 kHz`, () => {
    const y = resample(rate, 1000);
    // a second in, less the kernel's reach
    expect(Math.abs(y.length - 16000)).toBeLessThan(80);
    const mid = y.subarray(2000, 14000);
    let worst = 0;
    mid.forEach((v, i) => (worst = Math.max(worst, Math.abs(v - Math.sin((2 * Math.PI * 1000 * (i + 2000)) / 16000)))));
    expect(worst).toBeLessThan(1e-3);
  });
}

for (const rate of [44100, 48000]) {
  test(`${rate} Hz: a 9 kHz tone, above 16 kHz's half, is taken out`, () => {
    expect(rms(resample(rate, 9000).subarray(2000, 14000))).toBeLessThan(1e-3);
  });

  test(`${rate} Hz: a 7 kHz tone keeps its level`, () => {
    expect(Math.abs(rms(resample(rate, 7000).subarray(2000, 14000)) - Math.SQRT1_2)).toBeLessThan(0.01);
  });
}
