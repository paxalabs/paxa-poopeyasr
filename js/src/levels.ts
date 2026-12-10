// Sound levels: where a long recording is cut into pieces, and where
// speech stops, as the Python package's api.py finds them.

import { SR } from "./mel.ts";
import { round2, type Timed } from "./text.ts";

// The longest clip the model was trained and tested on, in seconds.
const MAX_S = 30.0;
// A long recording is cut at its quietest point between MIN_S and MAX_S
// into each piece.
const MIN_S = 15.0;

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
 * loudest. wav holds the recording from sample `offset` on: a start
 * before it is read from there. */
export function speechEnd(wav: Float32Array, start: number, end: number, offset = 0, winS = 0.02, holdS = 0.1): number {
  const hop = Math.trunc(SR * winS);
  const from = Math.max(start, offset / SR);
  const level = (a: number, b: number) =>
    levels(wav.subarray(Math.max(0, Math.trunc(a * SR) - offset), Math.max(0, Math.trunc(b * SR) - offset)), hop);
  const e = level(from, end);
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
  return Math.min(end, round2(from + (loud + 1) * winS + holdS));
}

/** The model's last syllable runs to the end of the audio: end it where
 * its speech ends. wav and offset as speechEnd takes them. */
export function endAtSpeech(syl: Timed[], wav: Float32Array, offset = 0): Timed[] {
  if (!syl.length) return syl;
  const last = syl[syl.length - 1];
  return [...syl.slice(0, -1), { ...last, end: speechEnd(wav, last.start, last.end, offset) }];
}
