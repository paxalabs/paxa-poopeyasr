import type { Span } from "./net.ts";

export interface Timed {
  start: number;
  end: number;
  text: string;
}

/** Seconds rounded to hundredths, as Python's round(x, 2) gives them for
 * the times here (sums of 20 ms frames and 50 ms cuts, never a tie). */
export const round2 = (x: number): number => Math.round(x * 100) / 100;

/** The likeliest character at each place: the first of equal ones, as
 * torch's argmax picks it. */
export function best(logits: Float32Array, classes: number): number[] {
  const out: number[] = [];
  for (let p = 0; p < logits.length / classes; p++) {
    let k = 0;
    for (let c = 1; c < classes; c++) if (logits[p * classes + c] > logits[p * classes + k]) k = c;
    out.push(k);
  }
  return out;
}

/** The places' characters in order, each with its syllable -> the text
 * (CTC: a repeat or token 0 or 1 writes nothing) and each syllable's
 * span. */
export function text(
  chars: string[],
  tokens: number[],
  slots: ArrayLike<number>,
  spans: Span[],
): { text: string; syllables: Timed[] } {
  const per = new Map<number, string>();
  let prev = 0;
  tokens.forEach((t, i) => {
    if (t !== prev && t > 1) per.set(slots[i], (per.get(slots[i]) ?? "") + chars[t]);
    prev = t;
  });
  const syllables = [...per.keys()]
    .sort((a, b) => a - b)
    .map((k) => ({
      start: round2(spans[k][0] * 0.02),
      end: round2(spans[k][1] * 0.02),
      text: per.get(k)!,
    }));
  return { text: syllables.map((s) => s.text).join(""), syllables };
}
