// Word times and subtitles (SRT and WebVTT) from the syllable times of a
// transcript, as the Python package's subtitles.py, with the words of
// Intl.Segmenter where Python has PyThaiNLP's: the two can split a phrase
// differently, and the text and syllables are the same either way.
//
// A syllable's span runs from the end of the one before it, so a pause
// shows as a gap between syllables or as a span far longer than a spoken
// syllable. A word's time runs from its first syllable to its last. Cues
// break only between words, never inside one: at a long pause, or, when
// a cue grows too long, at its longest pause. A cue too short to read
// joins its nearer neighbour.

import { round2, type Timed } from "./text.ts";

// Longer than nearly every spoken syllable: a longer span holds a pause.
const SYL_S = 0.35;
// A cue shows from the speech when its first span holds a pause this long.
const TRIM_S = 0.3;
// A cue shorter than this joins a neighbour less than JOIN_S away.
const MIN_S = 0.8;
const JOIN_S = 1.5;

// เ แ โ ใ ไ: written before the consonant they are spoken after
const LEAD = "เแโใไ";

const segmenter = new Intl.Segmenter("th", { granularity: "word" });
/** The words of text and the spaces between them. Thai and the other
 * scripts are split apart first, since the model writes "มีmeetingกับ"
 * with no spaces, and Intl.Segmenter would join "ค่า" and "ph". */
const segments = (text: string): string[] =>
  (text.match(/[\u0e00-\u0e7f]+|[^\u0e00-\u0e7f]+/g) ?? []).flatMap((run) =>
    Array.from(segmenter.segment(run), (s) => s.segment),
  );

/** Characters as they take space on screen: Thai vowel and tone marks
 * above or below a letter take none. */
const width = (text: string): number => text.replace(/\p{Mn}/gu, "").length;

const latin = /^[A-Za-z0-9]$/;
const latinPair = (a: string, b: string): boolean => latin.test(a) && latin.test(b);

/** The syllables, each vowel written before its consonant (เ แ โ ใ ไ)
 * moved from the end of one syllable to the next, where it is spoken:
 * the model writes "ว่าเ" "ปลือก" for "ว่า" "เปลือก". */
export function tidy(syllables: Timed[]): Timed[] {
  const out = syllables.filter((s) => s.text).map((s) => ({ ...s }));
  for (let i = 0; i < out.length - 1; i++) {
    const t = out[i].text;
    let k = t.length;
    while (k && LEAD.includes(t[k - 1])) k--;
    const next = out[i + 1].text.slice(0, 1);
    if (k < t.length && "ก" <= next && next <= "ฮ") {
      out[i].text = t.slice(0, k);
      out[i + 1].text = t.slice(k) + out[i + 1].text;
      // nothing left: its time goes to the syllable it joined
      if (!k) out[i + 1].start = out[i].start;
    }
  }
  return out.filter((s) => s.text);
}

/** A syllable's start, from the speech rather than from the pause before it. */
const shown = (s: Timed): number => (s.end - s.start - SYL_S >= TRIM_S ? s.end - SYL_S : s.start);

/** The syllables a word starts at: where two words meet at a syllable
 * edge (two words that share a syllable cannot be told apart in time, so
 * they stay together). */
function wordStarts(text: string, off: number[]): number[] {
  const edge = new Map(off.map((o, i) => [o, i]));
  const starts: number[] = [];
  let n = 0;
  // where the previous word ended
  let last: number | null = null;
  for (const w of segments(text)) {
    let a = n;
    n += w.length;
    if (!w.trim()) continue;
    a += w.length - w.trimStart().length;
    if (last !== null) {
      let at: number | undefined;
      for (let o = last; o <= a; o++) at = edge.get(o) ?? at;
      if (at !== undefined && !(last === a && latinPair(text[a - 1], text[a]))) starts.push(at);
    }
    last = n - (w.length - w.trimEnd().length);
  }
  return starts;
}

/** Tidied syllables -> [a, b]: the syllables a .. b - 1 of each word,
 * from syllable k on. */
export function spans(syl: Timed[], k = 0): [number, number][] {
  const off = [0];
  for (const s of syl.slice(k)) off.push(off[off.length - 1] + s.text.length);
  const text = syl.slice(k).map((s) => s.text).join("");
  const cut = syl.length > k ? [0, ...wordStarts(text, off), syl.length - k] : [0];
  const out: [number, number][] = [];
  for (let i = 0; i + 1 < cut.length; i++) {
    const [a, b] = [cut[i], cut[i + 1]];
    if (text.slice(off[a], off[b]).trim()) out.push([k + a, k + b]);
  }
  return out;
}

export const word = (syl: Timed[], a: number, b: number): Timed => ({
  start: round2(shown(syl[a])),
  end: syl[b - 1].end,
  text: syl
    .slice(a, b)
    .map((s) => s.text)
    .join("")
    .trim(),
});

/** A transcript's words, each with its time. */
export function words({ syllables }: { syllables: Timed[] }): Timed[] {
  const syl = tidy(syllables);
  return spans(syl).map(([a, b]) => word(syl, a, b));
}

export interface CueOptions {
  /** The most characters a cue shows; 40 unless given. */
  maxChars?: number;
  /** The longest a cue lasts, in seconds; 6 unless given. */
  maxSeconds?: number;
  /** A pause this long (seconds) starts a new cue; 0.6 unless given. */
  pauseSeconds?: number;
}

/** A transcript's subtitle cues: a new cue after a pause, and before a cue
 * would pass maxChars on screen or last longer than maxSeconds. */
export function cues(
  { syllables }: { syllables: Timed[] },
  { maxChars = 40, maxSeconds = 6.0, pauseSeconds = 0.6 }: CueOptions = {},
): Timed[] {
  const syl = tidy(syllables);
  if (!syl.length) return [];
  const off = [0];
  for (const s of syl) off.push(off[off.length - 1] + s.text.length);
  const text = syl.map((s) => s.text).join("");
  const ends = new Set<number>();
  let n = 0;
  for (const w of segments(text)) ends.add((n += w.length));

  // the silence before syllable i
  const pause = (i: number) =>
    Math.max(0, syl[i].start - syl[i - 1].end) + Math.max(0, syl[i].end - syl[i].start - SYL_S);
  // a cue may start at syllable i
  const betweenWords = (i: number) => ends.has(off[i]) && !latinPair(syl[i - 1].text.slice(-1), syl[i].text.slice(0, 1));

  const out: [number, number][] = [];
  let first = 0;
  for (let i = 1; i < syl.length; i++) {
    if (pause(i) >= pauseSeconds && betweenWords(i)) {
      out.push([first, i]);
      first = i;
    } else if (syl[i].end - syl[first].start > maxSeconds || width(text.slice(off[first], off[i + 1])) > maxChars) {
      const ok: number[] = [];
      for (let j = first + 1; j <= i; j++) if (betweenWords(j)) ok.push(j);
      // one word longer than a cue: it runs long rather than split
      if (!ok.length) continue;
      const late = ok.filter((j) => width(text.slice(off[first], off[j])) >= Math.floor(maxChars / 3));
      let j = -1;
      for (const c of late.length ? late : ok) if (j < 0 || pause(c) >= pause(j)) j = c;
      out.push([first, j]);
      first = j;
    }
  }
  out.push([first, syl.length]);

  // a cue too short to read joins its nearer neighbour
  let k = 0;
  while (k < out.length && out.length > 1) {
    const [a, b] = out[k];
    const before = k ? pause(a) : Infinity;
    const after = k + 1 < out.length ? pause(out[k + 1][0]) : Infinity;
    if (syl[b - 1].end - shown(syl[a]) >= MIN_S || Math.min(before, after) >= JOIN_S) {
      k++;
    } else if (before <= after) {
      out[k - 1] = [out[k - 1][0], b];
      out.splice(k, 1);
      k--;
    } else {
      out[k + 1] = [a, out[k + 1][1]];
      out.splice(k, 1);
    }
  }
  return out.map(([a, b]) => ({ start: shown(syl[a]), end: syl[b - 1].end, text: text.slice(off[a], off[b]).trim() }));
}

function stamp(t: number, sep: string): string {
  const ms = Math.round(t * 1000);
  const two = (x: number) => String(x).padStart(2, "0");
  return `${two(Math.floor(ms / 3600000))}:${two(Math.floor(ms / 60000) % 60)}:${two(Math.floor(ms / 1000) % 60)}${sep}${String(ms % 1000).padStart(3, "0")}`;
}

/** A transcript as the text of an .srt file. */
export const toSrt = (transcript: { syllables: Timed[] }, options?: CueOptions): string =>
  cues(transcript, options)
    .map((c, i) => `${i + 1}\n${stamp(c.start, ",")} --> ${stamp(c.end, ",")}\n${c.text}\n\n`)
    .join("");

/** A transcript as the text of a .vtt file. */
export const toVtt = (transcript: { syllables: Timed[] }, options?: CueOptions): string =>
  "WEBVTT\n\n" +
  cues(transcript, options)
    .map((c) => `${stamp(c.start, ".")} --> ${stamp(c.end, ".")}\n${c.text}\n\n`)
    .join("");
