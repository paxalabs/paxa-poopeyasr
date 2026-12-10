// The Python package's tests (tests/test_package.py) that need no model,
// on the JS port.

import { expect, spyOn, test } from "bun:test";
import { Boost, Search } from "../src/boost.ts";
import { cutPoints, speechEnd } from "../src/levels.ts";
import { SR } from "../src/mel.ts";
import { cues, tidy, toSrt, toVtt, words } from "../src/subtitles.ts";
import type { Timed } from "../src/text.ts";

/** A seeded standard normal source (Box-Muller over a 32-bit LCG). */
function normal(seed: number): () => number {
  let s = seed >>> 0;
  const u = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) + 1) / 4294967297;
  return () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());
}

const noise = (n: number, sd: number, seed: number) => {
  const g = normal(seed);
  return Float32Array.from({ length: n }, () => g() * sd);
};

const round2 = (x: number) => Math.round(x * 100) / 100;

/** [text, duration] laid end to end, as the model's spans are. */
function timed(spec: [string, number][]): { syllables: Timed[] } {
  const out: Timed[] = [];
  let t = 0;
  for (const [text, d] of spec) {
    out.push({ start: round2(t), end: round2(t + d), text });
    t += d;
  }
  return { syllables: out };
}

const run = (texts: string[], d = 0.2) => ({
  syllables: texts.map((text, i) => ({ start: i * d, end: (i + 1) * d, text })),
});

test("cuts land in pauses and respect the limit", () => {
  const wav = noise(95 * SR, 0.1, 0);
  for (const q of [22, 47, 70]) wav.fill(0, q * SR, (q + 0.5) * SR);
  const cuts = cutPoints(wav);
  expect(cuts[0]).toBe(0);
  expect(cuts[cuts.length - 1]).toBe(wav.length);
  for (let i = 0; i + 1 < cuts.length; i++) expect(cuts[i + 1] - cuts[i]).toBeLessThanOrEqual(30 * SR);
  [22, 47, 70].forEach((q, i) => {
    expect(cuts[i + 1]).toBeGreaterThanOrEqual(q * SR);
    expect(cuts[i + 1]).toBeLessThanOrEqual((q + 0.5) * SR);
  });
  expect(cutPoints(wav.subarray(0, 29 * SR))).toEqual([0, 29 * SR]);
});

test("subtitles", () => {
  const syl = [
    { start: 0.0, end: 0.3, text: "สวัส" },
    { start: 0.3, end: 0.6, text: "ดี" },
    { start: 2.6, end: 3.0, text: "ครับ" },
  ];
  expect(toSrt({ syllables: syl })).toBe(
    "1\n00:00:00,000 --> 00:00:00,600\nสวัสดี\n\n2\n00:00:02,600 --> 00:00:03,000\nครับ\n\n",
  );
  expect(toVtt({ syllables: syl }).startsWith("WEBVTT\n\n00:00:00.000 --> 00:00:00.600\nสวัสดี")).toBe(true);
  const long = Array.from({ length: 100 }, (_, i) => ({ start: i * 0.2, end: i * 0.2 + 0.2, text: "กา" }));
  for (const c of cues({ syllables: long })) expect(c.end - c.start).toBeLessThanOrEqual(6.0 + 1e-9);
});

test("subtitles break at a long pause between words", () => {
  const r = timed([["สวัส", 0.25], ["ดี", 0.25], ["ครับ", 0.25], ["ทุก", 0.25], ["คน", 0.25],
    ["วัน", 1.0], ["นี้", 0.25], ["อา", 0.25], ["กาศ", 0.25], ["ดี", 0.25]]);
  expect(cues(r)).toEqual([
    { start: 0.0, end: 1.25, text: "สวัสดีครับทุกคน" },
    { start: 1.9, end: 3.25, text: "วันนี้อากาศดี" },
  ]);
});

test("subtitles keep a word whole across a pause and ignore short pauses", () => {
  let r = timed([["เรียก", 0.25], ["ว่า", 0.25], ["เ", 0.1], ["ปลือก", 1.4]]);
  expect(cues(r).map((c) => c.text)).toEqual(["เรียกว่าเปลือก"]);
  r = timed([["เฉพาะ", 0.3], ["การ", 0.3], ["กลาย", 0.3], ["พันธุ์", 0.3], ["ใน", 0.55], ["เซลล์", 0.3]]);
  expect(cues(r).map((c) => c.text)).toEqual(["เฉพาะการกลายพันธุ์ในเซลล์"]);
});

test("subtitles join a cue too short to read", () => {
  const r = timed([["ใช้", 0.25], ["น้ำ", 0.25], ["กะ", 0.25], ["หล่ำ", 0.25], ["ปี", 0.25], ["แดง", 1.1],
    ["เมื่อ", 1.6], ["พิ", 0.25], ["จา", 0.25], ["รณา", 0.25]]);
  expect(cues(r).map((c) => c.text)).toEqual(["ใช้น้ำกะหล่ำปีแดง", "เมื่อพิจารณา"]);
});

test("subtitles never split a word", () => {
  const texts = ["ผู้", "เชี่ยว", "ชาญ", "ด้าน", "โรค", "ภัย", "ประ", "จำ", "สห", "ประ", "ชา", "ชาติ", "แถลง", "ว่า",
    "ค่า", "p", "h", "ของ", "สาร", "เคมี"];
  // as Intl.Segmenter splits them (PyThaiNLP keeps "ผู้เชี่ยวชาญ" whole)
  const words = ["ผู้", "เชี่ยวชาญ", "ด้าน", "โรค", "ภัย", "ประจำ", "สหประชาชาติ", "แถลง", "ว่า", "ค่า", "ph", "ของ",
    "สาร", "เคมี"];
  for (const limit of [8, 12, 16, 20]) {
    const cs = cues(run(texts), { maxChars: limit }).map((c) => c.text);
    expect(cs.join("")).toBe(words.join(""));
    // every cue is whole words
    for (const c of cs) {
      let rest = c;
      while (rest) {
        const w = words.find((x) => rest.startsWith(x));
        expect(w).toBeDefined();
        rest = rest.slice(w!.length);
      }
    }
  }
});

test("word times", () => {
  let r = timed([["สวัส", 0.25], ["ดี", 0.25], ["ครับ", 0.25], ["ทุก", 0.25], ["คน", 0.25], ["วัน", 1.0], ["นี้", 0.25]]);
  const w = words(r);
  // the segmenter decides where words meet; the times follow the syllables
  expect(w.map((x) => x.text).join("")).toBe("สวัสดีครับทุกคนวันนี้");
  expect(w[0]).toEqual({ start: 0.0, end: 0.5, text: "สวัสดี" });
  expect(w[w.length - 1].end).toBe(2.5);
  // a word after the pause starts with the speech, not the pause
  expect(w.find((x) => x.text.startsWith("วัน"))!.start).toBe(1.9);
  r = timed([["ผม", 0.2], ["ใช้ ", 0.2], ["ma", 0.2], ["chine ", 0.2], ["lear", 0.2], ["ning", 0.2], [" ทำ", 0.2],
    ["งาน", 0.2], ["ค่า", 0.2], ["p", 0.2], ["h", 0.2]]);
  const got = words(r).map((x) => [x.text, x.start, x.end]);
  expect(got.slice(0, 4)).toEqual([["ผม", 0.0, 0.2], ["ใช้", 0.2, 0.4], ["machine", 0.4, 0.8], ["learning", 0.8, 1.2]]);
  expect(got[got.length - 1]).toEqual(["ph", 1.8, 2.2]);
  r = timed([["สวัสดีค", 0.3], ["รับ", 0.2], ["ทุก", 0.2], ["คน", 0.2]]);
  expect(words(r)[0].text).toBe("สวัสดีครับ");
  expect(words({ syllables: [] })).toEqual([]);
});

test("a vowel written first goes with its word", () => {
  let r = timed([["เรียก", 0.25], ["ว่าเ", 0.25], ["ปลือก", 0.3]]);
  expect(words(r)).toEqual([
    { start: 0.0, end: 0.25, text: "เรียก" },
    { start: 0.25, end: 0.5, text: "ว่า" },
    { start: 0.5, end: 0.8, text: "เปลือก" },
  ]);
  r = timed([["ว่า", 0.25], ["เ", 0.1], ["ปลือก", 0.3]]);
  expect(tidy(r.syllables)).toEqual([
    { start: 0.0, end: 0.25, text: "ว่า" },
    { start: 0.25, end: 0.65, text: "เปลือก" },
  ]);
});

test("the last word ends with the speech", () => {
  const n = Math.trunc(1.2 * SR);
  const speech = Float32Array.from({ length: n }, (_, i) => {
    const t = i / SR;
    return 0.3 * Math.sin(2 * Math.PI * 180 * t) * Math.sin((Math.PI * t) / 1.2);
  });
  const wav = new Float32Array(n + Math.trunc(1.5 * SR));
  wav.set(speech);
  const hiss = noise(wav.length, 0.003, 2);
  for (let i = 0; i < wav.length; i++) wav[i] += hiss[i];
  const end = speechEnd(wav, 0.8, 2.7);
  expect(end).toBeGreaterThanOrEqual(1.1);
  expect(end).toBeLessThanOrEqual(1.35);
  const loud = Float32Array.from({ length: n }, (_, i) => 0.3 * Math.sin((2 * Math.PI * 180 * i) / SR) + hiss[i]);
  expect(speechEnd(loud, 0.8, 1.2)).toBe(1.2);
  // a quiet last word (-47 dB) after louder speech, room noise wavering
  // -70 to -86 dB, then digital zero padding
  const db = (x: number) => 10 ** (x / 20);
  const g = normal(7);
  let room = 0;
  const quiet = Float32Array.from({ length: 8 * SR }, (_, i) => {
    const t = i / SR;
    if (i % 320 === 0) room = db(-86 + 16 * ((g() + 3) / 6));
    if (t >= 7.5) return 0;
    return g() * room + g() * (db(-30) * +(t < 5) + db(-47) * +(t >= 5.5 && t < 5.9));
  });
  const e = speechEnd(quiet, 5.5, 8.0);
  expect(e).toBeGreaterThanOrEqual(5.9);
  expect(e).toBeLessThanOrEqual(6.05);
  // a live stream holds the recording from 2 s on, after the last
  // syllable's start: it is read from there, with the same end
  expect(speechEnd(quiet.subarray(2 * SR), 1, 8.0, 2 * SR)).toBe(speechEnd(quiet, 2, 8.0));
});

/** [{character: logit}] for each place -> [places][characters], the
 * characters not listed far below. */
function logits(chars: string[], spec: Record<string, number>[]): Float32Array {
  const x = new Float32Array(spec.length * chars.length).fill(-30);
  spec.forEach((d, p) => {
    for (const [c, v] of Object.entries(d)) x[p * chars.length + chars.indexOf(c)] = v;
  });
  return x;
}

function ctc(chars: string[], path: number[]): string {
  let out = "";
  let prev: number | null = null;
  for (const t of path) {
    if (t !== prev && t > 1) out += chars[t];
    prev = t;
  }
  return out;
}

/** Each character of text at a place with a blank after it; last: the
 * other characters the last place heard. */
function heard(text: string, last?: Record<string, number>): Record<string, number>[] {
  const spec: Record<string, number>[] = [];
  [...text].forEach((c, i) => spec.push({ [c]: 0, ...(i === text.length - 1 ? last : {}) }, { "<blank>": 0 }));
  return spec;
}

test("boost picks a close word and only a close one", () => {
  const chars = ["<blank>", "<unk>", " ", ..."กขรุงเทพบมา"];
  const read = (w: string[] | Record<string, number>, alt = -2.0, score?: number) => {
    const s = new Search(new Boost(w, chars, score));
    s.extend(logits(chars, heard("กรุงเทบ", { พ: alt })), chars.length);
    return ctc(chars, s.path());
  };
  // no boost word near: the model's own
  expect(read(["มา"])).toBe("กรุงเทบ");
  expect(read(["กรุงเทพ"])).toBe("กรุงเทพ");
  expect(read(["กรุงเทพ"], -2.0, 0.0)).toBe("กรุงเทบ");
  // what was heard is far from it
  expect(read(["กรุงเทพ"], -12.0)).toBe("กรุงเทบ");
  expect(read({ กรุงเทพ: 0.2 })).toBe("กรุงเทบ");
  expect(read({ กรุงเทพ: 0.5 })).toBe("กรุงเทพ");
  // a half-written word earns nothing
  expect(read(["กรุงเทพม"])).toBe("กรุงเทบ");
});

test("boost finds a word that starts inside a false start", () => {
  const chars = ["<blank>", "<unk>", " ", ..."abcd"];
  // the model writes English in lower case
  let s = new Search(new Boost(["ABAC"], chars));
  s.extend(logits(chars, heard("ababad", { c: -2.0 })), chars.length);
  expect(ctc(chars, s.path())).toBe("ababac");
  const warn = spyOn(console, "warn").mockImplementation(() => {});
  // punctuation reads as a space, and the model writes no digits
  s = new Search(new Boost(["A-Ba", "ab1"], chars));
  expect(warn.mock.calls.map((c) => String(c[0]))).toEqual(['boost word "ab1" left out: the model never writes "1"']);
  warn.mockRestore();
  s.extend(logits(chars, heard("a bd", { a: -2.0 })), chars.length);
  expect(ctc(chars, s.path())).toBe("a ba");
});
