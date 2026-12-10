// The port against the Python package on real speech, on the CPU
// backend: set POOPEYASR_TEST_MODEL to a folder with config.json and
// model.int8.safetensors, and POOPEYASR_TEST_GOLDEN to the folder
// tools/golden.py wrote. The tests skip without them.

import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Cpu } from "../src/cpu.ts";
import { Engine } from "../src/engine.ts";
import { cutPoints } from "../src/levels.ts";
import { mel } from "../src/mel.ts";
import { places } from "../src/net.ts";
import { readSafetensors, readWeights, type Config } from "../src/weights.ts";

const MODEL = process.env.POOPEYASR_TEST_MODEL;
const GOLDEN = process.env.POOPEYASR_TEST_GOLDEN;

const bytes = (path: string) => {
  const b = readFileSync(path);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
};

const maxDiff = (a: Float32Array, b: Float32Array) => {
  expect(a.length).toBe(b.length);
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
};

// Bun runs a skipped describe's body, so the files are read only when set.
if (!MODEL || !GOLDEN) test.skip("against the Python package", () => {});
else describe("against the Python package", async () => {
  const config = JSON.parse(readFileSync(join(MODEL!, "config.json"), "utf8")) as Config;
  const file = bytes(join(MODEL!, "model.int8.safetensors"));
  const golden = JSON.parse(readFileSync(join(GOLDEN!, "golden.json"), "utf8"));
  const tensors = readSafetensors(bytes(join(GOLDEN!, "golden.safetensors")));
  const f32 = (name: string) => {
    const t = tensors.get(name)!;
    return new Float32Array(t.bytes.slice().buffer);
  };
  const engine = await Engine.create(config, file, "cpu");
  const weights = readWeights(config, file);
  const cpu = await Cpu.create(weights);

  for (const [clip, g] of Object.entries<any>(golden.clips)) {
    const wav = f32(`${clip}.wav`);

    test(`${clip}: cuts`, () => expect(cutPoints(wav)).toEqual(g.cuts));

    if (g.frames !== undefined) {
      test(`${clip}: features and logits`, async () => {
        const m = mel(wav);
        expect(m.n).toBe(g.frames);
        expect(maxDiff(m.x, f32(`${clip}.mel`))).toBeLessThan(1e-4);
        const p = (await places(cpu, weights, m.x, m.rows, m.n))!;
        expect(p.spans).toEqual(g.spans);
        expect([...p.slot]).toEqual([...new Int32Array(tensors.get(`${clip}.slot`)!.bytes.slice().buffer)]);
        expect(maxDiff(p.logits, f32(`${clip}.logits`))).toBeLessThan(5e-4);
      });
    }

    test(`${clip}: transcript`, async () => {
      const r = await engine.transcribe(wav);
      expect(r.text).toBe(g.transcribe.text);
      expect(r.syllables).toEqual(g.transcribe.syllables);
      expect(r.words.map((w) => w.text).join("")).toBe(g.transcribe.words.map((w: any) => w.text).join(""));
    }, 60_000);

    // as tools/golden.py feeds a live stream: 100 ms at a time
    for (const [name, boost] of [["live", undefined], ["live_boost", golden.boost]] as const) {
      test(`${clip}: ${name}`, async () => {
        const warn = console.warn;
        console.warn = () => {};
        const stream = engine.stream({ boost });
        const feeds: string[] = [];
        for (let i = 0; i < wav.length; i += 1600) feeds.push((await stream.feed(wav.subarray(i, i + 1600))).text);
        const r = await stream.finish();
        console.warn = warn;
        expect(feeds).toEqual(g[name].feeds);
        expect(r.text).toBe(g[name].result.text);
        expect(r.syllables).toEqual(g[name].result.syllables);
        expect(r.words.map((w) => w.text).join("")).toBe(g[name].result.words.map((w: any) => w.text).join(""));
      }, 60_000);
    }

    test(`${clip}: boosted transcript`, async () => {
      const warn = console.warn;
      console.warn = () => {};
      const r = await engine.transcribe(wav, { boost: golden.boost });
      console.warn = warn;
      expect(r.text).toBe(g.boost.text);
      expect(r.syllables).toEqual(g.boost.syllables);
    }, 60_000);
  }
});
