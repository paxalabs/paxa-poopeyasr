# Paxa PoopeyASR for JavaScript

Thai and English speech recognition (ASR, speech-to-text) in the browser, on the visitor's own device. It runs
[Paxa PoopeyASR](https://paxalabs.com/models/paxa-poopeyasr) on WebGPU where the browser has it, and on the CPU in
WebAssembly SIMD where it does not. The audio never leaves the device.

- Thai, English, and Thai with English words in it
- A start and end time for every word and syllable
- Word boost: names and terms you list win where the model heard something close to them
- Subtitles (SRT, WebVTT) that break between words, never inside one
- Recordings of any length, in any format the browser can decode, video included
- The same text and syllable times as the Python package on 16 kHz audio, to the hundredth of a second

## Install

```bash
npm install @paxalabs/poopeyasr
```

## Use

```js
import { load, toSrt } from "@paxalabs/poopeyasr";

const model = await load({ onProgress: (loaded, total) => console.log(loaded, total) });
const result = await model.transcribe(file);       // a File or Blob, an ArrayBuffer, or 16 kHz mono samples
console.log(result.text);
console.log(result.words.slice(0, 3));             // [{ start: 0.12, end: 0.5, text: "สวัสดี" }, ...]
const srt = toSrt(result);
```

`load()` downloads the int8 weights (57 MB) from `https://weights.paxalabs.com/paxa-poopeyasr-50m/`, checks their
SHA-256, keeps them in the browser's Cache Storage, and starts the model in a worker: the page stays responsive while
it reads. A later visit loads the model from the cache in a few tens of milliseconds. `model.device` says where it
runs, `"webgpu"` or `"cpu"`; pass `device` to `load()` to choose.

Recordings longer than 30 seconds are cut at pauses and read piece by piece. `transcribe` takes an `onProgress(done,
total)` called after each piece and an `AbortSignal` to stop it:

```js
const controller = new AbortController();
const result = await model.transcribe(file, {
  signal: controller.signal,
  onProgress: (done, total) => console.log(`${done} of ${total}`),
});
```

`model.dispose()` stops the worker and frees the model's memory.

## Word boost

```js
const result = await model.transcribe(file, { boost: ["Paxa Labs", "กะหล่ำปีแดง"] });
```

A boost word wins where the model heard something close to it, and changes nothing elsewhere. Raise `boostScore`
(2 unless given) to favour the words more, at the risk of hearing them where they were not said, or give each word
its own score with an object (`{ "Paxa Labs": 3 }`). The model writes numbers as words, so a boost word with digits is
left out with a console warning, and punctuation in one reads as a space ("Wi-Fi" as "wi fi").

## Subtitles and word times

`words(result)`, `cues(result, options)`, `toSrt(result, options)` and `toVtt(result, options)` work on any
transcript, on the page. A cue starts after a pause of `pauseSeconds` (0.6) and before it would pass `maxChars` (40)
on screen or last longer than `maxSeconds` (6).

Thai words come from the browser's `Intl.Segmenter`, where the Python package uses PyThaiNLP: the two can split a
phrase differently (`Intl.Segmenter` writes "ผู้" "เชี่ยวชาญ" where PyThaiNLP writes "ผู้เชี่ยวชาญ"), so word lists and
cue breaks can differ. The text and the syllable times are the same.

## Speed

Measured in Chromium on an Apple M5 Pro, decoding the file included:

| Recording | WebGPU | CPU (WebAssembly) |
| --- | --- | --- |
| 5 s | 28 ms | 0.22 s |
| 26 s | 133 ms | 1.5 s |
| 75 s | 355 ms | 3.7 s |

## Other runtimes

The engine runs without a browser too: in Bun, Node and Deno on the CPU, and on WebGPU in Deno
(`--unstable-webgpu`).

```js
import { Engine } from "@paxalabs/poopeyasr/engine";
import { fetchModel } from "@paxalabs/poopeyasr/fetch";

const { config, file } = await fetchModel();
const engine = await Engine.create(config, file);
const result = await engine.transcribe(samples);   // 16 kHz mono Float32Array
```

## Browser support

WebGPU runs in current Chrome, Edge and Safari, and in Firefox on Windows. Every current browser runs the CPU
path. The worker is started with `new Worker(new URL("./worker.js", import.meta.url), { type: "module" })`, which
current bundlers follow.

## License

The code is Apache 2.0 (`LICENSE`). The weights are not in this package: `load()` downloads them from Paxa's copy of
[paxalabs/paxa-poopeyasr-50m](https://huggingface.co/paxalabs/paxa-poopeyasr-50m), under CC BY-SA 4.0.

- **Using it:** please credit **"Paxa PoopeyASR by Paxa Labs"** with a link to the
  [model page](https://paxalabs.com/models/paxa-poopeyasr). The package exports the credit as `ATTRIBUTION`.
- **Sharing the weights or a model made from them** (fine-tuned, distilled, quantized, merged, converted): you must
  credit them the same way, state your changes, and keep CC BY-SA 4.0.

## Development

```bash
bun install
bun test                     # the tests that need no model
POOPEYASR_TEST_MODEL=<model folder> POOPEYASR_TEST_GOLDEN=<golden folder> bun test
npm run typecheck
npm run build                # dist/
```

The model tests compare the port with the Python package on real speech: `tools/golden.py` writes the golden folder
from a folder of 16 kHz float32 clips. The CPU kernels are C in `wasm/kernels.c`; `tools/wasm.sh` compiles them into
`src/kernels.ts` (it needs a clang with the wasm32 target and a wasm linker).
