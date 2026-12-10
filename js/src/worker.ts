// The model in a worker, so a transcription never holds up the page:
// index.ts starts it and talks to it in protocol.ts's messages.

import { Engine } from "./engine.ts";
import type { FromWorker, ToWorker } from "./protocol.ts";

const post = (m: FromWorker) => postMessage(m);
const fail = (e: unknown, id?: number) => {
  const { name, message } = e instanceof Error ? e : new Error(String(e));
  post({ type: "error", id, name, message });
};

let engine: Promise<Engine> | null = null;
const jobs = new Map<number, AbortController>();
// one transcription at a time on the device, in the order asked
let queue: Promise<unknown> = Promise.resolve();

addEventListener("message", ({ data }: MessageEvent<ToWorker>) => {
  if (data.type === "load") {
    engine = Engine.create(data.config, data.file, data.device);
    engine.then((e) => post({ type: "ready", device: e.device }), (e) => fail(e));
  } else if (data.type === "transcribe") {
    const { id, wav, boost, boostScore } = data;
    const job = new AbortController();
    jobs.set(id, job);
    queue = queue.then(async () => {
      try {
        const e = await engine!;
        const transcript = await e.transcribe(wav, {
          boost,
          boostScore,
          signal: job.signal,
          onProgress: (done, total) => post({ type: "progress", id, done, total }),
        });
        post({ type: "result", id, transcript });
      } catch (e) {
        fail(e, id);
      } finally {
        jobs.delete(id);
      }
    });
  } else {
    jobs.get(data.id)?.abort();
  }
});
