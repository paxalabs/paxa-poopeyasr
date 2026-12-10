// The model in a worker, so a transcription never holds up the page:
// index.ts starts it and talks to it in protocol.ts's messages.

import { Engine, type Transcript } from "./engine.ts";
import type { FromWorker, ToWorker } from "./protocol.ts";
import type { Stream } from "./stream.ts";

const post = (m: FromWorker) => postMessage(m);
const fail = (e: unknown, id?: number) => {
  const { name, message } = e instanceof Error ? e : new Error(String(e));
  post({ type: "error", id, name, message });
};

let engine: Promise<Engine> | null = null;
const jobs = new Map<number, AbortController>();
// each open stream, with the transcript it last sent
const streams = new Map<number, { live: Stream; sent?: Transcript }>();
// one job at a time on the device, in the order asked
let queue: Promise<unknown> = Promise.resolve();
const later = (job: () => Promise<void>) => {
  queue = queue.then(job).catch((e) => fail(e));
};

addEventListener("message", ({ data }: MessageEvent<ToWorker>) => {
  if (data.type === "load") {
    engine = Engine.create(data.config, data.file, data.device);
    engine.then((e) => post({ type: "ready", device: e.device }), (e) => fail(e));
  } else if (data.type === "transcribe") {
    const { id, wav, boost, boostScore } = data;
    const job = new AbortController();
    jobs.set(id, job);
    later(async () => {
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
  } else if (data.type === "cancel") {
    jobs.get(data.id)?.abort();
  } else if (data.type === "open") {
    const { stream, boost, boostScore } = data;
    later(async () => void streams.set(stream, { live: (await engine!).stream({ boost, boostScore }) }));
  } else if (data.type === "close") {
    later(async () => {
      streams.get(data.stream)?.live.close();
      streams.delete(data.stream);
    });
  } else {
    const { id, stream } = data;
    later(async () => {
      const s = streams.get(stream);
      try {
        if (!s) throw new Error("The stream has ended");
        if (data.type === "finish") {
          streams.delete(stream);
          post({ type: "result", id, transcript: await s.live.finish() });
        } else {
          const t = await s.live.feed(data.wav);
          post({ type: "result", id, transcript: t === s.sent ? undefined : (s.sent = t) });
        }
      } catch (e) {
        streams.delete(stream);
        fail(e, id);
      }
    });
  }
});
