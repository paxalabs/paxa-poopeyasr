// The model's files from a web folder, kept in Cache Storage so a visit
// after the first loads them without the network.

import type { Config } from "./weights.ts";

/** Paxa's copy of the model: config.json and model.int8.safetensors. A
 * new release of the weights gets a new folder, so a file here never
 * changes. */
export const MODEL_URL = "https://weights.paxalabs.com/paxa-poopeyasr-50m/";
const WEIGHTS = "model.int8.safetensors";
// SHA-256 of MODEL_URL's weights, checked before they are kept.
const SHA256 = "7eab7579fcf01491119c088eccef7d009095bb6ff877d77f99d11ffaafef001a";
const CACHE = "paxa-poopeyasr";

const hex = (b: ArrayBuffer) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, "0")).join("");

async function get(
  url: string,
  cache: Cache | null,
  onProgress?: (loaded: number, total: number) => void,
  sha256?: string,
): Promise<ArrayBuffer> {
  const kept = await cache?.match(url);
  if (kept) return kept.arrayBuffer();
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`Could not download ${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress?.(loaded, total);
  }
  const out = new Uint8Array(loaded);
  let at = 0;
  for (const c of chunks) {
    out.set(c, at);
    at += c.length;
  }
  if (sha256 && hex(await crypto.subtle.digest("SHA-256", out)) !== sha256) {
    throw new Error(`${url} is not the published file: its SHA-256 differs`);
  }
  // A browser may refuse to keep it (private browsing, no space): the
  // next visit downloads it again.
  await cache?.put(url, new Response(out, { headers: { "content-type": "application/octet-stream" } })).catch(() => {});
  return out.buffer;
}

/** config.json and the int8 weights from the folder at `url`. */
export async function fetchModel(
  url = MODEL_URL,
  onProgress?: (loaded: number, total: number) => void,
): Promise<{ config: Config; file: ArrayBuffer }> {
  const base = url.endsWith("/") ? url : `${url}/`;
  // Cache Storage needs a secure context, and some private modes refuse it.
  const cache = typeof caches === "undefined" ? null : await caches.open(CACHE).catch(() => null);
  const config = JSON.parse(new TextDecoder().decode(await get(`${base}config.json`, cache))) as Config;
  const file = await get(`${base}${WEIGHTS}`, cache, onProgress, base === MODEL_URL ? SHA256 : undefined);
  return { config, file };
}
