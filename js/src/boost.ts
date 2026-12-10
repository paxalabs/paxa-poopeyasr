// Word boost, as the Python package's boost.py: names and terms the
// recognizer should prefer when it is unsure. With boost words, a beam
// search picks the characters that score best on
//
//   log P(the characters at the places) + score x (the characters of the
//   boost words found in the text)
//
// so a boost word wins where the model heard something close to it.
// Where no boost word is close, the text is the model's own.

/** A boost word's bonus for each of its characters, in natural log
 * probability. */
export const SCORE = 2.0;
const BEAM = 8;
// A place tries its BEAM likeliest characters this close to its
// likeliest (log probability), and any this close that carries a boost
// word on.
const NEAR = 8.0;

const SEPARATOR = /[\p{P}\p{S}\p{Z}]/u;

/** Boost words over the model's characters: a list (each character worth
 * `score`) or a record word -> score. The model writes English in lower
 * case, numbers as words, and no punctuation: punctuation in a boost word
 * reads as a space ("Wi-Fi" as "wi fi"), and a word with characters the
 * model never writes, such as digits, is left out with a warning. */
export class Boost {
  // A trie of the words with Aho-Corasick fail links: a node is the
  // longest end of the text that begins a word.
  private readonly next: Map<number, number>[] = [new Map()];
  private readonly fail: number[] = [0];
  readonly gain: number[] = [0];
  /** The bonus of the longest word that ends at a node. */
  readonly hit: number[];
  /** The characters that carry a word on from a node. */
  readonly ahead: Set<number>[];
  private readonly memo: Map<number, number>[];

  constructor(words: string[] | Record<string, number>, chars: string[], score = SCORE) {
    const ids = new Map<string, number>();
    chars.forEach((c, i) => {
      if (i > 1) ids.set(c, i);
    });
    const scored: [string, number][] = Array.isArray(words)
      ? [...new Set(words)].map((w) => [w, score])
      : Object.entries(words);
    const won = [0];
    for (const [w, sc] of scored.sort((a, b) => b[1] - a[1])) {
      const t = [...w.toLowerCase()]
        .map((c) => (!ids.has(c) && SEPARATOR.test(c) ? " " : c))
        .join("")
        .split(/\s+/)
        .filter(Boolean)
        .join(" ");
      const bad = [...new Set([...t].filter((c) => !ids.has(c)))].sort();
      if (bad.length || !t) {
        console.warn(`boost word ${JSON.stringify(w)} left out: the model never writes ${bad.map((c) => JSON.stringify(c)).join(" ")}`);
        continue;
      }
      let s = 0;
      for (const c of t) {
        const id = ids.get(c)!;
        if (!this.next[s].has(id)) {
          this.next[s].set(id, this.next.length);
          this.next.push(new Map());
          this.fail.push(0);
          this.gain.push(this.gain[s] + sc);
          won.push(0);
        }
        s = this.next[s].get(id)!;
      }
      won[s] = Math.max(won[s], sc * t.length);
    }
    const order = [...this.next[0].values()];
    for (let i = 0; i < order.length; i++) {
      const u = order[i];
      for (const [c, v] of this.next[u]) {
        let f = this.fail[u];
        while (f && !this.next[f].has(c)) f = this.fail[f];
        this.fail[v] = this.next[f].get(c) ?? 0;
        order.push(v);
      }
    }
    this.hit = this.next.map(() => 0);
    this.ahead = this.next.map(() => new Set<number>());
    this.ahead[0] = new Set(this.next[0].keys());
    for (const v of order) {
      this.hit[v] = won[v] || this.hit[this.fail[v]];
      this.ahead[v] = new Set([...this.next[v].keys(), ...this.ahead[this.fail[v]]]);
    }
    this.memo = this.next.map(() => new Map());
  }

  /** The node after node s and character t. */
  move(s: number, t: number): number {
    const m = this.memo[s];
    let to = m.get(t);
    if (to === undefined) {
      let u = s;
      while (u && !this.next[u].has(t)) u = this.fail[u];
      to = this.next[u].get(t) ?? 0;
      m.set(t, to);
    }
    return to;
  }
}

interface Hyp {
  /** log P */
  l: number;
  /** the boost words' bonus */
  w: number;
  /** the tokens after the settled ones */
  tail: number[];
}

/** The best path through the places as they come: extend(logits) with
 * more places, path() the character (token) at each place so far. A
 * path's score is its log probability plus the bonus of each boost word
 * it writes; while a word is half written, the half counts, so the path
 * survives the beam until the word is done or broken. */
export class Search {
  private fixed: number[] = [];
  // "node last" -> hypothesis, in Python's dict order
  private hyps = new Map<string, Hyp>([["0 -1", { l: 0, w: 0, tail: [] }]]);

  constructor(
    private readonly b: Boost,
    private readonly beam = BEAM,
  ) {}

  /** More places: their logits, [places][classes] row-major. */
  extend(logits: Float32Array, classes: number): void {
    const b = this.b;
    const row = new Float32Array(classes);
    for (let p = 0; p < logits.length / classes; p++) {
      // log softmax, rounded to float32 as torch gives it
      const x = logits.subarray(p * classes, (p + 1) * classes);
      let top = -Infinity;
      for (const v of x) top = Math.max(top, v);
      let sum = 0;
      for (const v of x) sum += Math.exp(v - top);
      const lse = top + Math.log(sum);
      for (let c = 0; c < classes; c++) row[c] = x[c] - lse;
      let most = -Infinity;
      for (const v of row) most = Math.max(most, v);
      // the bar in float32, as numpy compares
      const bar = Math.fround(most - NEAR);
      const ok: number[] = [];
      for (let c = 0; c < classes; c++) if (row[c] >= bar) ok.push(c);
      const likely = [...ok].sort((u, v) => row[v] - row[u]).slice(0, this.beam);
      const chosen = new Set(likely);
      const more = ok.length > likely.length ? new Set(ok.filter((c) => !chosen.has(c))) : new Set<number>();
      const next = new Map<string, Hyp & { s: number }>();
      for (const [key, { l, w, tail }] of this.hyps) {
        const [s, last] = key.split(" ").map(Number);
        const extra = [...b.ahead[s]].filter((t) => more.has(t)).sort((u, v) => u - v);
        for (const t of [...likely, ...extra]) {
          const v = row[t];
          let s2 = s;
          let w2 = w;
          if (t !== last && t >= 2) {
            s2 = b.move(s, t);
            w2 = w + b.hit[s2];
          }
          const k2 = `${s2} ${t}`;
          const h = next.get(k2);
          if (!h || l + v + w2 > h.l + h.w) next.set(k2, { s: s2, l: l + v, w: w2, tail: [...tail, t] });
        }
      }
      const keys = [...next.keys()];
      const ranked = [...keys]
        .sort((u, v) => {
          const [hu, hv] = [next.get(u)!, next.get(v)!];
          return hv.l + hv.w + b.gain[hv.s] - (hu.l + hu.w + b.gain[hu.s]);
        })
        .slice(0, this.beam);
      let best = keys[0];
      for (const k of keys) {
        const [h, hb] = [next.get(k)!, next.get(best)!];
        if (h.l + h.w > hb.l + hb.w) best = k;
      }
      if (!ranked.includes(best)) ranked.push(best);
      this.hyps = new Map(ranked.map((k) => [k, next.get(k)!]));
      const tails = [...this.hyps.values()].map((h) => h.tail);
      if (tails.length === 1 || tails[0].length > 64) {
        let n = 0;
        while (n < tails[0].length && tails.slice(1).every((tl) => tl[n] === tails[0][n])) n++;
        if (n) {
          this.fixed.push(...tails[0].slice(0, n));
          for (const h of this.hyps.values()) h.tail = h.tail.slice(n);
        }
      }
    }
  }

  /** The token at each place on the best path, a half-written word given
   * no credit. */
  path(): number[] {
    let best: Hyp | undefined;
    for (const h of this.hyps.values()) if (!best || h.l + h.w > best.l + best.w) best = h;
    return [...this.fixed, ...best!.tail];
  }
}
