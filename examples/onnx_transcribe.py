"""Paxa PoopeyASR on ONNX Runtime, with numpy, onnxruntime and soundfile only (no torch).

    pip install onnxruntime numpy soundfile
    python onnx_transcribe.py ONNX_DIR clip.wav [--int8] [--stream]

ONNX_DIR is the model repo's onnx/ folder (model.onnx, stream.onnx and read.onnx, or the .int8 ones). The text is
the same as the Python package's poopeyasr.load().transcribe(clip) (stream=True with --stream), on 16 kHz audio.

    from onnx_transcribe import Recognizer
    model = Recognizer("onnx")                       # or Recognizer("onnx", int8=True)
    model.transcribe(samples)                        # 16 kHz mono float32 -> {"text", "syllables"}
    s = model.stream(); s.feed(piece) ...; s.finish()  # a live stream, as infer.py's Stream

The graphs hold the network; this file holds the rest: the features (log-mel, as the package's infer.Mel), the
syllable times and the CTC reading of the logits, cutting recordings longer than 30 s at pauses, and the live
stream's bookkeeping (each part follows src/poopeyasr/infer.py and api.py line for line).
"""
import json, os, sys
import numpy as np
import onnxruntime as ort

SR, NFFT, HOP, NMEL = 16000, 400, 160, 128
BACK, SLOTS = 12, 8                  # a stream's frames see 12 chunks back; a reading looks 8 syllables back
MAX_S, MIN_S = 30.0, 15.0            # a recording longer than 30 s is cut at its quietest point 15 to 30 s in


def _mel_filters():
    def h2m(f):
        f = np.asarray(f, np.float64); m = 3.0 * f / 200.0; lo = f >= 1000.0
        return np.where(lo, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), m)
    def m2h(m):
        m = np.asarray(m, np.float64); f = 200.0 * m / 3.0; lo = m >= 15.0
        return np.where(lo, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), f)
    fft = np.linspace(0, SR / 2, NFFT // 2 + 1); pts = m2h(np.linspace(h2m(0.0), h2m(8000.0), NMEL + 2)); d = np.diff(pts)
    slopes = pts[None, :] - fft[:, None]; down = -slopes[:, :-2] / d[:-1]; up = slopes[:, 2:] / d[1:]
    fb = np.maximum(0, np.minimum(down, up)) * (2.0 / (pts[2:NMEL + 2] - pts[:NMEL]))[None]
    return fb.astype(np.float32)


FB = _mel_filters()                                                       # [201, 128], Slaney mel to 8 kHz
WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)).astype(np.float32)   # periodic Hann


def mel_rows(padded, m0, m1):
    """log10 mel rows m0 .. m1 - 1 [rows, 128] of a buffer whose first 200 samples are the reflection the clip's
    features start with (row m covers padded[m * 160 : m * 160 + 400]); fewer rows when the buffer ends sooner"""
    seg = padded[m0 * HOP:max(m0, m1 - 1) * HOP + NFFT]
    k = min(m1 - m0, (len(seg) - NFFT) // HOP + 1) if len(seg) >= NFFT else 0
    if k <= 0:
        return np.zeros((0, NMEL), np.float32)
    fr = seg[np.arange(k)[:, None] * HOP + np.arange(NFFT)] * WIN
    power = np.square(np.abs(np.fft.rfft(fr.astype(np.float64), axis=1))).astype(np.float32)
    # einsum, not @: a BLAS matmul leaves its threads spinning, which slows onnxruntime's next run up to 2x
    return np.log10(np.maximum(np.einsum("ij,jk->ik", power, FB), np.float32(1e-10)))


def features(wav):
    """16 kHz samples -> the features of the sound [n, 128], n = len(wav) // 160 (infer.Mel, without the rows after
    the sound, which the network never reads)"""
    n = len(wav) // HOP
    T = max(100, -(-n // 100) * 100)
    x = np.pad(np.asarray(wav, np.float32), (0, max(0, T * HOP - len(wav))))
    rows = mel_rows(np.pad(x, (NFFT // 2, NFFT // 2), mode="reflect"), 0, n)
    if not n:
        return rows
    return (np.maximum(rows, rows.max() - np.float32(8)) + np.float32(4)) / np.float32(4)


def cut_points(wav, max_s=MAX_S, min_s=MIN_S, win_s=0.1):
    """sample positions [0, ..., len(wav)] cutting a long recording into pieces of at most max_s seconds, each cut at
    the quietest win_s window between min_s and max_s into its piece (the package's api.cut_points)"""
    n, hop = len(wav), int(SR * win_s)
    cuts = [0]
    while n - cuts[-1] > max_s * SR:
        a = cuts[-1] + int(min_s * SR)
        b = cuts[-1] + int(max_s * SR) - hop
        e = np.sqrt(np.mean(np.square(wav[a:b - (b - a) % hop].reshape(-1, hop)), 1))
        cuts.append(a + int(np.argmin(e)) * hop + hop // 2)
    return cuts + [n]


def ends_of(v, last):
    """a syllable's verdicts -> the frames that end a syllable (a clip with none has one syllable)"""
    e = np.nonzero(v)[0]
    return np.array([len(v) - 1]) if last and not len(e) else e


class Recognizer:
    def __init__(self, path, int8=False, threads=0):
        """path: the folder with the graphs; threads: onnxruntime's intra-op threads (0: its default)"""
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        # fold each int8 weight's dequantization into the graph once, at load: the same numbers, computed once
        opt.add_session_config_entry("session.disable_quant_qdq", "1")
        tag = ".int8" if int8 else ""
        self.whole, self.step, self.reader = [
            ort.InferenceSession(os.path.join(path, name + tag + ".onnx"), opt, providers=["CPUExecutionProvider"])
            for name in ("model", "stream", "read")]
        cfg = json.loads(self.whole.get_modelmeta().custom_metadata_map["config"])
        self.chars, self.chunk, self.df, self.lf = cfg["chars"], cfg.get("chunk_ms", 640) // 20, cfg["df"], cfg["lf"]

    def text(self, toks, slots, spans):
        """the places' best characters in order, each with its syllable -> the text (CTC) and each syllable's span"""
        per = {}; prev = 0
        for t, k in zip(toks, slots):
            if t != prev and t > 1:
                per[k] = per.get(k, "") + self.chars[t]
            prev = t
        syl = [{"start": round(spans[k][0] * 0.02, 2), "end": round(spans[k][1] * 0.02, 2), "text": per[k]}
               for k in sorted(per)]
        return {"text": "".join(s["text"] for s in syl), "syllables": syl}

    def read(self, wav):
        """a clip of at most 30 s, whole -> {"text", "syllables"} (infer.Model.transcribe)"""
        x = features(wav)
        n = len(x)
        if n < 2:
            return {"text": "", "syllables": []}
        logits, slots, ends = self.whole.run(None, {"features": x})
        olen, k = (n - 1) // 2 + 1, len(ends)
        spans = [(int(ends[j - 1]) + 1 if j else 0, int(ends[j]) + 1 if j < k - 1 else olen) for j in range(k)]
        return self.text(logits.argmax(-1).tolist(), slots.tolist(), spans)

    def transcribe(self, wav, stream=False):
        """16 kHz mono samples of any length -> {"text", "syllables"}, times in seconds: pieces of at most 30 s cut at
        pauses, each read whole (the package's Recognizer.transcribe), or the whole as a live stream reads it"""
        wav = np.asarray(wav, np.float32)
        if stream:
            s = self.stream()
            s.feed(wav)
            return s.finish()
        cuts, texts, syl = cut_points(wav), [], []
        for a, b in zip(cuts, cuts[1:]):
            r = self.read(wav[a:b])
            if r["text"]:
                texts.append(r["text"].strip())
            t0, t1 = a / SR, b / SR
            syl += [{"start": round(min(s["start"] + t0, t1), 2), "end": round(min(s["end"] + t0, t1), 2),
                     "text": s["text"]} for s in r["syllables"]]
        return {"text": " ".join(texts), "syllables": syl}

    def stream(self, peak=None):
        return Stream(self, peak)


class Stream:
    """A live stream (infer.py's Stream): 640 ms chunks, each read by the frame net twice (when it arrives, and with
    the chunk after it over the stored inputs of the 12 chunks before); the syllables heard in a chunk are read with
    8 before them and are final one chunk later. feed() returns the text made final so far; finish() all of it."""

    def __init__(self, model, peak=None):
        self.m, self.ch, self.fixed = model, model.chunk, peak
        self.buf = np.zeros(0, np.float32); self.rows = np.zeros((0, NMEL), np.float32); self.peak = -1e9
        self.s = 0
        self.cache = np.zeros((model.lf, 0, model.df), np.float32); self.cc = np.zeros(0, np.int64)
        self.proj = np.zeros((0, model.df), np.float32)
        self.states, self.v, self.done = [], np.zeros(0, bool), False
        self.toks, self.slots, self.spans = [], [], []

    def _padded(self, end):
        b = self.buf
        head = b[1:201][::-1] if len(b) > 200 else np.pad(b, (0, 201 - len(b)))[1:201][::-1]
        return np.concatenate([head, b if not end else self._tail(b)])

    def _tail(self, b):
        """at the end: zeros to whole seconds, then the reflection"""
        z = np.pad(b, (0, -(-len(b) // SR) * SR - len(b)))
        return np.concatenate([z, z[-201:-1][::-1]])

    def _mel(self, upto):
        have = len(self.rows)
        if upto > have:
            r = mel_rows(self._padded(self.done), have, upto); self.rows = np.concatenate([self.rows, r])
            if self.fixed is None and r.size:
                self.peak = max(self.peak, float(r.max()))
        pk = self.fixed if self.fixed is not None else self.peak
        return (np.maximum(self.rows[:upto], np.float32(pk - 8.0)) + np.float32(4)) / np.float32(4)

    def feed(self, piece):
        self.buf = np.concatenate([self.buf, np.asarray(piece, np.float32)])
        while True:
            u1 = (self.s + 1) * self.ch
            if (2 * u1 + 1) * HOP + 200 > len(self.buf) or (2 * u1 + 2) * HOP > len(self.buf):
                break
            self._read(self.s, u1, None)
        return self.m.text(self.toks, self.slots, self.spans)

    def finish(self):
        self.done = True; n = len(self.buf) // HOP; olen = (n - 1) // 2 + 1 if n >= 2 else 0
        if olen:
            C = (olen - 1) // self.ch + 1
            while self.s < C:
                self._read(self.s, min((self.s + 1) * self.ch, olen), olen if self.s == C - 1 else None)
        return self.m.text(self.toks, self.slots, self.spans)

    def _read(self, s, u1, olen):
        ch, last = self.ch, olen is not None
        u0 = max(0, (s - 1) * ch); n = len(self.buf) // HOP
        m0 = max(0, 2 * u0 - 4); base = m0 // 2; upto = min(n, 2 * u1 + 2) if last else 2 * u1 + 2
        x = self._mel(upto)[m0:]
        x = np.pad(x, ((0, max(0, 2 * (u1 + 1) - m0 - len(x))), (0, 0)))         # rows past the sound: zero
        qc = np.arange(u0, u1) // ch; kc = np.concatenate([self.cc, qc])
        mask = qc[:, None] - kc[None, :] <= BACK
        if last:
            mask &= np.r_[np.ones(len(self.cc), bool), np.arange(u0, u1) < olen][None]
        fin = int((qc < s).sum())                                                  # the frames of chunk s - 1
        prev = self.states[s - 2][-1:] if s >= 2 else np.zeros((0, self.m.df), np.float32)
        front, cache, h, cut = self.m.step.run(None, {
            "features": x, "skip": np.array(u0 - base, np.int64),
            "limit": np.array(olen - base if last else np.iinfo(np.int64).max, np.int64),
            "past_front": self.proj[max(0, u0 - 30):u0], "past_cache": self.cache, "mask": mask, "prev_state": prev})
        self.proj = np.concatenate([self.proj[:u0], front])
        self.cache = np.concatenate([self.cache, cache[:, :fin]], 1)
        self.cc = np.concatenate([self.cc, qc[:fin]]); keep = self.cc >= s - BACK
        self.cache, self.cc = self.cache[:, keep], self.cc[keep]
        if fin:
            self.states.append(h[:fin])                                            # chunk s - 1, final
        # the cut on [the frame before chunk s - 1, chunks s - 1 and s]: each frame beside the next one, the last
        # beside zeros (used at the end; else its verdict waits for the next frame)
        e = olen if last else u1; w0 = max(0, (s - 1) * ch - 1)
        v = cut[:, 1] > 0
        self.v = np.r_[self.v[:w0], v if last else np.r_[v[:-1], False]]
        ends = ends_of(self.v[:e], last)
        m = len(ends) if last else int((ends + 1 < e).sum())
        a = int((ends + 1 < (s - 1) * ch).sum()) if s >= 1 else 0
        z = m if last else (int((ends + 1 < s * ch).sum()) if s >= 1 else 0)
        if z > a:
            s0 = max(a - SLOTS, 0); f0 = int(ends[s0 - 1]) + 1 if s0 else 0; f1 = e if last else int(ends[m - 1]) + 1
            c0 = f0 // ch; st = np.concatenate(self.states[c0:] + [h[fin:]])[f0 - c0 * ch:f1 - c0 * ch]
            seg = np.minimum(np.searchsorted(ends[s0:m] - f0, np.arange(f1 - f0), side="left"), m - s0 - 1)
            logits, slot = self.m.reader.run(None, {"states": st, "segments": seg.astype(np.int64)})
            for t, k in zip(logits.argmax(-1).tolist(), slot.tolist()):
                if a - s0 <= k < z - s0:
                    self.toks.append(int(t)); self.slots.append(int(k) + s0)
            for k in range(a, z):
                self.spans.append((int(ends[k - 1]) + 1 if k else 0, int(ends[k]) + 1 if k < m - 1 or not last else e))
        self.s = s + 1


if __name__ == "__main__":
    import soundfile as sf
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    wav, sr = sf.read(args[1], dtype="float32", always_2d=True)
    if sr != SR:
        sys.exit("16 kHz audio please (this file is %d Hz): ffmpeg -i in.m4a -ac 1 -ar 16000 out.wav" % sr)
    model = Recognizer(args[0], int8="--int8" in sys.argv)
    print(json.dumps(model.transcribe(wav.mean(1), stream="--stream" in sys.argv), ensure_ascii=False, indent=1))
