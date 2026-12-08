"""Speech to text for Thai and English, with a time span for each syllable. Whole clips, or a live stream.

    python infer.py MODEL_DIR clip.wav [--stream] [--weights fp32|bf16|int8]

    from infer import Model
    m = Model.load("MODEL_DIR")                       # model.safetensors and config.json
    m = Model.load("MODEL_DIR", weights="int8")       # or "bf16": model.int8.safetensors, model.bf16.safetensors
    m.transcribe(samples)                             # 16 kHz mono float samples, whole clip in view
    s = m.stream(); s.feed(piece) ...; s.finish()     # a live stream: {"text", "syllables": [{"start", "end", "text"}]}

A syllable ends at a frame where the cut, reading that frame's state and the next one's, says so (a clip's last
frame: with zeros as the next); the frames up to it are the syllable's. The stream reads 640 ms chunks: each chunk
goes through the frame net twice (when it arrives, and again with the chunk after it, over the stored states of the
12 chunks before), the syllables are cut on the states of that moment, and the syllables heard in a chunk are read
with those after them and 8 before them and are final one chunk later. A chunk is read once 50 ms of sound past it
have arrived (the features look that far ahead). Each step's work is bounded.

Three files hold the same weights: model.safetensors (fp32), model.bf16.safetensors (bfloat16) and
model.int8.safetensors (each linear layer's weight as int8 with one symmetric scale an output channel, scale = the
channel's largest magnitude / 127, rounded half to even; the boundary classifier, the convolutions, the embeddings
and the norms in fp32). Each loads into the same network, which computes in float32 unless `dtype` says otherwise.

Needs torch, numpy and safetensors (soundfile for the command line).
"""
import json, os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

SR, NFFT, HOP, NMEL = 16000, 400, 160, 128
FILES = {"fp32": "model.safetensors", "bf16": "model.bf16.safetensors", "int8": "model.int8.safetensors"}
BACK, SLOTS = 12, 8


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


class Mel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("fb", torch.from_numpy(_mel_filters()), persistent=False); self.register_buffer("win", torch.hann_window(NFFT), persistent=False)

    @torch.no_grad()
    def rows(self, padded, m0, m1):
        """log10 mel rows m0..m1-1 [m1 - m0, 128] of a buffer whose first 200 samples are the reflection the whole
        clip's features start with (row m covers padded[m * 160 : m * 160 + 400])"""
        if m1 <= m0: return torch.zeros(0, NMEL, device=self.fb.device)
        seg = padded[m0 * HOP:(m1 - 1) * HOP + NFFT]
        fr = seg.unfold(0, NFFT, HOP)[:m1 - m0] * self.win
        return torch.clamp(torch.fft.rfft(fr).abs().square() @ self.fb, min=1e-10).log10()

    @torch.no_grad()
    def forward(self, wav):
        """[N] float samples -> [1, T, 128] (T a multiple of 100, zero past the sound), frames: as the training's"""
        n = wav.shape[0] // HOP; T = max(100, -(-n // 100) * 100)
        if wav.shape[0] < T * HOP: wav = F.pad(wav, (0, T * HOP - wav.shape[0]))
        s = torch.stft(wav.float(), NFFT, HOP, window=self.win, center=True, pad_mode="reflect", return_complex=True)[..., :T]
        x = torch.clamp(s.abs().square().T @ self.fb, min=1e-10).log10()
        valid = torch.arange(T, device=wav.device) < n
        x = (torch.maximum(x, x[valid].max() - 8.0) + 4.0) / 4.0 if n else x
        return x.masked_fill(~valid[:, None], 0.0)[None], n


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d); self.n2 = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, 4 * d); self.f2 = nn.Linear(4 * d, d); self.h = heads

    def forward(self, x, mask, past=None):
        """x [1, Q, D]; past [1, P, D] the inputs of earlier frames (keys only); mask [Q, P + Q] or None"""
        y = self.n1(x if past is None else torch.cat([past, x], 1)); B, T, D = y.shape; Q = x.shape[1]
        q, k, v = self.qkv(y).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4); q = q[:, :, T - Q:]
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, Q, D))
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class Cut(nn.Module):
    """[a frame's state, the next frame's] [N, 2 df] -> [N, 2] logits, a syllable ends here (0: whole clip, 1: stream)"""
    def __init__(self, df, hidden):                                                   # hidden: one width (layers l1, l2) or several ([512, 512]: l1, l2, l3), GELU between
        super().__init__(); hs = [hidden] if isinstance(hidden, int) else [int(h) for h in hidden]; self.n = len(hs) + 1
        for i, (m, o) in enumerate(zip([2 * df] + hs, hs + [2])): setattr(self, "l%d" % (i + 1), nn.Linear(m, o))

    def forward(self, p):
        for i in range(1, self.n): p = F.gelu(getattr(self, "l%d" % i)(p))
        return getattr(self, "l%d" % self.n)(p)


class Net(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c; df, db, dc = c["df"], c["db"], c["dc"]
        self.c1 = nn.Conv2d(1, 32, 3, stride=2, padding=1); self.c2 = nn.Conv2d(32, 32, 3, stride=(1, 2), padding=1)
        self.proj = nn.Linear(32 * (((NMEL + 1) // 2 + 1) // 2), df); self.pos = nn.Conv1d(df, df, 31, padding=30, groups=16)
        self.fblocks = nn.ModuleList(Block(df, c["hf"]) for _ in range(c["lf"])); self.fnorm = nn.LayerNorm(df); self.cut = Cut(df, c["cut"]["hidden"])
        self.q = nn.Linear(df, c["nq"]); self.to_b = nn.Linear(c["nq"] * df, db); self.dur = nn.Embedding(64, db)
        self.bpos = nn.Conv1d(db, db, 15, padding=7, groups=16)
        self.bblocks = nn.ModuleList(Block(db, c["hb"]) for _ in range(c["lb"])); self.bnorm = nn.LayerNorm(db)
        self.cproj = nn.Linear(db, dc); self.rep = nn.Parameter(torch.zeros(c["upmax"], dc))
        self.cblocks = nn.ModuleList(Block(dc, c["hc"]) for _ in range(c["lc"])); self.cnorm = nn.LayerNorm(dc); self.ch = nn.Linear(dc, c["nch"] + 1)

    def front(self, x, olen, base=0):
        """mel rows [1, M, 128] from row 2 * base -> the convolutions' and the linear layer's output for frames base..
        [1, T, df] (frames from olen on zeroed before the second convolution, as in training). Frames base and
        base + 1 lack the rows before the slice, unless base is 0: the caller drops them."""
        h = F.relu(self.c1(x[:, None])); T = h.shape[2]
        valid = (base + torch.arange(T, device=x.device) < olen)[None, None, :, None]
        h = F.relu(self.c2(h * valid.to(h.dtype)))
        return self.proj(h.permute(0, 2, 1, 3).reshape(1, T, -1))

    def frames(self, x, n):
        """whole clip: [1, Tm, 128], sound frames -> frame states [1, T, df], frames"""
        olen = (n - 1) // 2 + 1 if n else 0; h = self.front(x, olen); T = h.shape[1]
        h = h + F.gelu(self.pos(h.transpose(1, 2))[..., :T]).transpose(1, 2)
        mask = (torch.arange(T, device=x.device) < olen)[None, None, None]
        for b in self.fblocks: h = b(h, mask)
        h = self.fnorm(h)
        return h[:, :olen], olen

    def read(self, h, seg, n):
        """frame states [1, T, df], each frame's slot [T], slots -> character logits [P, nch + 1], each place's slot [P]"""
        w = self.q(h[0]).float(); oh = F.one_hot(seg, n).float()                       # [T, nq], [T, K]
        e = torch.where(oh[..., None] > 0, w[:, None, :], -1e30)                      # [T, K, nq]
        a = torch.softmax(e, 0) * oh[..., None]
        c = torch.einsum("tkq,td->kqd", a, h[0].float()).reshape(n, -1).to(h.dtype)
        nfr = oh.sum(0).long()
        z = self.to_b(c[None]) + self.dur(nfr.clamp(max=63))[None]
        z = z + F.gelu(self.bpos(z.transpose(1, 2))).transpose(1, 2)
        for b in self.bblocks: z = b(z, None)
        z = self.bnorm(z)[0]
        pl = torch.clamp(self.c["up"] + 2 * (nfr // 12), max=self.c["upmax"])
        u = (self.cproj(z)[:, None, :] + self.rep[None].to(z.dtype))                    # [K, upmax, dc]
        keep = torch.arange(self.c["upmax"], device=z.device)[None] < pl[:, None]
        p = u[keep][None]; slot = torch.arange(n, device=z.device)[:, None].expand_as(keep)[keep]
        for b in self.cblocks: p = b(p, None)
        return self.ch(self.cnorm(p))[0], slot


def verdicts(net, hh, j, last):
    """frame states [T, df] (the reading of the moment) -> [T] bool: a syllable ends at the frame (the cut's output j:
    0 whole clip, 1 stream). The last frame's needs the next frame: at the clip's end the next is zeros, else it waits"""
    if not hh.shape[0]: return np.zeros(0, bool)
    p = torch.cat([hh, torch.cat([hh[1:], torch.zeros_like(hh[:1])])], -1) if last else torch.cat([hh[:-1], hh[1:]], -1)
    v = (net.cut(p)[:, j] > 0).cpu().numpy()
    return v if last else np.r_[v, False]


def ends_of(v, last):
    """the verdicts -> the frames that end a syllable (a clip with none has one syllable)"""
    e = np.nonzero(v)[0]
    return np.array([len(v) - 1]) if last and not len(e) else e


class Model:
    def __init__(self, net, cfg, device):
        self.net, self.cfg, self.dev = net, cfg, device; self.mel = Mel().to(device); self.dt = next(net.parameters()).dtype
        self.chars = cfg["chars"]; self.chunk = cfg.get("chunk_ms", 640) // 20

    @classmethod
    def load(cls, path, device=None, dtype=None, weights="fp32"):
        """weights: "fp32", "bf16" or "int8" (FILES); an int8 weight is its bytes times its channel's scale.
        dtype: the arithmetic, torch.float32 unless given (torch.bfloat16 suits a GPU)"""
        from safetensors.torch import load_file
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cfg = json.load(open(os.path.join(path, "config.json"))); net = Net(cfg)
        sd = load_file(os.path.join(path, FILES[weights]))
        for k in [k for k in sd if k.endswith(".weight_scale")]:
            w = k[:-len("_scale")]; sd[w] = sd[w].float() * sd.pop(k).float()[:, None]
        net.load_state_dict({k: v.float() for k, v in sd.items()}); net = net.to(device, dtype or torch.float32).eval()
        return cls(net, cfg, device)

    def text(self, toks, slots, spans):
        """the final places' best characters in order, each with its slot -> the text (CTC) and each syllable's span"""
        per = {}; prev = 0
        for t, k in zip(toks, slots):
            if t != prev and t > 1: per[k] = per.get(k, "") + self.chars[t]
            prev = t
        syl = [{"start": round(spans[k][0] * 0.02, 2), "end": round(spans[k][1] * 0.02, 2), "text": per[k]} for k in sorted(per)]
        return {"text": "".join(s["text"] for s in syl), "syllables": syl}

    @torch.no_grad()
    def transcribe(self, wav, stream=False):
        """16 kHz mono float samples -> {"text", "syllables"}: the whole clip in view, or as the stream reads it"""
        if stream:
            s = self.stream(); s.feed(wav); return s.finish()
        x, n = self.mel(torch.as_tensor(wav, dtype=torch.float32, device=self.dev))
        if n < 2: return {"text": "", "syllables": []}
        h, olen = self.net.frames(x.to(self.dt), n)
        ends = ends_of(verdicts(self.net, h[0], 0, True), True); k = len(ends)
        seg = torch.from_numpy(np.minimum(np.searchsorted(ends, np.arange(olen), side="left"), k - 1)).to(self.dev)
        logits, slot = self.net.read(h, seg, k)
        spans = [(int(ends[j - 1]) + 1 if j else 0, int(ends[j]) + 1 if j < k - 1 else olen) for j in range(k)]
        return self.text(logits.float().argmax(-1).tolist(), slot.tolist(), spans)

    def stream(self, peak=None):
        return Stream(self, peak)


class Stream:
    """A live stream (the module docstring). feed() returns the text made final so far; finish() all of it.
    peak: the features' level (the training's clips used each clip's own loudest frame; live, the loudest so far)."""

    def __init__(self, model, peak=None):
        self.m = model; self.net = model.net; self.ch = model.chunk; self.fixed = peak
        self.buf = np.zeros(0, np.float32); self.rows = torch.zeros(0, NMEL, device=model.dev); self.peak = -1e9
        self.s = 0                                                                     # the next chunk to read
        self.cache = [torch.zeros(1, 0, self.net.c["df"], device=model.dev, dtype=model.dt) for _ in self.net.fblocks]; self.cc = np.zeros(0, np.int64)
        self.proj = torch.zeros(1, 0, self.net.c["df"], device=model.dev, dtype=model.dt)    # the front's outputs before positions, for the positions' 30 frames back
        self.states = []; self.v = np.zeros(0, bool); self.done = False                # final frame states (a tensor a chunk), chunks before self.s; the verdicts so far
        self.toks, self.slots, self.spans = [], [], []

    def _padded(self, end):
        b = torch.as_tensor(self.buf, device=self.m.dev)
        head = torch.flip(b[1:201], [0]) if len(b) > 200 else F.pad(b, (0, 201 - len(b)))[1:201].flip(0)
        return torch.cat([head, b if not end else self._tail(b)])

    def _tail(self, b):
        """at the end: zeros to whole seconds, then the reflection, as the training's batches and features had"""
        N = len(b); P = -(-N // SR) * SR; z = F.pad(b, (0, P - N))
        return torch.cat([z, torch.flip(z[-201:-1], [0])])

    def _mel(self, upto):
        """the feature rows up to `upto` (exclusive), level-floored -> [1, upto, 128]"""
        have = self.rows.shape[0]
        if upto > have:
            r = self.m.mel.rows(self._padded(self.done), have, upto); self.rows = torch.cat([self.rows, r])
            if self.fixed is None and r.numel(): self.peak = max(self.peak, float(r.max()))
        pk = self.fixed if self.fixed is not None else self.peak
        return ((torch.maximum(self.rows[:upto], torch.tensor(pk - 8.0, device=self.m.dev)) + 4.0) / 4.0)[None]

    def feed(self, piece):
        self.buf = np.concatenate([self.buf, np.asarray(piece, np.float32)])
        while True:                                                                    # chunk s is read once its frames' features are whole
            u1 = (self.s + 1) * self.ch                                                # frames up to u1 - 1, which look at mel row 2 * u1 + 1
            if (2 * u1 + 1) * HOP + 200 > len(self.buf) or (2 * u1 + 2) * HOP > len(self.buf): break
            self._read(self.s, u1, None)
        return self.m.text(self.toks, self.slots, self.spans)

    def finish(self):
        self.done = True; n = len(self.buf) // HOP; olen = (n - 1) // 2 + 1 if n >= 2 else 0
        if olen:
            C = (olen - 1) // self.ch + 1
            while self.s < C: self._read(self.s, min((self.s + 1) * self.ch, olen), olen if self.s == C - 1 else None)
        return self.m.text(self.toks, self.slots, self.spans)

    @torch.no_grad()
    def _read(self, s, u1, olen):
        net, ch, dev, last = self.net, self.ch, self.m.dev, olen is not None
        u0 = max(0, (s - 1) * ch); n = len(self.buf) // HOP
        # the front for frames u0..u1-1 (mel rows from 2 * u0 - 4; one more frame past u1 for the second convolution)
        m0 = max(0, 2 * u0 - 4); base = m0 // 2; upto = min(n, 2 * u1 + 2) if last else 2 * u1 + 2
        x = self._mel(upto)[:, m0:]
        if x.shape[1] < 2 * (u1 + 1) - m0: x = F.pad(x, (0, 0, 0, 2 * (u1 + 1) - m0 - x.shape[1]))       # rows past the sound: zero, as in training
        p = net.front(x.to(self.m.dt), olen if last else 10 ** 9, base)[:, u0 - base:u1 - base]
        self.proj = torch.cat([self.proj[:, :u0], p], 1)
        lo = max(0, u0 - 30); pr = self.proj[:, lo:u1]
        h = (pr + F.gelu(net.pos(pr.transpose(1, 2))[..., :pr.shape[1]]).transpose(1, 2))[:, u0 - lo:]
        # the frame net: chunk s - 1 read again (final), chunk s read for the first time, over the stored final inputs
        qc = np.arange(u0, u1) // ch; kc = np.concatenate([self.cc, qc])
        mask = torch.from_numpy(qc[:, None] - kc[None, :] <= BACK).to(dev)[None, None]
        if last: mask = mask & torch.from_numpy(np.r_[np.ones(len(self.cc), bool), np.arange(u0, u1) < olen]).to(dev)[None, None, None]
        fin = int((qc < s).sum())                                                      # the frames of chunk s - 1
        for i, b in enumerate(net.fblocks):
            inp = h; h = b(h, mask, self.cache[i])
            self.cache[i] = torch.cat([self.cache[i], inp[:, :fin]], 1)
        self.cc = np.concatenate([self.cc, qc[:fin]]); keep = self.cc >= s - BACK
        self.cache = [c[:, torch.from_numpy(keep).to(dev)] for c in self.cache]; self.cc = self.cc[keep]
        h = net.fnorm(h)
        if fin: self.states.append(h[0, :fin])                                         # chunk s - 1, final
        # the cuts on the states of the moment (final before chunk s, the first reading in it): the verdicts from the
        # frame before chunk s - 1 on (theirs are new: their next frames are), the earlier ones kept; then the reading
        # that makes the slots heard in chunk s - 1 final
        e = olen if last else u1; w0 = max(0, (s - 1) * ch - 1); c0 = w0 // ch
        fs = torch.cat(self.states[c0:])[w0 - c0 * ch:] if s else h[0, :0]
        self.v = np.r_[self.v[:w0], verdicts(net, torch.cat([fs, h[0, fin:fin + e - s * ch]]), 1, last)]
        ends = ends_of(self.v[:e], last)
        m = len(ends) if last else int((ends + 1 < e).sum())
        a = int((ends + 1 < (s - 1) * ch).sum()) if s >= 1 else 0
        z = m if last else (int((ends + 1 < s * ch).sum()) if s >= 1 else 0)
        if z > a:
            s0 = max(a - SLOTS, 0); f0 = int(ends[s0 - 1]) + 1 if s0 else 0; f1 = e if last else int(ends[m - 1]) + 1
            c0 = f0 // ch; st = torch.cat(self.states[c0:] + [h[0, fin:]])[f0 - c0 * ch:f1 - c0 * ch]   # final states before chunk s, the moment's in it
            seg = torch.from_numpy(np.minimum(np.searchsorted(ends[s0:m] - f0, np.arange(f1 - f0), side="left"), m - s0 - 1)).to(dev)
            logits, slot = net.read(st[None], seg, m - s0); best = logits.float().argmax(-1).cpu().numpy(); slot = slot.cpu().numpy()
            for t, k in zip(best, slot):
                if a - s0 <= k < z - s0: self.toks.append(int(t)); self.slots.append(int(k) + s0)
            for k in range(a, z): self.spans.append((int(ends[k - 1]) + 1 if k else 0, int(ends[k]) + 1 if k < m - 1 or not last else e))
        self.s = s + 1


if __name__ == "__main__":
    import soundfile as sf
    w = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else "fp32"
    m = Model.load(sys.argv[1], weights=w); wav, sr = sf.read(sys.argv[2], dtype="float32", always_2d=True); wav = wav.mean(1)
    if sr != SR: sys.exit("16 kHz sound please (this file is %d Hz)" % sr)
    if "--stream" in sys.argv:
        s = m.stream()
        for i in range(0, len(wav), 1600): s.feed(wav[i:i + 1600])
        r = s.finish()
    else:
        r = m.transcribe(wav)
    print(json.dumps(r, ensure_ascii=False, indent=1))
