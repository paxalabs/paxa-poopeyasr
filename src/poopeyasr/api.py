"""Load the model, read audio files of any length, and transcribe them."""
import os, shutil, subprocess
import numpy as np
import torch
from .boost import SCORE, Boost, Search
from .infer import FILES, SLOTS, SR, Model, ends_of, verdicts
from .subtitles import _spans, _word, tidy, words

REPO = "paxalabs/paxa-poopeyasr-50m"
MAX_S = 30.0        # the longest clip the model was trained and tested on
MIN_S = 15.0        # a long recording is cut at the quietest point between MIN_S and MAX_S into each piece


def load(model=REPO, weights="fp32", device=None):
    """A Hugging Face repo id or a local folder (config.json and the weights file) -> Recognizer.
    weights: "fp32", "bf16" or "int8" (the same accuracy; int8 is the smallest download)."""
    if weights not in FILES:
        raise ValueError("weights must be one of %s" % ", ".join(FILES))
    path = model if os.path.isdir(model) else _download(model, weights)
    return Recognizer(Model.load(path, device=device, weights=weights))


def _download(repo, weights):
    from huggingface_hub import snapshot_download
    try:
        from huggingface_hub.errors import GatedRepoError
    except ImportError:                                          # huggingface_hub before 0.23
        from huggingface_hub.utils import GatedRepoError
    try:
        return snapshot_download(repo, allow_patterns=["config.json", FILES[weights]])
    except GatedRepoError:
        raise RuntimeError("The weights need a free sign-up: accept the terms at https://huggingface.co/%s, "
                           "then log in with `hf auth login`." % repo) from None


def read_audio(path):
    """An audio or video file -> 16 kHz mono float32 samples. Uses ffmpeg when installed (any format), else
    soundfile (WAV, FLAC, OGG, MP3)."""
    if shutil.which("ffmpeg"):
        out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                              "-ar", str(SR), "-"], capture_output=True)
        if out.returncode:
            raise RuntimeError("ffmpeg could not read %s: %s" % (path, out.stderr.decode(errors="replace").strip()))
        return np.frombuffer(out.stdout, np.float32).copy()
    import soundfile as sf
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, SR)
        wav = resample_poly(wav, SR // g, sr // g).astype(np.float32)
    return wav


def cut_points(wav, max_s=MAX_S, min_s=MIN_S, win_s=0.1):
    """Sample positions [0, ..., len(wav)] that cut a long recording into pieces of at most max_s seconds, each cut
    at the quietest win_s window between min_s and max_s into its piece."""
    n, hop = len(wav), int(SR * win_s)
    cuts = [0]
    while n - cuts[-1] > max_s * SR:
        a = cuts[-1] + int(min_s * SR)
        b = cuts[-1] + int(max_s * SR) - hop
        e = np.sqrt(np.mean(np.square(wav[a:b - (b - a) % hop].reshape(-1, hop)), 1))
        cuts.append(a + int(np.argmin(e)) * hop + hop // 2)
    return cuts + [n]


def speech_end(wav, start, end, win_s=0.02, hold_s=0.1):
    """the time (seconds) speech stops in wav between start and end: hold_s after the last win_s window louder than
    halfway (in dB) between the recording's quiet and the loudest window from start to end. The quiet is the 10th
    percentile of the 30 s before end, digital silence left out; the bar is at least 6 dB above it and at most 40 dB
    under the loudest."""
    hop = int(SR * win_s)

    def level(a, b):
        x = wav[max(0, int(a * SR)):max(0, int(b * SR))]
        return np.sqrt(np.mean(np.square(x[:len(x) // hop * hop].reshape(-1, hop)), 1))

    e = level(start, end)
    if len(e) < 2 or not e.max():
        return end
    top = float(e.max())
    ctx = level(end - 30, end)
    ctx = ctx[ctx > 1e-6]                               # digital silence (padding) is not the room's quiet
    quiet = float(np.percentile(ctx, 10)) if len(ctx) else 0.0
    loud = np.nonzero(e >= max(top * 0.01, 2 * quiet, np.sqrt(top * quiet)))[0]
    if not len(loud):                                   # nothing stands out from the quiet: leave the end as it is
        return end
    return min(end, round(start + (int(loud[-1]) + 1) * win_s + hold_s, 2))


def _end_at_speech(syl, wav):
    """the model's last syllable runs to the end of the audio: end it where its speech ends"""
    if syl:
        syl = syl[:-1] + [dict(syl[-1], end=speech_end(wav, syl[-1]["start"], syl[-1]["end"]))]
    return syl


@torch.no_grad()
def _places(m, wav):
    """infer's Model.transcribe short of its last step: each place's character logits, the syllable each place is
    in, and each syllable's frames (None for no sound)"""
    x, n = m.mel(torch.as_tensor(wav, dtype=torch.float32, device=m.dev))
    if n < 2:
        return None
    h, olen = m.net.frames(x.to(m.dt), n)
    ends = ends_of(verdicts(m.net, h[0], 0, True), True); k = len(ends)
    seg = torch.from_numpy(np.minimum(np.searchsorted(ends, np.arange(olen), side="left"), k - 1)).to(m.dev)
    logits, slot = m.net.read(h, seg, k)
    spans = [(int(ends[j - 1]) + 1 if j else 0, int(ends[j]) + 1 if j < k - 1 else olen) for j in range(k)]
    return logits, slot.tolist(), spans


def _read(m, wav, boost):
    """m.transcribe(wav), the characters picked with the boost words"""
    if boost is None:
        return m.transcribe(wav)
    p = _places(m, wav)
    if p is None:
        return {"text": "", "syllables": []}
    s = Search(boost)
    s.extend(p[0])
    return m.text(s.path(), p[1], p[2])


class _Tap:
    """a stream's network, each reading kept with the number of syllables final before it"""

    def __init__(self, net, stream):
        self._net, self._s, self.seen = net, stream, []

    def __getattr__(self, k):
        return getattr(self._net, k)

    def read(self, h, seg, n):
        logits, slot = self._net.read(h, seg, n)
        self.seen.append((len(self._s.spans), logits, slot.cpu().numpy()))
        return logits, slot


class _Boosted:
    """infer's live stream, the characters picked with the boost words"""

    def __init__(self, model, boost):
        self.m, self.s, self.search = model, model.stream(), Search(boost)
        self.tap = self.s.net = _Tap(self.s.net, self.s)

    @property
    def buf(self):
        return self.s.buf

    def feed(self, piece):
        self.s.feed(piece)
        return self._text()

    def finish(self):
        self.s.finish()
        return self._text()

    def _text(self):
        seen, self.tap.seen = self.tap.seen, []
        for i, (a, logits, slot) in enumerate(seen):     # a reading makes the places of syllables a to z final, as
            z = seen[i + 1][0] if i + 1 < len(seen) else len(self.s.spans)     # infer's Stream._read keeps them
            s0 = max(a - SLOTS, 0)
            keep = (slot >= a - s0) & (slot < z - s0)
            self.search.extend(logits[torch.from_numpy(keep).to(logits.device)])
        return self.m.text(self.search.path(), self.s.slots, self.s.spans)


def _result(text, syl):
    syl = tidy(syl)
    return {"text": text, "words": words({"syllables": syl}), "syllables": syl}


class Live:
    """A live stream: feed(samples) returns the transcript made final so far, finish() all of it, each as
    {"text", "words", "syllables"}. Words more than OPEN syllables back are kept, not split again."""
    OPEN = 50

    def __init__(self, stream):
        self.s, self.kept, self.k = stream, [], 0          # the words kept, and the syllable after them

    def feed(self, piece):
        return self._result(self.s.feed(piece))

    def finish(self):
        r = self.s.finish()
        return self._result(dict(r, syllables=_end_at_speech(r["syllables"], self.s.buf)))  # buf: the audio fed

    def _result(self, r):
        syl = tidy(r["syllables"])
        new = _spans(syl, self.k)
        out = self.kept + [_word(syl, a, b) for a, b in new]
        for a, b in new:
            if b <= len(syl) - self.OPEN:
                self.kept.append(_word(syl, a, b)); self.k = b
        return {"text": r["text"], "words": out, "syllables": syl}


class Recognizer:
    """model.transcribe(file or samples) for recordings of any length; model.stream() for live audio."""

    def __init__(self, model):
        self.model = model

    def transcribe(self, audio, stream=False, boost=None, boost_score=SCORE):
        """A file path or 16 kHz mono float samples -> {"text", "words", "syllables"}, each word and syllable
        {"start", "end", "text"} with times in seconds. Recordings longer than 30 s are cut at pauses and read piece
        by piece; stream=True reads the audio as a live stream would instead. boost: words to favour, such as names
        and terms (a list, or a dict word -> score), each character worth boost_score."""
        wav = read_audio(audio) if isinstance(audio, (str, os.PathLike)) else np.asarray(audio, np.float32)
        bst = self._boost(boost, boost_score)
        if stream:
            s = self._stream(bst)
            s.feed(wav)
            r = s.finish()
            return _result(r["text"], _end_at_speech(r["syllables"], wav))
        cuts = cut_points(wav)
        texts, syl = [], []
        for a, b in zip(cuts, cuts[1:]):
            r = _read(self.model, wav[a:b], bst)
            if r["text"]:
                texts.append(r["text"].strip())
            t0, t1 = a / SR, b / SR                              # a piece's last frame may reach past its cut
            syl += [{"start": round(min(s["start"] + t0, t1), 2), "end": round(min(s["end"] + t0, t1), 2),
                     "text": s["text"]} for s in _end_at_speech(r["syllables"], wav[a:b])]
        return _result(" ".join(texts), syl)

    def stream(self, boost=None, boost_score=SCORE):
        """A live stream: s.feed(samples) returns the transcript made final so far, s.finish() all of it. boost: as
        for transcribe (a boost word may replace what was heard once the stream has heard it whole)."""
        return Live(self._stream(self._boost(boost, boost_score)))

    def _boost(self, words, score):
        return Boost(words, self.model.chars, score) if words else None

    def _stream(self, boost):
        return self.model.stream() if boost is None else _Boosted(self.model, boost)
