"""Load the model, read audio files of any length, and transcribe them."""
import os, shutil, subprocess
import numpy as np
from .infer import FILES, SR, Model
from .subtitles import words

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


class Recognizer:
    """model.transcribe(file or samples) for recordings of any length; model.stream() for live audio."""

    def __init__(self, model):
        self.model = model

    def transcribe(self, audio, stream=False):
        """A file path or 16 kHz mono float samples -> {"text", "words", "syllables"}, each word and syllable
        {"start", "end", "text"} with times in seconds. Recordings longer than 30 s are cut at pauses and read piece
        by piece; stream=True reads the audio as a live stream would instead."""
        wav = read_audio(audio) if isinstance(audio, (str, os.PathLike)) else np.asarray(audio, np.float32)
        r = self.model.transcribe(wav, stream=True) if stream else self._pieces(wav)
        return {"text": r["text"], "words": words(r), "syllables": r["syllables"]}

    def _pieces(self, wav):
        cuts = cut_points(wav)
        texts, syl = [], []
        for a, b in zip(cuts, cuts[1:]):
            r = self.model.transcribe(wav[a:b])
            if r["text"]:
                texts.append(r["text"].strip())
            t0, t1 = a / SR, b / SR                              # a piece's last frame may reach past its cut
            syl += [{"start": round(min(s["start"] + t0, t1), 2), "end": round(min(s["end"] + t0, t1), 2),
                     "text": s["text"]} for s in r["syllables"]]
        return {"text": " ".join(texts), "syllables": syl}

    def stream(self):
        """A live stream: s.feed(samples) returns the text made final so far, s.finish() all of it."""
        return self.model.stream()
