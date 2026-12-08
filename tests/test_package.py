import hashlib, json, os, pathlib, subprocess, sys
import numpy as np
import pytest
import poopeyasr
from poopeyasr import SR, cut_points, to_srt, to_vtt

HERE = pathlib.Path(__file__).resolve().parent
# the inference code is the file released beside the weights, byte for byte
RELEASED_INFER_SHA256 = "44ee9b118e41c2df7b8118d5500d24af3b0a4688d5e7ce9a36e8896915be6c5f"
MODEL = os.environ.get("POOPEYASR_TEST_MODEL")              # a local model folder; the model tests skip without it


def test_infer_is_the_released_file():
    data = (HERE.parent / "src" / "poopeyasr" / "infer.py").read_bytes()
    assert hashlib.sha256(data).hexdigest() == RELEASED_INFER_SHA256


def test_cuts_land_in_pauses_and_respect_the_limit():
    rng = np.random.default_rng(0)
    wav = rng.normal(0, 0.1, 95 * SR).astype(np.float32)
    for q in (22.0, 47.0, 70.0):                            # quiet half seconds
        wav[int(q * SR):int((q + 0.5) * SR)] = 0
    cuts = cut_points(wav)
    assert cuts[0] == 0 and cuts[-1] == len(wav)
    assert all(b - a <= 30 * SR for a, b in zip(cuts, cuts[1:]))
    for c, q in zip(cuts[1:-1], (22.0, 47.0, 70.0)):
        assert q * SR <= c <= (q + 0.5) * SR
    assert cut_points(wav[:29 * SR]) == [0, 29 * SR]


def test_subtitles():
    syl = [{"start": 0.0, "end": 0.3, "text": "สวัส"}, {"start": 0.3, "end": 0.6, "text": "ดี"},
           {"start": 2.0, "end": 2.4, "text": "ครับ"}]
    srt = to_srt({"syllables": syl})
    assert srt == "1\n00:00:00,000 --> 00:00:00,600\nสวัสดี\n\n2\n00:00:02,000 --> 00:00:02,400\nครับ\n\n"
    assert to_vtt({"syllables": syl}).startswith("WEBVTT\n\n00:00:00.000 --> 00:00:00.600\nสวัสดี")
    long = [{"start": i * 0.2, "end": i * 0.2 + 0.2, "text": "กา"} for i in range(100)]
    assert all(b - a <= 6.0 + 1e-9 for a, b, _ in poopeyasr.subtitles.cues({"syllables": long}))


def _run(texts, d=0.2):
    return {"syllables": [{"start": i * d, "end": (i + 1) * d, "text": t} for i, t in enumerate(texts)]}


def test_subtitles_break_at_a_pause_inside_a_span():
    syl = [{"start": 0.0, "end": 0.3, "text": "สวัส"}, {"start": 0.3, "end": 0.6, "text": "ดี"},
           {"start": 0.6, "end": 1.6, "text": "ครับ"}]                  # 0.65 s of silence before "ครับ"
    assert poopeyasr.subtitles.cues({"syllables": syl}) == [(0.0, 0.6, "สวัสดี"), (1.25, 1.6, "ครับ")]


def test_subtitles_never_split_a_word():
    texts = ["ผู้", "เชี่ยว", "ชาญ", "ด้าน", "โรค", "ภัย", "ประ", "จำ", "สห", "ประ", "ชา", "ชาติ", "แถลง", "ว่า",
             "ค่า", "p", "h", "ของ", "สาร", "เคมี"]
    words = ["ผู้เชี่ยวชาญ", "ด้าน", "โรค", "ภัย", "ประจำ", "สหประชาชาติ", "แถลง", "ว่า", "ค่า", "ph", "ของ", "สาร", "เคมี"]
    for limit in (8, 12, 16, 20):
        cs = [t for _, _, t in poopeyasr.subtitles.cues(_run(texts), max_chars=limit)]
        assert "".join(cs) == "".join(words)
        for c in cs:                                                    # every cue is whole words
            rest = c
            while rest:
                w = next((w for w in words if rest.startswith(w)), None)
                assert w, (limit, cs)
                rest = rest[len(w):]


def test_bad_weights_name():
    with pytest.raises(ValueError):
        poopeyasr.load("unused", weights="fp16")


@pytest.mark.skipif(not MODEL, reason="set POOPEYASR_TEST_MODEL to a model folder")
def test_model_end_to_end(tmp_path):
    import soundfile as sf
    m = poopeyasr.load(MODEL)
    rng = np.random.default_rng(1)
    short = rng.normal(0, 0.05, 5 * SR).astype(np.float32)
    r = m.transcribe(short)
    assert r == m.model.transcribe(short)                   # a clip under 30 s is read exactly as infer.py reads it
    long = rng.normal(0, 0.05, 70 * SR).astype(np.float32)
    long[int(25 * SR):int(25.5 * SR)] = 0
    long[int(50 * SR):int(50.5 * SR)] = 0
    r = m.transcribe(long)
    ends = [s["end"] for s in r["syllables"]]
    assert ends == sorted(ends) and (not ends or ends[-1] <= 70.0)
    assert all(b["start"] >= a["end"] - 1e-9 for a, b in zip(r["syllables"], r["syllables"][1:]))
    s = m.stream()
    for i in range(0, len(short), 1600):
        s.feed(short[i:i + 1600])
    assert s.finish() == m.model.transcribe(short, stream=True)
    path = tmp_path / "clip.wav"
    sf.write(path, long, SR)
    assert m.transcribe(str(path))["text"] == r["text"]
    out = subprocess.run([sys.executable, "-m", "poopeyasr.cli", str(path), "--srt", "--model", MODEL],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "clip.srt").read_text(encoding="utf-8") == to_srt(r)
    out = subprocess.run([sys.executable, "-m", "poopeyasr.cli", str(path), "--json", "--model", MODEL],
                         capture_output=True, text=True)
    assert json.loads(out.stdout) == r
