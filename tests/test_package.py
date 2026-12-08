import hashlib, json, os, pathlib, subprocess, sys
import numpy as np
import pytest
import poopeyasr
from poopeyasr import SR, api, cut_points, to_srt, to_vtt, words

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
           {"start": 2.6, "end": 3.0, "text": "ครับ"}]
    srt = to_srt({"syllables": syl})
    assert srt == "1\n00:00:00,000 --> 00:00:00,600\nสวัสดี\n\n2\n00:00:02,600 --> 00:00:03,000\nครับ\n\n"
    assert to_vtt({"syllables": syl}).startswith("WEBVTT\n\n00:00:00.000 --> 00:00:00.600\nสวัสดี")
    long = [{"start": i * 0.2, "end": i * 0.2 + 0.2, "text": "กา"} for i in range(100)]
    assert all(b - a <= 6.0 + 1e-9 for a, b, _ in poopeyasr.subtitles.cues({"syllables": long}))


def _run(texts, d=0.2):
    return {"syllables": [{"start": i * d, "end": (i + 1) * d, "text": t} for i, t in enumerate(texts)]}


def _timed(spec):
    """[(text, duration)] laid end to end, as the model's spans are"""
    out, t = [], 0.0
    for text, d in spec:
        out.append({"start": round(t, 2), "end": round(t + d, 2), "text": text}); t += d
    return {"syllables": out}


def test_subtitles_break_at_a_long_pause_between_words():
    r = _timed([("สวัส", .25), ("ดี", .25), ("ครับ", .25), ("ทุก", .25), ("คน", .25),
                ("วัน", 1.0), ("นี้", .25), ("อา", .25), ("กาศ", .25), ("ดี", .25)])   # 0.65 s of silence in "วัน"
    assert poopeyasr.subtitles.cues(r) == [(0.0, 1.25, "สวัสดีครับทุกคน"), (1.9, 3.25, "วันนี้อากาศดี")]


def test_subtitles_keep_a_word_whole_across_a_pause_and_ignore_short_pauses():
    r = _timed([("เรียก", .25), ("ว่า", .25), ("เ", .1), ("ปลือก", 1.4)])            # a pause inside "เปลือก"
    assert [c[2] for c in poopeyasr.subtitles.cues(r)] == ["เรียกว่าเปลือก"]
    r = _timed([("เฉพาะ", .3), ("การ", .3), ("กลาย", .3), ("พันธุ์", .3), ("ใน", .55), ("เซลล์", .3)])
    assert [c[2] for c in poopeyasr.subtitles.cues(r)] == ["เฉพาะการกลายพันธุ์ในเซลล์"]


def test_subtitles_join_a_cue_too_short_to_read():
    r = _timed([("ใช้", .25), ("น้ำ", .25), ("กะ", .25), ("หล่ำ", .25), ("ปี", .25), ("แดง", 1.1),
                ("เมื่อ", 1.6), ("พิ", .25), ("จา", .25), ("รณา", .25)])
    cs = [c[2] for c in poopeyasr.subtitles.cues(r)]
    assert cs == ["ใช้น้ำกะหล่ำปีแดง", "เมื่อพิจารณา"], cs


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


def test_word_times():
    r = _timed([("สวัส", .25), ("ดี", .25), ("ครับ", .25), ("ทุก", .25), ("คน", .25),
                ("วัน", 1.0), ("นี้", .25)])                                  # a pause before "วันนี้"
    assert words(r) == [{"start": 0.0, "end": 0.5, "text": "สวัสดี"}, {"start": 0.5, "end": 0.75, "text": "ครับ"},
                        {"start": 0.75, "end": 1.25, "text": "ทุกคน"}, {"start": 1.9, "end": 2.5, "text": "วันนี้"}]
    r = _timed([("ผม", .2), ("ใช้ ", .2), ("ma", .2), ("chine ", .2), ("lear", .2), ("ning", .2), (" ทำ", .2),
                ("งาน", .2), ("ค่า", .2), ("p", .2), ("h", .2)])
    assert [(w["text"], w["start"], w["end"]) for w in words(r)] == [
        ("ผม", 0.0, 0.2), ("ใช้", 0.2, 0.4), ("machine", 0.4, 0.8), ("learning", 0.8, 1.2), ("ทำงาน", 1.2, 1.6),
        ("ค่า", 1.6, 1.8), ("ph", 1.8, 2.2)]
    r = _timed([("สวัสดีค", .3), ("รับ", .2), ("ทุก", .2), ("คน", .2)])          # two words share a syllable
    assert [w["text"] for w in words(r)] == ["สวัสดีครับ", "ทุกคน"]
    assert words({"syllables": []}) == []


def test_a_vowel_written_first_goes_with_its_word():
    r = _timed([("เรียก", .25), ("ว่าเ", .25), ("ปลือก", .3)])                 # the model writes เ before its consonant
    assert words(r) == [{"start": 0.0, "end": 0.25, "text": "เรียก"}, {"start": 0.25, "end": 0.5, "text": "ว่า"},
                        {"start": 0.5, "end": 0.8, "text": "เปลือก"}]
    r = _timed([("ว่า", .25), ("เ", .1), ("ปลือก", .3)])                       # or alone
    assert poopeyasr.subtitles.tidy(r["syllables"]) == [{"start": 0.0, "end": 0.25, "text": "ว่า"},
                                                        {"start": 0.25, "end": 0.65, "text": "เปลือก"}]


def test_the_last_word_ends_with_the_speech():
    rng = np.random.default_rng(2)
    t = np.arange(int(1.2 * SR)) / SR
    speech = (0.3 * np.sin(2 * np.pi * 180 * t) * np.sin(np.pi * t / 1.2)).astype(np.float32)
    wav = np.concatenate([speech, np.zeros(int(1.5 * SR), np.float32)])
    wav += rng.normal(0, 0.003, len(wav)).astype(np.float32)                    # noise 40 dB under the speech
    end = api.speech_end(wav, 0.8, 2.7)
    assert 1.1 <= end <= 1.35, end
    loud = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32) + wav[:len(t)] - speech
    assert api.speech_end(loud, 0.8, 1.2) == 1.2                                # speech to the end: unchanged
    syl = [{"start": 0.0, "end": 0.8, "text": "สวัส"}, {"start": 0.8, "end": 2.7, "text": "ดี"}]
    assert api._end_at_speech(syl, wav)[-1]["end"] == end
    # a quiet last word (-47 dB) after louder speech, room noise wavering -70 to -86 dB, then digital zero padding
    db = lambda x: 10 ** (x / 20)
    t = np.arange(int(8 * SR)) / SR
    wav = rng.normal(0, 1, len(t)) * db(rng.uniform(-86, -70, len(t) // 320 + 1).repeat(320)[:len(t)])
    wav += rng.normal(0, 1, len(t)) * (db(-30) * (t < 5) + db(-47) * ((t >= 5.5) & (t < 5.9)))
    wav[t >= 7.5] = 0
    assert 5.9 <= api.speech_end(wav.astype(np.float32), 5.5, 8.0) <= 6.05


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
    raw = m.model.transcribe(short)                         # as infer.py reads it, then tidied and its end trimmed
    assert r == api._result(raw["text"], api._end_at_speech(raw["syllables"], short))
    assert r["words"] == words(r)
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
    raw = m.model.transcribe(short, stream=True)
    assert s.finish() == m.transcribe(short, stream=True) == api._result(raw["text"],
                                                                         api._end_at_speech(raw["syllables"], short))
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
