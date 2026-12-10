import hashlib, json, os, pathlib, subprocess, sys
import numpy as np
import pytest
import torch
import poopeyasr
from poopeyasr import SR, api, cut_points, to_srt, to_vtt, words
from poopeyasr.boost import Boost, Search

HERE = pathlib.Path(__file__).resolve().parent
# the inference code is the file released beside the weights, byte for byte
RELEASED_INFER_SHA256 = "44ee9b118e41c2df7b8118d5500d24af3b0a4688d5e7ce9a36e8896915be6c5f"
# the ONNX runner is the file released beside the graphs (onnx/onnx_transcribe.py), byte for byte
RELEASED_ONNX_RUNNER_SHA256 = "e237b1e5994e922b3d169d0e387bf6cf263b06fd6b5bbdf9b1aae662475394c5"
MODEL = os.environ.get("POOPEYASR_TEST_MODEL")              # a local model folder; the model tests skip without it


def test_infer_is_the_released_file():
    data = (HERE.parent / "src" / "poopeyasr" / "infer.py").read_bytes()
    assert hashlib.sha256(data).hexdigest() == RELEASED_INFER_SHA256


def test_onnx_runner_is_the_released_file():
    data = (HERE.parent / "examples" / "onnx_transcribe.py").read_bytes()
    assert hashlib.sha256(data).hexdigest() == RELEASED_ONNX_RUNNER_SHA256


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


def _logits(chars, spec):
    """[{character: logit}] for each place -> [places, characters], the characters not listed far below"""
    x = torch.full((len(spec), len(chars)), -30.0)
    for p, d in enumerate(spec):
        for c, v in d.items():
            x[p, chars.index(c)] = v
    return x


def _ctc(chars, path):
    out, prev = "", None
    for t in path:
        if t != prev and t > 1:
            out += chars[t]
        prev = t
    return out


def _heard(text, last=None):
    """each character of text at a place with a blank after it; last: the other characters the last place heard"""
    spec = []
    for i, c in enumerate(text):
        spec += [dict({c: 0.0}, **(last if i == len(text) - 1 and last else {})), {"<blank>": 0.0}]
    return spec


def test_boost_picks_a_close_word_and_only_a_close_one():
    chars = ["<blank>", "<unk>", " "] + list("กขรุงเทพบมา")

    def read(words, alt=-2.0, **kw):
        s = Search(Boost(words, chars, **kw))
        s.extend(_logits(chars, _heard("กรุงเทบ", {"พ": alt})))
        return _ctc(chars, s.path())

    assert read(["มา"]) == "กรุงเทบ"                                     # no boost word near: the model's own
    assert read(["กรุงเทพ"]) == "กรุงเทพ"
    assert read(["กรุงเทพ"], score=0.0) == "กรุงเทบ"
    assert read(["กรุงเทพ"], alt=-12.0) == "กรุงเทบ"                     # what was heard is far from it
    assert read({"กรุงเทพ": 0.2}) == "กรุงเทบ" and read({"กรุงเทพ": 0.5}) == "กรุงเทพ"
    assert read(["กรุงเทพม"]) == "กรุงเทบ"                               # a half-written word earns nothing


def test_boost_finds_a_word_that_starts_inside_a_false_start():
    chars = ["<blank>", "<unk>", " "] + list("abcd")
    s = Search(Boost(["ABAC"], chars))                                    # the model writes English in lower case
    s.extend(_logits(chars, _heard("ababad", {"c": -2.0})))
    assert _ctc(chars, s.path()) == "ababac"
    with pytest.warns(UserWarning, match="'ab1' left out"):            # the model writes no digits
        s = Search(Boost(["A-Ba", "ab1"], chars))                         # punctuation reads as a space
    s.extend(_logits(chars, _heard("a bd", {"a": -2.0})))
    assert _ctc(chars, s.path()) == "a ba"


def _random_model(path, wav):
    """a small model with random weights, its syllable cut set to cut wav every few frames: the whole package runs on
    it without the real weights"""
    from safetensors.torch import save_file
    from poopeyasr.infer import Mel, Net
    chars = ["<blank>", "<unk>", " ", "'"] + list("aekntกขคงนมยาิีเแ่้")
    cfg = {"df": 16, "lf": 2, "hf": 4, "db": 32, "lb": 2, "hb": 8, "dc": 16, "lc": 2, "hc": 4, "nq": 4, "up": 6,
           "upmax": 12, "nch": len(chars) - 1, "cut": {"hidden": [24, 12]}, "chunk_ms": 320, "chars": chars}
    torch.manual_seed(0)
    net = Net(cfg).eval()
    with torch.no_grad():
        net.rep.normal_()                                                 # each place of a syllable its own
        h = net.frames(*Mel()(torch.as_tensor(wav)))[0][0]
        o = net.cut(torch.cat([h[:-1], h[1:]], -1))
        mu, sd = o.mean(0), o.std(0)                                      # about a frame in four ends a syllable
        net.cut.l3.weight.div_(sd[:, None])
        net.cut.l3.bias.sub_(mu).div_(sd).sub_(0.7)
    save_file(net.state_dict(), str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return poopeyasr.load(str(path))


def test_boost_end_to_end(tmp_path):
    t = np.arange(6 * SR) / SR
    wav = (np.random.default_rng(3).normal(0, 0.1, len(t)) * (0.2 + (np.sin(2 * np.pi * 3 * t) > 0))).astype(np.float32)
    m = _random_model(tmp_path, wav)
    for stream in (False, True):
        plain = m.transcribe(wav, stream=stream)
        assert len(plain["syllables"]) > 20
        assert m.transcribe(wav, stream=stream, boost=["กา"], boost_score=0.0) == plain     # no bonus: the same
        r = m.transcribe(wav, stream=stream, boost=["กา"], boost_score=6.0)
        assert r["text"].count("กา") > plain["text"].count("กา"), (r["text"], plain["text"])
        assert r["text"].strip() == "".join(s["text"] for s in r["syllables"]).strip()
    live = m.stream(boost=["กา"], boost_score=6.0)
    for i in range(0, len(wav), 1600):
        live.feed(wav[i:i + 1600])
    assert live.finish() == m.transcribe(wav, stream=True, boost=["กา"], boost_score=6.0)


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
    assert m.transcribe(short, boost=["สวัสดี"], boost_score=0.0) == r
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
