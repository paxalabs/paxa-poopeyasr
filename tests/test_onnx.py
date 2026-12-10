"""The ONNX graphs (tools/onnx_export.py) and their runner (examples/onnx_transcribe.py) against the package.

On a small model with random weights, fp32 and int8, every run: the graphs hold the weights file's tensors and
nothing else, and the runner gives the package's text, syllables and logits, whole and as a live stream. With the
real weights (POOPEYASR_TEST_MODEL, a folder with config.json and model.safetensors and/or model.int8.safetensors)
the same on POOPEYASR_TEST_CLIPS (a folder of 16 kHz mono float32 .f32 clips, as js/tools/golden.py takes them)."""
import hashlib, json, os, pathlib, sys
import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "examples")]
import onnx_export                                                              # noqa: E402
import onnx_transcribe as ox                                                    # noqa: E402
import poopeyasr                                                                # noqa: E402
from poopeyasr import SR, api                                                   # noqa: E402
from poopeyasr.infer import Mel, Net                                            # noqa: E402

MODEL = os.environ.get("POOPEYASR_TEST_MODEL")
CLIPS = os.environ.get("POOPEYASR_TEST_CLIPS")
# the release's weights files, and the graphs this export writes from them, as they are on Hugging Face (onnx/)
RELEASE = {"model.safetensors": "a972f734bbb1177f7cd87cc9d72352d0f4b62bf7a6112edb23f46e0057d62786",
           "model.int8.safetensors": "7eab7579fcf01491119c088eccef7d009095bb6ff877d77f99d11ffaafef001a"}
PUBLISHED = {"model.onnx": "6b11cc46700bfa5ffa13d3afaeb25165b2892e9097bf6064915a80779c53bd2d",
             "stream.onnx": "fa4b27b14a456b1774638fe10d197c39e184bfb20da9c5ff15d642c3ecab9bb4",
             "read.onnx": "1d7173dd42e87ddba5f12486057235a474a88bfbf16d7a087c6e7d84f1c62354",
             "model.int8.onnx": "b96698a4e746162191e1b9b6fb4d9a2d1e8873f80b7129e72dadd8fdba0df02a",
             "stream.int8.onnx": "588181a6914a7c1aac802a1068f00d8db150c0959edb38fbfe15b0f4019ec35a",
             "read.int8.onnx": "5f7baa8dbaf9a244bd5afb676e9f6ab7a611c6b64c19e959ea6e6751eb94708b"}


def _int8(sd, net):
    """the release's int8 file: each linear layer's weight but the cut's as int8 with one symmetric scale an output
    channel (the channel's largest magnitude / 127, rounded half to even), the rest fp32"""
    out = {}
    lin = {n + ".weight" for n, m in net.named_modules() if isinstance(m, torch.nn.Linear) and not n.startswith("cut.")}
    for k, v in sd.items():
        v = v.detach().float().contiguous()
        if k in lin:
            scale = v.abs().amax(1) / 127
            out[k] = torch.round(v / scale[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
            out[k + "_scale"] = scale.contiguous()
        else:
            out[k] = v
    return out


# Random weights make near ties: two characters within a hair of each other, a cut logit next to 0. The float noise
# between onnxruntime and torch (about 1e-6 here, the order of the summations) can flip such a decision on one CPU
# and not on another. So a character tie within the logits' tolerance is broken as onnxruntime broke it, and the
# random model's seed is one whose cut logits all stay at least MARGIN (far above that noise) from 0, whole and as a
# stream.
MARGIN = 1e-4
SEED = 6


def _cut_margin(m, clips):
    """the smallest |cut logit| torch computes on the clips, whole and as a stream"""
    seen, real = [], m.net.cut.forward
    m.net.cut.forward = lambda p: seen.append(real(p)) or seen[-1]
    try:
        for wav in clips:
            for a, b in zip(api.cut_points(wav), api.cut_points(wav)[1:]):
                m.transcribe(wav[a:b])
            s = m.stream()
            for i in range(0, len(wav), 1600):
                s.feed(wav[i:i + 1600])
            s.finish()
            m.transcribe(wav, stream=True)
    finally:
        del m.net.cut.forward
    return min(float(o.abs().min()) for o in seen if o.numel())


def _tiny(path, seed):
    """a small model with random weights (fp32 and int8 files), its cut set to end a syllable every few frames, and
    its clips"""
    from safetensors.torch import save_file
    t = np.arange(6 * SR) / SR
    wav = (np.random.default_rng(3).normal(0, 0.1, len(t)) * (0.2 + (np.sin(2 * np.pi * 3 * t) > 0))).astype(np.float32)
    chars = ["<blank>", "<unk>", " ", "'"] + list("aekntกขคงนมยาิีเแ่้")
    cfg = {"df": 16, "lf": 2, "hf": 4, "db": 32, "lb": 2, "hb": 8, "dc": 16, "lc": 2, "hc": 4, "nq": 4, "up": 6,
           "upmax": 12, "nch": len(chars) - 1, "cut": {"hidden": [24, 12]}, "chunk_ms": 320, "chars": chars}
    torch.manual_seed(seed)
    net = Net(cfg).eval()
    with torch.no_grad():
        net.rep.normal_()
        h = net.frames(*Mel()(torch.as_tensor(wav)))[0][0]
        o = net.cut(torch.cat([h[:-1], h[1:]], -1))
        mu, sd = o.mean(0), o.std(0)                                             # about a frame in four ends one
        net.cut.l3.weight.div_(sd[:, None])
        net.cut.l3.bias.sub_(mu).div_(sd).sub_(0.7)
    sd = {k: v.detach().contiguous() for k, v in net.state_dict().items()}
    save_file(sd, str(path / "model.safetensors"))
    save_file(_int8(sd, net), str(path / "model.int8.safetensors"))
    (path / "config.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    rng = np.random.default_rng(5)                                               # 35 s with a pause: two pieces
    long = np.concatenate([wav] * 6)[:35 * SR] + rng.normal(0, 0.01, 35 * SR).astype(np.float32)
    long[20 * SR:int(20.5 * SR)] = 0
    return [wav, wav[:int(0.7 * SR)], wav[:250], long.astype(np.float32)]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    clips = _tiny(path, SEED)
    for w in ("fp32", "int8"):
        margin = _cut_margin(poopeyasr.load(str(path), weights=w, device="cpu").model, clips)
        assert margin >= MARGIN, "a cut logit of %s is %.1e from 0: pick another SEED" % (w, margin)
        onnx_export.export(path, path / "onnx", w)
    return path, clips


def _as_onnx(t, o, tol):
    """torch's logits t [P, C] beside onnxruntime's o: within tol, the same best character but where torch's best two
    are within tol, and there t is given onnxruntime's pick"""
    assert t.shape == o.shape and float(np.abs(t - o).max()) < tol
    t = t.copy()
    top = np.sort(t, -1)
    near = top[:, -1] - top[:, -2] < tol
    assert np.array_equal(t.argmax(-1)[~near], o.argmax(-1)[~near])
    t[near, o.argmax(-1)[near]] = top[near, -1] + tol
    return t


class _Net:
    """a stream's network whose readings give onnxruntime's picks at near ties (the runner's readings, in order)"""

    def __init__(self, net, readings, tol):
        self._net, self.readings, self.tol = net, readings, tol

    def __getattr__(self, k):
        return getattr(self._net, k)

    def read(self, h, seg, n):
        logits, slot = self._net.read(h, seg, n)
        o, oslot = self.readings.pop(0)
        assert np.array_equal(slot.cpu().numpy(), oslot)
        return torch.from_numpy(_as_onnx(logits.float().numpy(), o, self.tol)), slot


def _stream(m, run, wav, step, tol):
    """the runner's stream and the package's on wav fed `step` samples at a time (all at once for None)"""
    readings, reader = [], run.reader

    class Tap:
        def run(self, out, feed):
            r = reader.run(out, feed)
            readings.append((r[0], r[1]))
            return r

    run.reader = Tap()
    try:
        s = run.stream()
        for i in range(0, len(wav), step or max(len(wav), 1)):
            s.feed(wav[i:i + (step or len(wav))])
        got = s.finish()
    finally:
        run.reader = reader
    t = m.stream()
    t.net = _Net(m.net, readings, tol)
    for i in range(0, len(wav), step or max(len(wav), 1)):
        t.feed(wav[i:i + (step or len(wav))])
    assert got == t.finish() and not readings


def _check(model_dir, onnx_dir, weights, clips, tol):
    """the runner on the graphs vs the package on the weights file: each piece's logits, syllables and text, the text
    of a whole recording, and the live stream fed in 100 ms pieces and all at once"""
    m = poopeyasr.load(str(model_dir), weights=weights, device="cpu").model
    run = ox.Recognizer(str(onnx_dir), int8=weights == "int8")
    for wav in clips:
        texts = []
        for a, b in zip(api.cut_points(wav), api.cut_points(wav)[1:]):
            piece = wav[a:b]
            p = api._places(m, piece)
            if p is None:
                want = {"text": "", "syllables": []}
            else:
                x = ox.features(piece)
                logits, slots, ends = run.whole.run(None, {"features": x})
                assert slots.tolist() == p[1]
                olen, k = (len(x) - 1) // 2 + 1, len(ends)
                assert [(int(ends[j - 1]) + 1 if j else 0, int(ends[j]) + 1 if j < k - 1 else olen)
                        for j in range(k)] == p[2]
                want = m.text(_as_onnx(p[0].float().numpy(), logits, tol).argmax(-1).tolist(), p[1], p[2])
            assert run.read(piece) == want
            if want["text"]:
                texts.append(want["text"].strip())
        assert run.transcribe(wav)["text"] == " ".join(texts)                    # as the package's transcribe joins
        for step in (1600, None):
            _stream(m, run, wav, step, tol)


@pytest.mark.parametrize("weights", ["fp32", "int8"])
def test_runner_reads_as_the_package(tiny, weights):
    path, clips = tiny
    r = poopeyasr.load(str(path), weights=weights, device="cpu").model.transcribe(clips[0])
    assert len(r["syllables"]) > 20
    _check(path, path / "onnx", weights, clips, 1e-4)


def test_the_package_joins_pieces_as_the_check_does(tiny):
    path, clips = tiny
    rec = poopeyasr.load(str(path), device="cpu")
    wav = clips[-1]
    pieces = [rec.model.transcribe(wav[a:b])["text"] for a, b in zip(api.cut_points(wav), api.cut_points(wav)[1:])]
    assert len(pieces) == 2
    assert rec.transcribe(wav)["text"] == " ".join(t.strip() for t in pieces if t)


@pytest.mark.parametrize("weights", ["fp32", "int8"])
def test_graphs_hold_the_weights_file_and_nothing_else(tiny, weights):
    from safetensors.numpy import load_file
    path, _ = tiny
    sd = load_file(str(path / onnx_export.FILES[weights]))
    tag = ".int8" if weights == "int8" else ""
    seen = set()
    for kind in ("model", "stream", "read"):
        m = onnx.load(str(path / "onnx" / (kind + tag + ".onnx")))
        assert m.opset_import[0].version == onnx_export.OPSET and m.ir_version == onnx_export.IR_VERSION
        for t in m.graph.initializer:
            a = onnx.numpy_helper.to_array(t)
            if t.name in sd:
                assert a.dtype == sd[t.name].dtype and np.array_equal(a, sd[t.name]), t.name
                seen.add(t.name)
            else:                                                                # shapes, indices, a row of zeros
                assert t.name.startswith("const_") and a.size <= 64, (t.name, a.shape)
        # node names: the infer.py modules the weights' names give, the outputs, and the steps between them
        modules = {".".join(k.split(".")[:i]) for k in sd for i in range(1, k.count(".") + 1)} | {"rep"}
        steps = {"pool", "places", "read", "ends", "front", "cache", "states", "cut", "logits", "slots"}
        names = {n.name.split("/")[0] for n in m.graph.node}
        assert names <= modules | steps, names - modules - steps
        meta = {p.key: p.value for p in m.metadata_props}
        assert json.loads(meta["config"]) == json.loads((path / "config.json").read_text(encoding="utf-8"))
        assert all(n.doc_string == "" for n in m.graph.node)
    assert seen == set(sd)


@pytest.mark.skipif(not MODEL, reason="set POOPEYASR_TEST_MODEL to a model folder")
def test_real_weights(tmp_path):
    clips = [np.fromfile(f, "<f4") for f in sorted(pathlib.Path(CLIPS).glob("*.f32"))] if CLIPS else []
    rng = np.random.default_rng(1)
    clips += [rng.normal(0, 0.05, 5 * SR).astype(np.float32)]
    sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
    for w, name in onnx_export.FILES.items():
        if (pathlib.Path(MODEL) / name).exists():
            out = onnx_export.export(MODEL, tmp_path, w)
            if sha(pathlib.Path(MODEL) / name) == RELEASE[name]:                  # the release: the published graphs
                assert {f: sha(p) for f, p in out.items()} == {f: PUBLISHED[f] for f in out}
            _check(MODEL, tmp_path, w, clips, 2e-3)
