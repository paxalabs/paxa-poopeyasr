"""The ONNX graphs (tools/onnx_export.py) and their runner (examples/onnx_transcribe.py) against the package.

On a small model with random weights, fp32 and int8, every run: the graphs hold the weights file's tensors and
nothing else, and the runner gives the package's text, syllables and logits, whole and as a live stream. With the
real weights (POOPEYASR_TEST_MODEL, a folder with config.json and model.safetensors and/or model.int8.safetensors)
the same on POOPEYASR_TEST_CLIPS (a folder of 16 kHz mono float32 .f32 clips, as js/tools/golden.py takes them)."""
import json, os, pathlib, sys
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


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """a small model with random weights (fp32 and int8 files), its cut set to end a syllable every few frames"""
    from safetensors.torch import save_file
    path = tmp_path_factory.mktemp("tiny")
    t = np.arange(6 * SR) / SR
    wav = (np.random.default_rng(3).normal(0, 0.1, len(t)) * (0.2 + (np.sin(2 * np.pi * 3 * t) > 0))).astype(np.float32)
    chars = ["<blank>", "<unk>", " ", "'"] + list("aekntกขคงนมยาิีเแ่้")
    cfg = {"df": 16, "lf": 2, "hf": 4, "db": 32, "lb": 2, "hb": 8, "dc": 16, "lc": 2, "hc": 4, "nq": 4, "up": 6,
           "upmax": 12, "nch": len(chars) - 1, "cut": {"hidden": [24, 12]}, "chunk_ms": 320, "chars": chars}
    torch.manual_seed(0)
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
    for w in ("fp32", "int8"):
        onnx_export.export(path, path / "onnx", w)
    rng = np.random.default_rng(5)                                               # 70 s with two pauses: three pieces
    long = np.concatenate([wav] * 12)[:70 * SR] + rng.normal(0, 0.01, 70 * SR).astype(np.float32)
    long[25 * SR:int(25.5 * SR)] = 0
    long[50 * SR:int(50.5 * SR)] = 0
    return path, [wav, wav[:int(0.7 * SR)], wav[:250], long.astype(np.float32)]


def _check(model_dir, onnx_dir, weights, clips, tol):
    """the runner on the graphs vs the package on the weights file: text and syllables, whole and stream, and the
    logits and syllables of each piece"""
    rec = poopeyasr.load(str(model_dir), weights=weights, device="cpu")
    m = rec.model
    run = ox.Recognizer(str(onnx_dir), int8=weights == "int8")
    worst = 0.0
    for wav in clips:
        for a, b in zip(api.cut_points(wav), api.cut_points(wav)[1:]):
            piece = wav[a:b]
            r = m.transcribe(piece)
            assert run.read(piece) == r
            p = api._places(m, piece)
            if p is None:
                continue
            x = ox.features(piece)
            logits, slots, ends = run.whole.run(None, {"features": x})
            assert slots.tolist() == p[1]
            olen, k = (len(x) - 1) // 2 + 1, len(ends)
            assert [(int(ends[j - 1]) + 1 if j else 0, int(ends[j]) + 1 if j < k - 1 else olen) for j in range(k)] == p[2]
            worst = max(worst, float(np.abs(logits - p[0].float().numpy()).max()))
        assert run.transcribe(wav)["text"] == rec.transcribe(wav)["text"]
        assert run.transcribe(wav, stream=True) == m.transcribe(wav, stream=True)
        s = run.stream()
        for i in range(0, len(wav), 1600):                                       # 100 ms pieces
            s.feed(wav[i:i + 1600])
        assert s.finish() == m.transcribe(wav, stream=True)
    assert worst < tol, worst
    return worst


@pytest.mark.parametrize("weights", ["fp32", "int8"])
def test_runner_reads_as_the_package(tiny, weights):
    path, clips = tiny
    r = poopeyasr.load(str(path), weights=weights, device="cpu").model.transcribe(clips[0])
    assert len(r["syllables"]) > 20
    _check(path, path / "onnx", weights, clips, 1e-4)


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
    for w, name in onnx_export.FILES.items():
        if (pathlib.Path(MODEL) / name).exists():
            onnx_export.export(MODEL, tmp_path, w)
            _check(MODEL, tmp_path, w, clips, 2e-3)
