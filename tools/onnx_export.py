"""Writes Paxa PoopeyASR's network as ONNX graphs, from a release folder only.

    python tools/onnx_export.py MODEL_DIR OUT_DIR [--weights fp32|int8]

MODEL_DIR holds config.json and the weights file (model.safetensors for fp32, model.int8.safetensors for int8), as
Hugging Face has them. OUT_DIR gets three graphs, each the network of src/poopeyasr/infer.py:

    model.onnx    a whole clip: features [T, 128] -> logits [P, nch + 1], slots [P], ends [K]
    stream.onnx   one step of a live stream: the frame net over two chunks, with the stored inputs of earlier chunks
    read.onnx     a stream's syllables: frame states [L, df], segments [L] -> logits [P, nch + 1], slots [P]

(model.int8.onnx, stream.int8.onnx and read.int8.onnx with --weights int8.) The features, the CTC reading of the
logits and the stream's bookkeeping stay in code: examples/onnx_transcribe.py does them with numpy.

Every weight in a graph is the release's tensor under its own name, nothing else: an int8 linear weight stays int8
beside its scale and is dequantized in the graph (DequantizeLinear, one scale per output channel), so the int8 graphs
compute with exactly the weights infer.py computes with when it loads weights="int8". Opset 17, IR version 8.

Needs numpy, onnx and safetensors.
"""
import hashlib, json, pathlib, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import load_file

OPSET, IR_VERSION = 17, 8
NMEL = 128
FILES = {"fp32": "model.safetensors", "int8": "model.int8.safetensors"}
F32, I64, BOOL = TensorProto.FLOAT, TensorProto.INT64, TensorProto.BOOL
BIG = np.iinfo(np.int64).max


class Graph:
    """One graph under construction: nodes, and initializers that are the release's tensors or small constants."""

    def __init__(self, sd, cfg):
        self.sd, self.cfg = sd, cfg
        self.nodes, self.inits, self.used, self.consts, self.seen = [], [], set(), {}, {}

    def _name(self, base):
        i = self.seen.get(base, 0)
        self.seen[base] = i + 1
        return base if not i else "%s_%d" % (base, i)

    def op(self, kind, inputs, scope, n=1, **attrs):
        name = self._name("%s/%s" % (scope, kind))
        outs = [name] if n == 1 else ["%s:%d" % (name, i) for i in range(n)]
        self.nodes.append(helper.make_node(kind, inputs, outs, name=name, **attrs))
        return outs[0] if n == 1 else outs

    def const(self, value, dtype):
        a = np.asarray(value, dtype)
        key = (a.dtype.str, a.shape, a.tobytes())
        if key not in self.consts:
            self.consts[key] = name = "const_%d" % len(self.consts)
            self.inits.append(numpy_helper.from_array(a, name))
        return self.consts[key]

    def w(self, key):
        """the release's tensor `key`, as it is in the file"""
        if key not in self.used:
            self.used.add(key)
            self.inits.append(numpy_helper.from_array(self.sd[key], key))
        return key

    # layers

    def linear(self, x, scope):
        """x [N, in] -> x W^T + b, W dequantized in the graph when the file holds it as int8"""
        wt = self.w(scope + ".weight")
        if scope + ".weight_scale" in self.sd:
            wt = self.op("DequantizeLinear", [wt, self.w(scope + ".weight_scale")], scope, axis=0)
        return self.op("Gemm", [x, wt, self.w(scope + ".bias")], scope, transB=1)

    def norm(self, x, scope):
        return self.op("LayerNormalization", [x, self.w(scope + ".weight"), self.w(scope + ".bias")], scope,
                       axis=-1, epsilon=1e-5)

    def gelu(self, x, scope):
        """0.5 x (1 + erf(x / sqrt 2)), torch's GELU (onnxruntime fuses the pattern into one kernel)"""
        e = self.op("Erf", [self.op("Div", [x, self.const(np.sqrt(2.0), np.float32)], scope)], scope)
        y = self.op("Mul", [x, self.op("Add", [e, self.const(1.0, np.float32)], scope)], scope)
        return self.op("Mul", [y, self.const(0.5, np.float32)], scope)

    def conv_time(self, x, scope, left, right, groups):
        """x [N, C] -> the grouped convolution over time (N), zeros `left` before and `right` after: [N, C]"""
        y = self.op("Unsqueeze", [self.op("Transpose", [x], scope, perm=[1, 0]), self.const([0], np.int64)], scope)
        y = self.op("Conv", [y, self.w(scope + ".weight"), self.w(scope + ".bias")], scope, group=groups,
                    pads=[left, right])
        return self.op("Transpose", [self.op("Squeeze", [y, self.const([0], np.int64)], scope)], scope, perm=[1, 0])

    def block(self, x, scope, heads, past=None, mask=None):
        """infer.Block: x [Q, D]; past [P, D] the inputs of earlier frames (keys only); mask [Q, P + Q] or None"""
        d = int(self.sd[scope + ".o.bias"].shape[0])
        y = self.norm(x if past is None else self.op("Concat", [past, x], scope, axis=0), scope + ".n1")
        qkv = self.op("Reshape", [self.linear(y, scope + ".qkv"), self.const([-1, 3, heads, d // heads], np.int64)],
                      scope)
        qkv = self.op("Transpose", [qkv], scope, perm=[1, 2, 0, 3])                  # [3, heads, T, d / heads]
        q, k, v = [self.op("Squeeze", [t, self.const([0], np.int64)], scope)
                   for t in self.op("Split", [qkv], scope, n=3, axis=0)]
        if past is not None:                                                         # the queries: x's frames
            p = self.op("Shape", [past], scope, start=0, end=1)
            q = self.op("Slice", [q, p, self.const([BIG], np.int64), self.const([1], np.int64)], scope)
        s = self.op("MatMul", [q, self.op("Transpose", [k], scope, perm=[0, 2, 1])], scope)
        s = self.op("Mul", [s, self.const(1.0 / np.sqrt(d // heads), np.float32)], scope)
        if mask is not None:
            s = self.op("Where", [mask, s, self.const(-np.inf, np.float32)], scope)
        a = self.op("MatMul", [self.op("Softmax", [s], scope, axis=-1), v], scope)   # [heads, Q, d / heads]
        a = self.op("Reshape", [self.op("Transpose", [a], scope, perm=[1, 0, 2]), self.const([-1, d], np.int64)],
                    scope)
        x = self.op("Add", [x, self.linear(a, scope + ".o")], scope)
        f = self.linear(self.gelu(self.linear(self.norm(x, scope + ".n2"), scope + ".f1"), scope + ".f1"),
                        scope + ".f2")
        return self.op("Add", [x, f], scope)

    # the network

    def front(self, x, limit=None):
        """mel rows [M, 128] -> the convolutions' and the linear layer's output [ceil(M / 2), df]; with `limit`, the
        first convolution's frames from `limit` on are zeroed before the second (infer.Net.front's olen - base)"""
        h = self.op("Unsqueeze", [x, self.const([0, 1], np.int64)], "c1")
        h = self.op("Relu", [self.op("Conv", [h, self.w("c1.weight"), self.w("c1.bias")], "c1", strides=[2, 2],
                                     pads=[1, 1, 1, 1])], "c1")                     # [1, 32, T, 64]
        if limit is not None:
            t = self.op("Squeeze", [self.op("Shape", [h], "c1", start=2, end=3), self.const([0], np.int64)], "c1")
            r = self.op("Range", [self.const(0, np.int64), t, self.const(1, np.int64)], "c1")
            keep = self.op("Cast", [self.op("Less", [r, limit], "c1")], "c1", to=F32)
            h = self.op("Mul", [h, self.op("Reshape", [keep, self.const([1, 1, -1, 1], np.int64)], "c1")], "c1")
        h = self.op("Relu", [self.op("Conv", [h, self.w("c2.weight"), self.w("c2.bias")], "c2", strides=[1, 2],
                                     pads=[1, 1, 1, 1])], "c2")                     # [1, 32, T, 32]
        h = self.op("Transpose", [h], "proj", perm=[0, 2, 1, 3])
        h = self.op("Reshape", [h, self.const([-1, int(self.sd["proj.weight"].shape[1])], np.int64)], "proj")
        return self.linear(h, "proj")

    def positions(self, p):
        """p + GELU(the position convolution over the 30 frames before each and itself)"""
        return self.op("Add", [p, self.gelu(self.conv_time(p, "pos", 30, 0, 16), "pos")], "pos")

    def cut(self, h):
        """frame states [N, df] -> the cut's logits [N, 2] on each frame beside the next one (zeros after the last)"""
        nxt = self.op("Slice", [h, self.const([1], np.int64), self.const([BIG], np.int64), self.const([0], np.int64)],
                      "cut")
        zero = self.const(np.zeros((1, self.cfg["df"])), np.float32)
        p = self.op("Concat", [h, self.op("Concat", [nxt, zero], "cut", axis=0)], "cut", axis=1)
        layers = sorted(k[4:-7] for k in self.sd if k.startswith("cut.") and k.endswith(".weight"))
        for i, l in enumerate(layers):
            p = self.linear(p, "cut." + l)
            if i < len(layers) - 1:
                p = self.gelu(p, "cut." + l)
        return p

    def read(self, h, seg, k):
        """infer.Net.read: frame states [L, df], each frame's syllable [L], syllables [1] -> logits [P, nch + 1],
        each place's syllable [P]"""
        c = self.cfg
        w = self.linear(h, "q")                                                      # [L, nq]
        oh = self.op("OneHot", [seg, k, self.const([0.0, 1.0], np.float32)], "pool", axis=-1)   # [L, K]
        inside = self.op("Unsqueeze", [self.op("Greater", [oh, self.const(0.0, np.float32)], "pool"),
                                       self.const([2], np.int64)], "pool")
        e = self.op("Where", [inside, self.op("Unsqueeze", [w, self.const([1], np.int64)], "pool"),
                              self.const(-1e30, np.float32)], "pool")              # [L, K, nq]
        a = self.op("Softmax", [e], "pool", axis=0)
        a = self.op("Mul", [a, self.op("Unsqueeze", [oh, self.const([2], np.int64)], "pool")], "pool")
        pooled = self.op("MatMul", [self.op("Transpose", [a], "pool", perm=[1, 2, 0]), h], "pool")   # [K, nq, df]
        pooled = self.op("Reshape", [pooled, self.const([-1, c["nq"] * c["df"]], np.int64)], "pool")
        nfr = self.op("Cast", [self.op("ReduceSum", [oh, self.const([0], np.int64)], "pool", keepdims=0)], "pool",
                      to=I64)                                                        # each syllable's frames
        dur = self.op("Gather", [self.w("dur.weight"), self.op("Min", [nfr, self.const(63, np.int64)], "dur")],
                      "dur", axis=0)
        z = self.op("Add", [self.linear(pooled, "to_b"), dur], "to_b")
        z = self.op("Add", [z, self.gelu(self.conv_time(z, "bpos", 7, 7, 16), "bpos")], "bpos")
        for i in range(c["lb"]):
            z = self.block(z, "bblocks.%d" % i, c["hb"])
        z = self.norm(z, "bnorm")
        # each syllable read into up + 2 per 12 frames places, upmax at most
        pl = self.op("Mul", [self.op("Div", [nfr, self.const(12, np.int64)], "places"), self.const(2, np.int64)],
                     "places")
        pl = self.op("Min", [self.op("Add", [pl, self.const(c["up"], np.int64)], "places"),
                             self.const(c["upmax"], np.int64)], "places")
        u = self.op("Add", [self.op("Unsqueeze", [self.linear(z, "cproj"), self.const([1], np.int64)], "places"),
                            self.w("rep")], "places")                                # [K, upmax, dc]
        keep = self.op("Less", [self.const(np.arange(c["upmax"])[None], np.int64),
                                self.op("Unsqueeze", [pl, self.const([1], np.int64)], "places")], "places")
        keep = self.op("Reshape", [keep, self.const([-1], np.int64)], "places")
        p = self.op("Compress", [self.op("Reshape", [u, self.const([-1, c["dc"]], np.int64)], "places"), keep],
                    "places", axis=0)
        kk = self.op("Squeeze", [k, self.const([0], np.int64)], "places")
        slot = self.op("Unsqueeze", [self.op("Range", [self.const(0, np.int64), kk, self.const(1, np.int64)],
                                             "places"), self.const([1], np.int64)], "places")
        slot = self.op("Expand", [slot, self.op("Concat", [k, self.const([c["upmax"]], np.int64)], "places",
                                                         axis=0)], "places")
        slot = self.op("Compress", [self.op("Reshape", [slot, self.const([-1], np.int64)], "places"), keep],
                       "places", axis=0)
        for i in range(c["lc"]):
            p = self.block(p, "cblocks.%d" % i, c["hc"])
        return self.linear(self.norm(p, "cnorm"), "ch"), slot

    def frame_net(self, h, past=None, mask=None):
        """the frame blocks; with past [lf, C, df] (each block's stored inputs) also each block's inputs [lf, Q, df]"""
        ins = []
        for i in range(self.cfg["lf"]):
            scope = "fblocks.%d" % i
            pi = None
            if past is not None:
                ins.append(self.op("Unsqueeze", [h, self.const([0], np.int64)], scope))
                pi = self.op("Gather", [past, self.const(i, np.int64)], scope, axis=0)
            h = self.block(h, scope, self.cfg["hf"], pi, mask)
        return self.norm(h, "fnorm"), (self.op("Concat", ins, "cache", axis=0) if ins else None)


def _value(name, dtype, shape):
    return helper.make_tensor_value_info(name, dtype, shape)


def whole(g):
    """features of the sound's mel rows [T, 128] -> logits, slots, and the frames that end a syllable"""
    df = g.cfg["df"]
    h = g.positions(g.front("features"))
    h, _ = g.frame_net(h)
    v = g.op("Greater", [g.op("Gather", [g.cut(h), g.const(0, np.int64)], "ends", axis=1),
                         g.const(0.0, np.float32)], "ends")                         # a syllable ends here (whole clip)
    none = g.op("Equal", [g.op("ReduceSum", [g.op("Cast", [v], "ends", to=I64)], "ends", keepdims=0),
                          g.const(0, np.int64)], "ends")
    olen = g.op("Squeeze", [g.op("Shape", [h], "ends", start=0, end=1), g.const([0], np.int64)], "ends")
    idx = g.op("Range", [g.const(0, np.int64), olen, g.const(1, np.int64)], "ends")
    last = g.op("Equal", [idx, g.op("Sub", [olen, g.const(1, np.int64)], "ends")], "ends")
    v = g.op("Or", [v, g.op("And", [last, none], "ends")], "ends")                 # a clip with none: one syllable
    v64 = g.op("Cast", [v], "ends", to=I64)
    k = g.op("ReduceSum", [v64], "ends", keepdims=1)
    seg = g.op("CumSum", [v64, g.const(0, np.int64)], "ends", exclusive=1)
    seg = g.op("Min", [seg, g.op("Sub", [k, g.const(1, np.int64)], "ends")], "ends")
    g.nodes.append(helper.make_node("Reshape", [g.op("NonZero", [v], "ends"), g.const([-1], np.int64)], ["ends"],
                                    name="ends/Reshape_out"))
    logits, slot = g.read(h, seg, k)
    g.nodes.append(helper.make_node("Identity", [logits], ["logits"], name="logits"))
    g.nodes.append(helper.make_node("Identity", [slot], ["slots"], name="slots"))
    ins = [_value("features", F32, ["T", NMEL])]
    outs = [_value("logits", F32, ["P", g.cfg["nch"] + 1]), _value("slots", I64, ["P"]), _value("ends", I64, ["K"])]
    return ins, outs


def stream(g):
    """one step of infer.Stream._read's frame net: chunks s - 1 and s over the stored inputs of earlier chunks"""
    c = g.cfg
    df, lf = c["df"], c["lf"]
    p = g.front("features", g.op("Unsqueeze", ["limit", g.const([0], np.int64)], "c1"))
    new = g.op("Slice", [p, g.op("Unsqueeze", ["skip", g.const([0], np.int64)], "front"),
                         g.const([-1], np.int64), g.const([0], np.int64)], "front")
    g.nodes.append(helper.make_node("Identity", [new], ["front"], name="front"))
    h = g.positions(g.op("Concat", ["past_front", new], "pos", axis=0))
    h = g.op("Slice", [h, g.op("Shape", ["past_front"], "pos", start=0, end=1), g.const([BIG], np.int64),
                       g.const([0], np.int64)], "pos")
    h, cache = g.frame_net(h, "past_cache", "mask")
    g.nodes.append(helper.make_node("Identity", [cache], ["cache"], name="cache"))
    g.nodes.append(helper.make_node("Identity", [h], ["states"], name="states"))
    g.nodes.append(helper.make_node("Identity", [g.cut(g.op("Concat", ["prev_state", h], "cut", axis=0))], ["cut"],
                                    name="cut"))
    ins = [_value("features", F32, ["M", NMEL]), _value("skip", I64, []), _value("limit", I64, []),
           _value("past_front", F32, ["F", df]), _value("past_cache", F32, [lf, "C", df]),
           _value("mask", BOOL, ["Q", "C_plus_Q"]), _value("prev_state", F32, ["R", df])]
    outs = [_value("front", F32, ["Q", df]), _value("cache", F32, [lf, "Q", df]), _value("states", F32, ["Q", df]),
            _value("cut", F32, ["R_plus_Q", 2])]
    return ins, outs


def read(g):
    """frame states and each frame's syllable (0, 1, ...) -> logits, slots"""
    k = g.op("Add", [g.op("ReduceMax", ["segments"], "read", keepdims=1), g.const(1, np.int64)], "read")
    logits, slot = g.read("states", "segments", k)
    g.nodes.append(helper.make_node("Identity", [logits], ["logits"], name="logits"))
    g.nodes.append(helper.make_node("Identity", [slot], ["slots"], name="slots"))
    ins = [_value("states", F32, ["L", g.cfg["df"]]), _value("segments", I64, ["L"])]
    outs = [_value("logits", F32, ["P", g.cfg["nch"] + 1]), _value("slots", I64, ["P"])]
    return ins, outs


DOCS = {
    "model": "Paxa PoopeyASR, a whole clip: log-mel features of the sound [T, 128] -> character logits [P, nch + 1], "
             "each place's syllable [P], the frames that end a syllable [K].",
    "stream": "Paxa PoopeyASR, one step of a live stream: the frame net over two 640 ms chunks with the stored "
              "inputs of the 12 chunks before, and the syllable cut's logits.",
    "read": "Paxa PoopeyASR, the syllable reader: frame states [L, df] and each frame's syllable [L] -> character "
            "logits [P, nch + 1], each place's syllable [P].",
}


def build(sd, cfg, kind, meta):
    g = Graph(sd, cfg)
    ins, outs = {"model": whole, "stream": stream, "read": read}[kind](g)
    graph = helper.make_graph(g.nodes, "poopeyasr_" + kind, ins, outs, g.inits, doc_string=DOCS[kind])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="paxa-poopeyasr",
                          ir_version=IR_VERSION, doc_string=DOCS[kind])
    helper.set_model_props(m, meta)
    onnx.checker.check_model(m, full_check=True)
    return m, g.used


def export(model_dir, out_dir, weights="fp32"):
    """the three graphs of a release folder's weights -> {file name: path}"""
    model_dir, out_dir = pathlib.Path(model_dir), pathlib.Path(out_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    data = (model_dir / FILES[weights]).read_bytes()
    sd = load_file(str(model_dir / FILES[weights]))
    if weights == "fp32" and any(k.endswith(".weight_scale") for k in sd):
        raise SystemExit("%s holds int8 weights: pass --weights int8" % FILES[weights])
    meta = {"config": json.dumps(cfg, ensure_ascii=False), "weights": FILES[weights],
            "weights_sha256": hashlib.sha256(data).hexdigest()}
    out_dir.mkdir(parents=True, exist_ok=True)
    used, paths = set(), {}
    for kind in ("model", "stream", "read"):
        m, u = build(sd, cfg, kind, meta)
        if kind == "model" and u != set(sd):                                       # the whole clip uses every tensor
            raise SystemExit("the graph and %s differ: %s" % (FILES[weights], sorted(set(sd) ^ u)))
        used |= u
        name = kind + (".int8" if weights == "int8" else "") + ".onnx"
        onnx.save_model(m, str(out_dir / name))
        paths[name] = out_dir / name
    assert used == set(sd)
    return paths


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    w = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else "fp32"
    if w in args:
        args.remove(w)
    if len(args) != 2 or w not in FILES:
        sys.exit(__doc__)
    for name, path in export(args[0], args[1], w).items():
        print("%s  %d bytes  sha256 %s" % (name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()))
