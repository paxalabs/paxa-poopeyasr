"""Writes the reference the JS package's model tests compare with: for each clip, its samples and the Python
package's features, frame states, syllable cuts, character logits and transcripts, whole and live, read with the
int8 weights on the CPU.

    python js/tools/golden.py MODEL_DIR CLIPS_DIR OUT_DIR

MODEL_DIR holds config.json and model.int8.safetensors; CLIPS_DIR holds 16 kHz mono float32 little-endian clips
(*.f32, as `ffmpeg -i clip.m4a -f f32le -ac 1 -ar 16000 clip.f32` writes them). OUT_DIR gets golden.safetensors
and golden.json. Clips longer than 30 s get transcripts only, since the network reads at most 30 s at a time."""
import json, pathlib, sys, time
import numpy as np, torch
from safetensors.numpy import save_file
import poopeyasr
from poopeyasr import SR, api, cut_points, to_srt, to_vtt

BOOST = ["Paxa Labs", "พาซ่า", "ต้มยำกุ้ง", "ลาบ", "บัวลอย", "ไปหาของ", "coffee", "Wi-Fi", "R2-D2"]
PIECE = 1600        # a live stream is fed 100 ms at a time


def live(stream, wav):
    """a live stream fed wav PIECE samples at a time -> each feed's text, and finish()'s transcript"""
    feeds = [stream.feed(wav[i:i + PIECE])["text"] for i in range(0, len(wav), PIECE)]
    return {"feeds": feeds, "result": stream.finish()}


@torch.no_grad()
def main():
    model_dir, clips, out = map(pathlib.Path, sys.argv[1:4])
    rec = poopeyasr.load(str(model_dir), weights="int8", device="cpu")
    m, net = rec.model, rec.model.net
    tensors, results = {}, {}
    for f in sorted(clips.glob("*.f32")):
        wav = np.fromfile(f, "<f4")
        t0 = time.perf_counter()
        plain = rec.transcribe(wav)
        took = time.perf_counter() - t0
        r = {"samples": len(wav), "seconds": took, "cuts": cut_points(wav), "transcribe": plain,
             "boost": rec.transcribe(wav, boost=BOOST), "srt": to_srt(plain), "vtt": to_vtt(plain),
             "live": live(rec.stream(), wav), "live_boost": live(rec.stream(boost=BOOST), wav)}
        if len(wav) <= 30 * SR:
            x, n = m.mel(torch.as_tensor(wav))
            r["frames"] = n
            tensors[f.stem + ".mel"] = x[0].numpy()
            if n >= 2:
                h, olen = net.frames(x, n)
                hh = h[0]
                pairs = torch.cat([hh, torch.cat([hh[1:], torch.zeros_like(hh[:1])])], -1)
                logits, slot, spans = api._places(m, wav)
                tensors[f.stem + ".frames"] = hh.numpy()
                tensors[f.stem + ".cut"] = net.cut(pairs)[:, 0].contiguous().numpy()
                tensors[f.stem + ".logits"] = logits.float().numpy()
                tensors[f.stem + ".slot"] = np.asarray(slot, np.int32)
                r["spans"] = spans
        tensors[f.stem + ".wav"] = wav
        results[f.stem] = r
        print("%s: %.2f s of sound in %.2f s: %s" % (f.stem, len(wav) / SR, took, plain["text"][:60]))
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "golden.safetensors"))
    (out / "golden.json").write_text(json.dumps({"boost": BOOST, "clips": results}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
