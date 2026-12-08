"""poopeyasr FILE [FILE ...] [--srt | --vtt | --json] [--stream] [--weights fp32|bf16|int8] [--model REPO_OR_DIR]"""
import argparse, json, os, sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="poopeyasr", description="Thai and English speech to text (Paxa PoopeyASR).")
    p.add_argument("files", nargs="+", help="audio or video files (any format ffmpeg reads)")
    out = p.add_mutually_exclusive_group()
    out.add_argument("--srt", action="store_true", help="write subtitles to FILE.srt beside each file")
    out.add_argument("--vtt", action="store_true", help="write subtitles to FILE.vtt beside each file")
    out.add_argument("--json", action="store_true", help="print the text and each word's and syllable's start and end")
    p.add_argument("--stream", action="store_true", help="read the audio as a live stream would")
    p.add_argument("--weights", default="fp32", choices=["fp32", "bf16", "int8"])
    p.add_argument("--model", default=None, help="a Hugging Face repo id or a local folder")
    p.add_argument("--device", default=None, help="cpu or cuda (default: cuda when available)")
    a = p.parse_args(argv)

    from . import api, subtitles
    model = api.load(a.model or api.REPO, weights=a.weights, device=a.device)
    for f in a.files:
        r = model.transcribe(f, stream=a.stream)
        if a.srt or a.vtt:
            ext = ".srt" if a.srt else ".vtt"
            path = os.path.splitext(f)[0] + ext
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(subtitles.to_srt(r) if a.srt else subtitles.to_vtt(r))
            print(path, file=sys.stderr)
        elif a.json:
            print(json.dumps(r, ensure_ascii=False, indent=1))
        else:
            print(("%s: " % f if len(a.files) > 1 else "") + r["text"])


if __name__ == "__main__":
    main()
