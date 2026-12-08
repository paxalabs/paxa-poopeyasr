"""Thai subtitles for a video or audio file: python examples/subtitles.py video.mp4 (writes video.srt)"""
import os, sys
import poopeyasr

model = poopeyasr.load()
result = model.transcribe(sys.argv[1])                    # long files are cut at pauses and read piece by piece
path = os.path.splitext(sys.argv[1])[0] + ".srt"
with open(path, "w", encoding="utf-8") as f:
    f.write(poopeyasr.to_srt(result))
print(path)
