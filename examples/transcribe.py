"""Transcribe a file: python examples/transcribe.py clip.wav"""
import sys
import poopeyasr

model = poopeyasr.load()                                  # or load(weights="int8"): a smaller download
result = model.transcribe(sys.argv[1])
print(result["text"])
for s in result["syllables"][:10]:
    print("%6.2f %6.2f  %s" % (s["start"], s["end"], s["text"]))
