"""Transcribe a file: python examples/transcribe.py clip.wav"""
import sys
import poopeyasr

model = poopeyasr.load()                                  # or load(weights="int8"): a smaller download
result = model.transcribe(sys.argv[1])
print(result["text"])
for w in result["words"][:10]:                            # result["syllables"] has the same, for each syllable
    print("%6.2f %6.2f  %s" % (w["start"], w["end"], w["text"]))
