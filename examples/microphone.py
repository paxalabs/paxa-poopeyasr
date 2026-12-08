"""Live transcription from the microphone: pip install sounddevice, then python examples/microphone.py
Text is final 640 to 1,280 ms after it is spoken. Ctrl-C to stop."""
import queue
import sounddevice as sd
import poopeyasr

model = poopeyasr.load()
stream = model.stream()
pieces = queue.Queue()
shown = ""
with sd.InputStream(samplerate=poopeyasr.SR, channels=1, dtype="float32", blocksize=1600,
                    callback=lambda data, frames, time, status: pieces.put(data[:, 0].copy())):
    print("Listening...")
    try:
        while True:
            text = stream.feed(pieces.get())["text"]
            if text != shown:
                print(text[len(shown):], end="", flush=True)
                shown = text
    except KeyboardInterrupt:
        print(stream.finish()["text"][len(shown):])
