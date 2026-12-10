<p align="center">
  <a href="https://paxalabs.com"><img src="https://cdn-uploads.huggingface.co/production/uploads/noauth/8ewXdME3Gddy0ZMHWzEJ0.png" alt="Paxa Labs" width="190"></a>
</p>

<h1 align="center">Paxa PoopeyASR</h1>

<p align="center">
  Open Thai and English speech recognition (ASR, speech-to-text) in 50.5M parameters.<br>
  Fast on a CPU, with a timestamp for every word and syllable, word boost, live streaming and subtitles.
</p>

<p align="center">
  <a href="https://huggingface.co/paxalabs/paxa-poopeyasr-50m"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-paxa--poopeyasr--50m-yellow" alt="Model on Hugging Face"></a>
  <a href="https://arxiv.org/abs/2612.05198"><img src="https://img.shields.io/badge/arXiv-2612.05198-b31b1b" alt="arXiv"></a>
  <a href="https://www.npmjs.com/package/@paxalabs/poopeyasr"><img src="https://img.shields.io/badge/npm-%40paxalabs%2Fpoopeyasr-cb3837" alt="JavaScript package on npm"></a>
  <a href="https://github.com/paxalabs/paxa-poopeyasr/blob/main/LICENSE"><img src="https://img.shields.io/badge/code-Apache%202.0-blue" alt="Code licence"></a>
</p>

<p align="center"><a href="#ภาษาไทย">ภาษาไทย</a></p>

It transcribes Thai, English, and Thai with English words in it, including Isan. On the
[Thai ASR Leaderboard](https://thai-asr-leaderboard.visai.ai/) of 1 December 2026 it had the lowest weighted
character error rate of the open models (13.33%), at 161 times real time on 8 CPU threads.

- A start and end time for every word and syllable
- Word boost: names and terms you list win where the model heard something close to them
- Subtitles (SRT, WebVTT) that break between words, never inside one
- Live streaming, the text final 640 to 1,280 ms after it is spoken
- Recordings of any length, in any format ffmpeg reads
- Runs on a CPU; the int8 weights are a 57 MB download
- Runs in a web page too, on WebGPU or WebAssembly, with the JavaScript package
  [`@paxalabs/poopeyasr`](https://github.com/paxalabs/paxa-poopeyasr/tree/main/js)
- ONNX graphs, fp32 and int8, for ONNX Runtime and other runtimes

## Install

```bash
pip install paxa-poopeyasr          # Python
npm install @paxalabs/poopeyasr     # JavaScript: browsers, Node.js, Bun, Deno
```

The weights are on [Hugging Face](https://huggingface.co/paxalabs/paxa-poopeyasr-50m) behind a short form: accept
the terms there, then run `hf auth login`. Reading M4A or video files needs [ffmpeg](https://ffmpeg.org).
For JavaScript, see [In the browser](#in-the-browser).

## Use

```python
import poopeyasr

model = poopeyasr.load()                    # or load(weights="int8"): same accuracy, 57 MB download
result = model.transcribe("clip.wav")
print(result["text"])
print(result["words"][:3])                  # [{"start": 0.12, "end": 0.5, "text": "สวัสดี"}, ...]
```

Every word and every syllable (`result["syllables"]`) has a start and end time in seconds, the last one ending
where the speech does. Thai words come from [PyThaiNLP](https://github.com/PyThaiNLP/pythainlp).

From the command line:

```bash
poopeyasr clip.wav                          # prints the text
poopeyasr video.mp4 --srt                   # writes video.srt (Thai subtitles)
poopeyasr clip.wav --json                   # text, word and syllable times
poopeyasr clip.wav --boost "Paxa Labs" กะหล่ำปีแดง     # favours these words
```

Recordings longer than 30 seconds are cut at pauses and read piece by piece.

## Word boost

```python
result = model.transcribe("clip.wav", boost=["Paxa Labs", "กะหล่ำปีแดง"])
```

A boost word wins where the model heard something close to it, and changes nothing elsewhere. Raise `boost_score`
to favour the words more, at the risk of hearing them where they were not said, or give each word its own score
with a dict. The model writes numbers as words, so a boost word with digits is left out with a warning, and
punctuation in one reads as a space ("Wi-Fi" as "wi fi"). `model.stream(boost=[...])` takes them too.

## Live streaming

```python
stream = model.stream()
for piece in audio_pieces:                  # 16 kHz mono float32, any piece size
    print(stream.feed(piece)["text"])       # text is final 640 to 1,280 ms after it is spoken
result = stream.finish()                    # text, words and syllables, as transcribe gives them
print(result["words"])
```

[`examples/microphone.py`](https://github.com/paxalabs/paxa-poopeyasr/blob/main/examples/microphone.py) transcribes your microphone live (`pip install sounddevice`).

## In the browser

[`@paxalabs/poopeyasr`](https://github.com/paxalabs/paxa-poopeyasr/tree/main/js) runs the model in a web page, on
WebGPU or on the CPU in WebAssembly, so the audio never leaves the device. It gives the same text and syllable times
as this package, for a whole recording or live from the microphone.

```js
import { load } from "@paxalabs/poopeyasr";

const model = await load();
const result = await model.transcribe(file);
const listening = await model.listen({ onResult: (live) => console.log(live.text) });   // live from the microphone
```

## ONNX

The network is on Hugging Face as ONNX graphs too, in `onnx/` beside the weights (opset 17), fp32 and int8:

| Graph | Reads |
| --- | --- |
| `model.onnx`, `model.int8.onnx` | a clip of up to 30 s, whole |
| `stream.onnx`, `stream.int8.onnx` | a live stream, a step at a time: two 640 ms chunks, with what it keeps of the 12 before |
| `read.onnx`, `read.int8.onnx` | a live stream's syllables |

[`examples/onnx_transcribe.py`](https://github.com/paxalabs/paxa-poopeyasr/blob/main/examples/onnx_transcribe.py)
runs them with numpy and onnxruntime, no torch, and gives the same text as `transcribe`, whole and live:

```bash
pip install onnxruntime numpy soundfile
hf download paxalabs/paxa-poopeyasr-50m --include "onnx/*.int8.onnx" --local-dir poopeyasr
python examples/onnx_transcribe.py poopeyasr/onnx clip.wav --int8              # a 16 kHz WAV; --stream to read it live
```

`model.onnx` takes the log-mel features of a clip's sound, `features` [T, 128] (T = samples // 160), and gives
`logits` [P, 101] (the scores of each character place), `slots` [P] (the syllable each place is in) and `ends` [K]
(the 20 ms frame each syllable ends on). The text is each place's best character, repeats merged and blanks dropped
within each syllable. The features, that reading, the syllable times, cutting long recordings and the live stream's
bookkeeping stay in code, a few lines each in the example. The int8 graphs keep each weight as int8 with its scale and
dequantize it in the graph: they compute with exactly the weights `load(weights="int8")` does.
[`tools/onnx_export.py`](https://github.com/paxalabs/paxa-poopeyasr/blob/main/tools/onnx_export.py) writes the graphs
from the safetensors files.

## License

The code is Apache 2.0. The weights, on Hugging Face, are CC BY-SA 4.0.

- **Using it:** please credit **"Paxa PoopeyASR by Paxa Labs"** with a link to the [model page](https://huggingface.co/paxalabs/paxa-poopeyasr-50m).
- **Sharing it or a model made from it** (fine-tuned, distilled, quantized, merged, converted): you must credit it
  the same way, state your changes, and keep CC BY-SA 4.0.

## Citation

```bibtex
@misc{nathong2026poopeyasr,
  title         = {Paxa PoopeyASR: A Syllable-Rate Speech Recognizer for Thai and English},
  author        = {Nathong, Pakorn and Jirabovonvisut, Phatrasek and Chaksangchaichot, Chompakorn},
  year          = {2026},
  eprint        = {2612.05198},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.05198}
}
```

## ภาษาไทย

Paxa PoopeyASR เป็นโมเดลแปลงเสียงพูดเป็นข้อความ (ASR / Speech-to-Text) แบบโอเพนซอร์สสำหรับภาษาไทยและภาษาอังกฤษ
ขนาด 50.5 ล้านพารามิเตอร์ จาก [Paxa Labs](https://paxalabs.com) ถอดเสียงภาษาไทย ภาษาอังกฤษ ภาษาไทยที่มีคำอังกฤษปน
และภาษาอีสาน พร้อมเวลาของทุกคำและทุกพยางค์ ระบุคำที่ต้องการให้จำได้แม่นขึ้น (word boost) เช่นชื่อคนหรือศัพท์เฉพาะ
ทำซับไตเติล (.srt) และถอดเสียงสดได้บน CPU โดยไม่ต้องใช้ GPU และใช้ในเว็บเบราว์เซอร์ได้ด้วยแพ็กเกจ
[`@paxalabs/poopeyasr`](https://github.com/paxalabs/paxa-poopeyasr/tree/main/js) ซึ่งถอดเสียงบนเครื่องของผู้ใช้เอง
ไฟล์เสียงไม่ถูกส่งออกไปไหน

```bash
pip install paxa-poopeyasr
poopeyasr video.mp4 --srt                   # ทำซับไตเติลภาษาไทย
poopeyasr clip.wav --boost กะหล่ำปีแดง          # เน้นคำที่ระบุ
```

ใช้ได้ทั้งส่วนตัวและเชิงพาณิชย์ โปรดให้เครดิต **"Paxa PoopeyASR by Paxa Labs"** พร้อมลิงก์ไปยัง
[หน้าโมเดล](https://huggingface.co/paxalabs/paxa-poopeyasr-50m)
อ่านเพิ่มเติมเกี่ยวกับระบบรู้จำเสียงพูดภาษาไทยได้ที่ [paxalabs.com/asr](https://paxalabs.com/asr)
