"""Paxa PoopeyASR: open speech recognition for Thai and English, with a timestamp for every word and syllable.

    import poopeyasr
    model = poopeyasr.load()                     # downloads the weights from Hugging Face once
    result = model.transcribe("clip.wav")        # {"text", "words": [{"start", "end", "text"}], "syllables": [...]}
    result = model.transcribe("clip.wav", boost=["Paxa Labs"])    # favour names and terms
    open("clip.srt", "w").write(poopeyasr.to_srt(result))
"""
from .api import REPO, Recognizer, cut_points, load, read_audio
from .infer import SR, Model, Stream
from .subtitles import to_srt, to_vtt, words

__version__ = "0.3.0"
__all__ = ["load", "read_audio", "cut_points", "Recognizer", "Model", "Stream", "to_srt", "to_vtt", "words", "SR", "REPO"]
