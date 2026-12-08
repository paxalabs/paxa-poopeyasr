"""Subtitles (SRT and WebVTT) from the syllable times of a transcript."""
import unicodedata


def _width(text):
    """characters as they take space on screen: Thai vowel and tone marks above or below a letter take none"""
    return sum(not unicodedata.combining(c) and unicodedata.category(c) != "Mn" for c in text)


def cues(result, max_chars=40, max_s=6.0, gap_s=0.5):
    """{"syllables": [...]} -> [(start, end, text)]: a new cue at a pause longer than gap_s, or when a cue would
    pass max_chars on screen or last longer than max_s"""
    out, cur = [], []
    for s in result["syllables"]:
        if cur and (s["start"] - cur[-1]["end"] > gap_s or s["end"] - cur[0]["start"] > max_s
                    or _width("".join(c["text"] for c in cur) + s["text"]) > max_chars):
            out.append(cur); cur = []
        cur.append(s)
    if cur:
        out.append(cur)
    return [(c[0]["start"], c[-1]["end"], "".join(x["text"] for x in c).strip()) for c in out]


def _stamp(t, sep):
    ms = int(round(t * 1000))
    return "%02d:%02d:%02d%s%03d" % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, sep, ms % 1000)


def to_srt(result, **kw):
    """A transcript -> the text of an .srt file"""
    return "".join("%d\n%s --> %s\n%s\n\n" % (i, _stamp(a, ","), _stamp(b, ","), t)
                   for i, (a, b, t) in enumerate(cues(result, **kw), 1))


def to_vtt(result, **kw):
    """A transcript -> the text of a .vtt file"""
    return "WEBVTT\n\n" + "".join("%s --> %s\n%s\n\n" % (_stamp(a, "."), _stamp(b, "."), t)
                                  for a, b, t in cues(result, **kw))
