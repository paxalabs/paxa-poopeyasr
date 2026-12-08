"""Word times and subtitles (SRT and WebVTT) from the syllable times of a transcript.

A syllable's span runs from the end of the one before it, so a pause shows as a gap between syllables or as a span
far longer than a spoken syllable. A word's time runs from its first syllable to its last (Thai words from
PyThaiNLP). Cues break only between words, never inside one: at a long pause, or, when a cue grows too long, at its
longest pause. A cue too short to read joins its nearer neighbour."""
import unicodedata

SYL_S = 0.35        # longer than nearly every spoken syllable: a longer span holds a pause
TRIM_S = 0.3        # a cue shows from the speech when its first span holds a pause this long
MIN_S = 0.8         # a cue shorter than this joins a neighbour less than JOIN_S away
JOIN_S = 1.5


def _width(text):
    """characters as they take space on screen: Thai vowel and tone marks above or below a letter take none"""
    return sum(not unicodedata.combining(c) and unicodedata.category(c) != "Mn" for c in text)


LEAD = "\u0e40\u0e41\u0e42\u0e43\u0e44"      # เ แ โ ใ ไ: written before the consonant they are spoken after


def tidy(syllables):
    """the syllables, each vowel written before its consonant (เ แ โ ใ ไ) moved from the end of one syllable to the
    next, where it is spoken: the model writes "ว่าเ" "ปลือก" for "ว่า" "เปลือก" """
    out = [dict(s) for s in syllables if s["text"]]
    for i in range(len(out) - 1):
        t, k = out[i]["text"], len(out[i]["text"])
        while k and t[k - 1] in LEAD:
            k -= 1
        if k < len(t) and "\u0e01" <= out[i + 1]["text"][:1] <= "\u0e2e":
            out[i]["text"], out[i + 1]["text"] = t[:k], t[k:] + out[i + 1]["text"]
            if not k:                                   # nothing left: its time goes to the syllable it joined
                out[i + 1]["start"] = out[i]["start"]
    return [s for s in out if s["text"]]


def _shown(s):
    """a syllable's start, from the speech rather than from the pause before it"""
    return s["end"] - SYL_S if s["end"] - s["start"] - SYL_S >= TRIM_S else s["start"]


def _latin_pair(a, b):
    return a.isascii() and a.isalnum() and b.isascii() and b.isalnum()


def _word_starts(text, off):
    """the syllables a word starts at: where two words meet at a syllable edge (two words that share a syllable
    cannot be told apart in time, so they stay together)"""
    from pythainlp.tokenize import word_tokenize
    edge = {o: i for i, o in enumerate(off)}
    starts, n, last = [], 0, None                       # last: where the previous word ended
    for w in word_tokenize(text, engine="newmm", keep_whitespace=True):
        a, n = n, n + len(w)
        if not w.strip():
            continue
        a += len(w) - len(w.lstrip())
        if last is not None:
            at = [edge[o] for o in range(last, a + 1) if o in edge]
            if at and not (last == a and _latin_pair(text[a - 1], text[a])):
                starts.append(at[-1])
        last = n - (len(w) - len(w.rstrip()))
    return starts


def _spans(syl, k=0):
    """tidied syllables -> [(a, b)]: the syllables a:b of each word, from syllable k on"""
    off = [0]
    for s in syl[k:]:
        off.append(off[-1] + len(s["text"]))
    text = "".join(s["text"] for s in syl[k:])
    cut = [0] + _word_starts(text, off) + [len(syl) - k] if len(syl) > k else [0]
    return [(k + a, k + b) for a, b in zip(cut, cut[1:]) if text[off[a]:off[b]].strip()]


def _word(syl, a, b):
    return {"start": round(_shown(syl[a]), 2), "end": syl[b - 1]["end"],
            "text": "".join(s["text"] for s in syl[a:b]).strip()}


def words(result):
    """{"syllables": [...]} -> [{"start", "end", "text"}], one for each word"""
    syl = tidy(result["syllables"])
    return [_word(syl, a, b) for a, b in _spans(syl)]


def _word_ends(text):
    """character offsets where a word ends"""
    from pythainlp.tokenize import word_tokenize
    ends, n = set(), 0
    for w in word_tokenize(text, engine="newmm", keep_whitespace=True):
        n += len(w)
        ends.add(n)
    return ends


def cues(result, max_chars=40, max_s=6.0, pause_s=0.6):
    """{"syllables": [...]} -> [(start, end, text)]: a new cue after a pause of pause_s or more, and before a cue
    would pass max_chars on screen or last longer than max_s"""
    syl = tidy(result["syllables"])
    if not syl:
        return []
    off = [0]
    for s in syl:
        off.append(off[-1] + len(s["text"]))
    text = "".join(s["text"] for s in syl)
    ends = _word_ends(text)

    def pause(i):                                       # the silence before syllable i
        return max(0.0, syl[i]["start"] - syl[i - 1]["end"]) + max(0.0, syl[i]["end"] - syl[i]["start"] - SYL_S)

    def between_words(i):                               # a cue may start at syllable i
        a, b = syl[i - 1]["text"][-1:], syl[i]["text"][:1]
        return off[i] in ends and not _latin_pair(a, b)

    spans, first = [], 0
    for i in range(1, len(syl)):
        if pause(i) >= pause_s and between_words(i):
            spans.append((first, i)); first = i
        elif syl[i]["end"] - syl[first]["start"] > max_s or _width(text[off[first]:off[i + 1]]) > max_chars:
            ok = [j for j in range(first + 1, i + 1) if between_words(j)]
            if not ok:                                  # one word longer than a cue: it runs long rather than split
                continue
            late = [j for j in ok if _width(text[off[first]:off[j]]) >= max_chars // 3] or ok
            j = max(late, key=lambda j: (pause(j), j))
            spans.append((first, j)); first = j
    spans.append((first, len(syl)))

    k = 0                                               # a cue too short to read joins its nearer neighbour
    while k < len(spans) and len(spans) > 1:
        a, b = spans[k]
        before = pause(a) if k else float("inf")
        after = pause(spans[k + 1][0]) if k + 1 < len(spans) else float("inf")
        if syl[b - 1]["end"] - _shown(syl[a]) >= MIN_S or min(before, after) >= JOIN_S:
            k += 1
        elif before <= after:
            spans[k - 1] = (spans[k - 1][0], b); del spans[k]; k -= 1
        else:
            spans[k + 1] = (a, spans[k + 1][1]); del spans[k]
    return [(_shown(syl[a]), syl[b - 1]["end"], text[off[a]:off[b]].strip()) for a, b in spans]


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
