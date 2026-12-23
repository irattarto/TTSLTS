"""Text and timing helpers for F5-TTS voices (no PyTorch, so the app and its tests can use them).

What was learnt making the voice1 F5 voice (work notes, 2026-10-17):

* The Hungarian F5 model's vocabulary is lowercase only. A capital letter is not in it and turns
  into a space ("Később" was read as "tésőbb"), so the text is always lowercased first.
* F5 often starts a reading with a stray sound ("Umadarak úr", "a reggelente"). A short filler
  word is read first and cut off afterwards, where speech recognition says the first real word
  starts (bad starts 65 % -> 32 % in the measurements); a reading that still starts wrong is
  tried again with another seed.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

FILLER = "nos, "  # read before the text, then cut off
FILLER_MAX_S = 1.6  # from the start of speech the filler is over by then (measured up to 1.4 s)
CUT_AFTER_START_S = 0.03
# A reading's melody depends on its random seed: measured on 15 sentences x 6 seeds, about four
# in ten came out flat (pitch range under 6 semitones, against 9-10 for a lively one), which
# sounds tired. Such a reading is tried once more with another seed and the livelier one kept.
# Under 6 a second reading was rarely livelier (12 sentences: 6 retaken, most came out as flat
# again) and the retakes made reading slower than playback, so only clearly flat ones are.
FLAT_SEMITONES = 5.0
SHORT_CHARS = 25  # a few words are flat anyway: not tried again for that
# characters that are not in the vocabulary but have a close one that is
_SAME = {"’": "'", "‘": "'", "—": "–", "(": ",", ")": ","}
# quotation marks were read as sounds: „milyen -> "imilyen", ország" -> "országkő"
_QUOTES = re.compile(r"[\"„”“«»]")
# a hyphen between words ("kisebb-nagyobb", "jöttek-mentek") was read badly: a space instead
_WORD_HYPHEN = re.compile(r"(?<=[a-záéíóöőúüű])-(?=[a-záéíóöőúüű])")
_LETTERS = re.compile(r"[^a-záéíóöőúüű]")


# "kép- és hangfelvétel" is said "kép és hangfelvétel": the hanging hyphen confused F5
_HANGING_HYPHEN = re.compile(r"(\w)-\s+(és|vagy|meg|illetve|valamint|ill\.)\s", re.IGNORECASE)
# brackets read as short pauses: "körök (DPK) első" -> "körök, DPK, első" (a comma stuck to the
# next word, as in "körök ,dpk", was read with a stray "i" in front)
_OPEN = re.compile(r"\s*[(\[]\s*")
_CLOSE = re.compile(r"\s*[)\]]")
_COMMA_GLUED = re.compile(r"\s+,(?=\S)")


# words said otherwise than written, which F5 reads by the letters: "kisebb" has a long s
_SAID_AS = [(re.compile(r"\b(leg)?kisebb", re.IGNORECASE), r"\1kissebb")]


def prepare_text(text: str, vocab: set[str]) -> str:
    """Lowercase ``text`` and keep only what the voice's vocabulary knows."""
    for pattern, said in _SAID_AS:
        text = pattern.sub(said, text)
    text = _HANGING_HYPHEN.sub(lambda m: f"{m.group(1)} {m.group(2)} ", text)
    text = _CLOSE.sub(",", _OPEN.sub(", ", text))
    text = _COMMA_GLUED.sub(", ", _QUOTES.sub("", text))
    out = []
    for ch in unicodedata.normalize("NFC", text.lower()):
        ch = _SAME.get(ch, ch)
        if ch in vocab:
            out.append(ch)
        elif ch.isspace():
            out.append(" ")
    return " ".join(_WORD_HYPHEN.sub(" ", "".join(out)).split())


def reference_text(text: str, vocab: set[str]) -> str:
    """The voice sample's text the way F5 wants it: prepared, ending in a full stop and a space."""
    text = prepare_text(text, vocab)
    if not text.endswith((".", "!", "?")):
        text += "."
    return text + " "


def letters(word: str) -> str:
    """The word's letters only; digits (Whisper writes "1848" for a spoken number) as words."""
    if any(ch.isdigit() for ch in word):
        from ttslts.tts.hu_numbers import spell_numbers

        word = spell_numbers(word)
    return _LETTERS.sub("", word.lower())


# Whisper writes some spoken words as their abbreviation: "doktor" was heard as "Dr.", so no
# reading of "Doktor Jani Krisztina" passed the start check, and a reading with "s" or "noh" of
# the filler left in front could be the one kept
_HEARD_AS = {
    "dr": "doktor",
    "prof": "professzor",
    "pl": "például",
    "kb": "körülbelül",
    "stb": "satöbbi",
    "ill": "illetve",
    "ifj": "ifjabb",
    "id": "idősebb",
}


def likeness(heard: str, expected: str) -> float:
    """How close what speech recognition heard is to ``expected``: 0.0 (another word) to 1.0
    (the same letters). The first letter must agree (v and w count as one: "Vinnetu"):
    "oldalinak" for "jobboldalinak" is the word with its start cut away, not another spelling."""
    a, b = letters(heard), letters(expected)
    a, b = _HEARD_AS.get(a, a), _HEARD_AS.get(b, b)
    if not a or not b:
        return 0.0
    if a[0].replace("w", "v") != b[0].replace("w", "v"):
        return 0.0
    return 1.0 if a == b else difflib.SequenceMatcher(None, a, b).ratio()


def same_word(heard: str, expected: str, close: float = 0.75) -> bool:
    """Whether speech recognition heard ``expected`` (allowing a letter or two to differ), see
    ``likeness``."""
    return likeness(heard, expected) >= close


def first_words(text: str, count: int = 2) -> list[str]:
    return [w for w in text.split() if letters(w)][:count]


def first_word(text: str) -> str:
    words = first_words(text, 1)
    return words[0] if words else ""


def filler_cut(
    words: list[tuple[str, float, float]], text: str, look: int = 3
) -> tuple[float, bool]:
    """Where to cut the filler off the reading of ``text``.

    ``words`` are (word, start s, end s) from speech recognition. Returns (cut time in seconds,
    whether the reading starts well). The cut is just after the start of the word that matches
    the text's first word, looked for among the first three; a short first word ("a", "az") only
    counts when the next word matches too, as another "a" comes soon. Recognition sometimes hears
    the filler and the first word as one ("nosvinetu"): then the cut goes where that word's last
    letters start. If nothing matches, the cut is between the first two words. ``look``: how many
    words to look among (a part's lead word in front is heard as one to three words).
    """
    if not words:
        return 0.0, False
    wanted = first_words(text)
    if not wanted:
        return 0.0, False
    expected_first = wanted[0]
    expected = letters(expected_first)

    def starts_here(i: int) -> bool:
        if not same_word(words[i][0], expected_first):
            return False
        if len(expected) > 2 or len(wanted) < 2:
            return True
        return i + 1 < len(words) and same_word(words[i + 1][0], wanted[1])

    def better_later(i: int) -> bool:
        # the filler heard as something like the first word: "Anos" passed for "azonos" (4 of its
        # 6 letters), and the cut at its start kept "anos azonos nevű"; the word itself comes next
        here = likeness(words[i][0], expected_first)
        return any(
            starts_here(k) and likeness(words[k][0], expected_first) > here
            for k in range(i + 1, min(look, len(words)))
        )

    for i, (word, start, end) in enumerate(words[:look]):
        if starts_here(i) and not better_later(i):
            before = words[i - 1][2] if i else 0.0
            # 30 ms into it: Whisper puts a word's start early, and cutting right there left the
            # filler's "s" (heard as "és"); measured best of 0-200 ms, 120 ms cuts into words
            return max(before, start + CUT_AFTER_START_S), True
        heard = letters(word)
        if i:
            continue
        # the merged word's tail may be heard a letter or two shorter or longer than written
        # (names especially: "vinetu"), and at least two letters of filler are left in front
        for size in range(len(expected) + 1, max(1, len(expected) - 3), -1):
            if 2 <= len(heard) - size and same_word(heard[-size:], expected, close=0.65):
                share = (len(heard) - size) / len(heard)
                return start + (end - start) * share, True
    # Whisper joins and splits words its own way ("anap" for "a nap", "oldsetterhend"): compare
    # the letters of the text's first two words with what is heard from the second word on
    target = "".join(letters(w) for w in wanted)
    for i in (1, 2):
        heard = "".join(letters(w[0]) for w in words[i : i + 3])[: len(target) + 2]
        if joined_match(heard, target, letters(wanted[0])):
            return max(words[i - 1][2], words[i][1] + CUT_AFTER_START_S), True
    if len(words) >= 2:
        return (words[0][2] + words[1][1]) / 2, False
    return words[0][2], False


def melody_range(audio, sr: int) -> float:
    """How lively a reading sounds: its pitch range (10th to 90th percentile) in semitones."""
    import numpy as np

    from ttslts.audio.dsp import estimate_f0, resample

    f0 = estimate_f0(
        resample(np.asarray(audio, dtype=np.float32), sr, 16000), 16000, fmin=50, fmax=300
    )
    voiced = f0[f0 > 0]
    if len(voiced) < 20:
        return 0.0
    return float(12 * np.log2(np.percentile(voiced, 90) / np.percentile(voiced, 10)))


def is_lively(melody: float, text: str) -> bool:
    return melody >= FLAT_SEMITONES or len(text) < SHORT_CHARS


# shorter sentences are read together with the next one. 40 joined "Milyen az ellenzéki lét?"
# with "Szar!" and the next one: read in one go, they ran together without their pauses
MIN_CHUNK_CHARS = 20
SECONDS_PER_CHAR = 0.065  # about how long F5 takes to say one character (voice1: 13-14/s)


def join_short(sentences: list[tuple[str, float]], paragraph_s: float) -> list[tuple[str, float]]:
    """Read short sentences ("Szar!") together with the next one. Alone, a one-word sentence
    and the filler in front of it were heard as one word and cut away whole; together they also
    sound more natural. A pause of ``paragraph_s`` or more (a line break) is never joined over."""
    out: list[tuple[str, float]] = []
    text, pause = "", 0.0
    for sentence, pause_after in sentences:
        text = f"{text} {sentence}".strip()
        pause = pause_after
        if len(text) >= MIN_CHUNK_CHARS or pause_after >= paragraph_s:
            out.append((text, pause))
            text = ""
    if text:
        if out and out[-1][1] < paragraph_s:  # a short last sentence goes with the one before
            out[-1] = (f"{out[-1][0]} {text}", pause)
        else:
            out.append((text, pause))
    return out


def keep_enough(cut: float, length_s: float, text: str) -> float:
    """Never cut so much that less than half of what ``text`` should take is left."""
    expected = len(text) * SECONDS_PER_CHAR
    if length_s - cut >= 0.5 * expected:
        return cut
    return max(0.0, length_s - 0.5 * expected)


NO_FILLER_CHARS = 20  # shorter texts: the filler is cut by short_filler_cut, not filler_cut
# a word or two alone (Pronunciations > Listen) got ~0.9 s from F5 and came out as a stray vowel
# and a scrap, or as noise; with at least this long for the text the word is said whole
SHORT_MIN_S = 1.5


def short_filler_cut(words: list[tuple[str, float, float]], onset: float) -> float | None:
    """Where the word after the filler starts, for a text of a word or two: 30 ms before the word
    Whisper hears right after "nos" ("Anos", "Ennos,", "no"). The text's own word cannot be
    looked for, as a short or spelled-out one ("écsbí ó") is heard as anything ("HBU"). None
    when "nos" is not heard as a word of its own within FILLER_MAX_S of the speech ``onset``."""
    for (word, start, _end), after in zip(words, words[1:], strict=False):
        if start > onset + FILLER_MAX_S:
            break
        heard = letters(word)
        if re.search(r"no(s|sz)?$", heard):
            return max(0.0, after[1] - 0.03)
        if "nos" in heard:  # joined with the word ("Enosvinetú"): no time to cut at
            return None
    return None


def filler_joined(words: list[tuple[str, float, float]], filler: str = FILLER) -> bool:
    """Whether Whisper heard the filler run into the next word ("Anosvinetú", "Hánozózsa" for
    "no, zzsuzsa"): then there is no comma pause after it to find, a pause inside the word was taken
    for one ("vinetu" -> "tu"), and a share guessed inside the joined word cut too early ("ano")."""
    core = letters(filler).replace("o", "[oó]")
    return (
        bool(words)
        and bool(core)
        and bool(re.search(core + "[a-záéíóöőúüű]{2,}", letters(words[0][0])))
    )


def heard_enough(words: list[tuple[str, float, float]], text: str) -> bool:
    """After cutting a word or two: whether Whisper still hears at least half as many letters as
    the text has. Their spelling is not compared ("ef bí áj" is heard "FBI"), but a cut that kept
    only the end of the word ("vinetu" -> "Tu") fails."""
    heard = sum(len(letters(w)) for w, _, _ in words)
    return heard >= 0.5 * len(letters(text))


def pause_cut(audio, sr: int) -> float | None:
    """End of the comma pause after "nos" (60 ms or more at -30 dB under the peak, starting
    0.15-0.9 s after the speech starts), kept to 30 ms before the word; None if there is none.
    Not later: a pause inside the word was taken for it ("vinetu" kept only "tu")."""
    import numpy as np

    frame = max(1, int(0.01 * sr))
    n = len(audio) // frame
    if n == 0:
        return None
    level = np.sqrt((np.asarray(audio[: n * frame]).reshape(n, frame) ** 2).mean(axis=1))
    quiet = level < level.max() * 10 ** (-30 / 20)
    onset = int(round(leading_silence(audio, sr) / 0.01)) + 5
    i = onset + 15
    while i < min(n, onset + 90):
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        if j - i >= 6 and j < n:
            return max(0.0, j * 0.01 - 0.03)
        i = j
    return None


def leading_silence(audio, sr: int) -> float:
    """Seconds of near-silence before the speech starts (kept to 50 ms before it)."""
    import numpy as np

    frame = max(1, int(0.01 * sr))
    n = len(audio) // frame
    if n == 0:
        return 0.0
    level = np.sqrt((np.asarray(audio[: n * frame]).reshape(n, frame) ** 2).mean(axis=1))
    loud = np.flatnonzero(level > level.max() * 0.05)
    return max(0.0, (loud[0] if loud.size else 0) * 0.01 - 0.05)


def starts_with_text(words: list[tuple[str, float, float]], text: str) -> bool:
    """After the cut: does the reading start with the text's first word? (Whisper's word times
    are sometimes off by most of a second, and a cut placed by them took real words away.)"""
    wanted = first_words(text)
    if not words or not wanted:
        return False
    if same_word(words[0][0], wanted[0]):
        # unless the word after it is the first word, closer: the filler still in front ("Anos
        # azonos" for "azonos")
        return not (
            len(words) > 1
            and same_word(words[1][0], wanted[0])
            and likeness(words[1][0], wanted[0]) > likeness(words[0][0], wanted[0])
        )
    target = "".join(letters(w) for w in wanted)
    heard = "".join(letters(w[0]) for w in words[:3])
    return joined_match(heard, target, letters(wanted[0]))


def joined_match(heard: str, target: str, first: str) -> bool:
    """Whether the letters ``heard`` (words joined) are the text's first words ``target``; they
    must also begin like its first word, or "rendeztékmeg" would pass for "itt rendezték"."""
    start = first[: min(2, len(first))]
    if not heard or not heard.startswith(start):
        return False
    return difflib.SequenceMatcher(None, heard[: len(target)], target).ratio() >= 0.7


def trim_leftover(audio, sr: int, window_s: float = 0.8, text: str = "") -> float:
    """Seconds to cut off the start after the filler cut: what is left of "nos" before the first
    word. Two kinds were found: a faint hiss (about 45 dB under the speech, heard as an "s") and
    a short louder scrap followed by a gap. Cut to 30 ms before the first frame within 35 dB of
    the speech's loudest, skipping a scrap of up to 150 ms that is followed by 40 ms of quiet."""
    import numpy as np

    frame = int(0.01 * sr)
    n_all = len(audio) // frame
    if n_all < 5:
        return 0.0
    level = 10 * np.log10(
        (np.asarray(audio[: n_all * frame], dtype=np.float32).reshape(n_all, frame) ** 2).mean(
            axis=1
        )
        + 1e-12
    )
    speech = level > level.max() - 40
    n = min(n_all, int(window_s / 0.01))
    i = 0
    while i < n and not speech[i]:
        i += 1
    if i < n:  # a short scrap, then a gap, then the word: skip the scrap
        j = i
        while j < n and speech[j]:
            j += 1
        k = j
        while k < n and not speech[k]:
            k += 1
        # not when the text starts with a short word: "A" or "Az" and a small pause after it
        # looked just like a scrap and was cut away ("A tűzoltók" read as "tűzoltók")
        short_start = 0 < len(letters(first_word(text))) <= 2
        if j - i <= 15 and k - j >= 4 and k < n and not short_start:
            i = k
    return max(0.0, (min(i, n) - 5) * 0.01)  # 50 ms kept: a soft "m" or "j" sounded cut


def _start_frames(audio, sr: int, window_s: float = 0.8):
    """Per 10 ms frame of the start: dB under the loudest frame of the whole reading, and the
    share of sound under 1 kHz (vowels and voiced sounds), plus the number of frames looked at."""
    import numpy as np

    frame = int(0.01 * sr)
    n_all = len(audio) // frame
    frames = np.asarray(audio[: n_all * frame], dtype=np.float32).reshape(n_all, frame)
    level = 10 * np.log10((frames**2).mean(axis=1) + 1e-12)
    n = min(n_all, int(window_s / 0.01))
    spec = np.abs(np.fft.rfft(frames[:n] * np.hanning(frame), axis=1)) ** 2
    low = spec[:, np.fft.rfftfreq(frame, 1 / sr) < 1000].sum(axis=1) / (spec.sum(axis=1) + 1e-12)
    return (level - level.max())[:n], low, n


STRICT_MAX_S = 0.2  # the leftovers measured were 20-150 ms: a longer cut takes the text itself


def held_vowel_onset(audio, sr: int, text: str = "") -> float:
    """Strict start cleaning, text starting with a vowel: where a real vowel starts - loud (within
    20 dB of the loudest), mostly under 1 kHz and held for 50 ms. voice2's filler left a loud hiss
    or a murmur of 20-90 ms in front that ``vowel_onset`` took for the vowel ("picike hang előtte").
    A first word of one or two letters ("A rózsa") is short and unstressed: 20 ms within 28 dB
    count (held 50 ms, the cut went on to the "ó" and "A" was lost). At most STRICT_MAX_S."""
    if len(audio) < 5 * int(0.01 * sr):
        return 0.0
    level, low, n = _start_frames(audio, sr)
    short_word = 0 < len(letters(first_word(text))) <= 2
    hold, floor = (2, -28) if short_word else (5, -20)
    vowel = (level > floor) & (low > 0.6)
    for i in range(min(n - hold, int(STRICT_MAX_S / 0.01) + 1)):
        if vowel[i : i + hold].all():
            return i * 0.01
    return 0.0


VOICED_START = set("rlmnjv")  # sounds with no hiss of their own: a hiss in front is left of "nos"


def hiss_before_voiced(audio, sr: int, window_s: float = 0.25) -> float:
    """Strict start cleaning, text starting with r, l, m, n, j or v: the "s" of "nos" ran straight
    into it, with no pause to find ("sReggel", "sLassan": 40-130 ms of hiss at 2-4.5 kHz, then the
    voiced sound under 1 kHz). The word starts where sound under 1 kHz (within 25 dB of the
    loudest) holds for 80 ms, a murmur of 30-40 ms does not count; if there is hiss (within 35 dB,
    centre over 2 kHz) before that start, the cut goes 10 ms before it. Hiss later on, inside the
    word ("Mindenki"), is not looked at. 0 when the start is after ``window_s`` or not hissed."""
    if len(audio) < 5 * int(0.01 * sr):
        return 0.0
    level, low, n = _start_frames(audio, sr)
    centre = _centres(audio, sr, n)
    start = _voiced_start(level, low, n, window_s)
    if not start:
        return 0.0
    if not any(level[i] > -35 and centre[i] > 2000 for i in range(start)):
        return 0.0
    return max(0.0, (start - 1) * 0.01)


def _centres(audio, sr: int, n: int):
    """Spectral centre (Hz) of the first ``n`` 10 ms frames: over 2 kHz is a hiss ("s", "sz")."""
    import numpy as np

    frame = int(0.01 * sr)
    frames = np.asarray(audio[: n * frame], dtype=np.float32).reshape(n, frame)
    spec = np.abs(np.fft.rfft(frames * np.hanning(frame), axis=1)) ** 2
    freqs = np.fft.rfftfreq(frame, 1 / sr)
    return (spec * freqs).sum(axis=1) / (spec.sum(axis=1) + 1e-12)


def _voiced_start(level, low, n: int, window_s: float) -> int | None:
    """First frame of sound under 1 kHz within 25 dB of the loudest held for 80 ms (a murmur of
    30-40 ms does not count), looked for within ``window_s``; None if there is none."""
    voiced = (level > -25) & (low > 0.6)
    return next(
        (i for i in range(min(n - 8, int(window_s / 0.01) + 1)) if voiced[i : i + 8].all()), None
    )


H_HISS_DB = -21.0  # voice2: the "s" of "nos" in front of "hol" was -12..-18 dB; the "h" of
# "hirtelen" (said with a hiss, before "i") stayed under -24 dB in 8 readings marked fine by ear
S_MAX_LOW = 0.2  # share under 1 kHz: the "s" 0.01-0.19, a hissed "h" ("Hideg", "Hosszú") 0.2-0.8


def hiss_before_h(audio, sr: int, window_s: float = 0.3) -> float:
    """Strict start cleaning, text starting with "h": the "s" of "nos" ran into it with no pause
    ("Hol van" heard "Csolvan": 100 ms of loud hiss over 2 kHz, 40-60 ms of soft "h", then the
    vowel). Cut where the "s" ends, so the "h" stays. Without a vowel found, only a run of "s" at
    the very start is cut. The "s" is a hiss louder than H_HISS_DB with
    almost nothing under 1 kHz: a "h" before "i" is a hiss too, often a loud one, but breathy, with
    S_MAX_LOW or more of it under 1 kHz (counted as "s", "Hideg" and "Hosszú" lost their "h").
    0 when there is none."""
    if len(audio) < 5 * int(0.01 * sr):
        return 0.0
    level, low, n = _start_frames(audio, sr)
    centre = _centres(audio, sr, n)
    s = [centre[i] > 2000 and low[i] < S_MAX_LOW for i in range(n)]
    start = _voiced_start(level, low, n, window_s)
    if not start:  # an open vowel ("Hát": much of the "á" over 1 kHz) is not found that way:
        # then only an "s" right at the start is taken, never a hiss inside the word ("Hosszú")
        first = next((i for i in range(n) if level[i] > -40), n)
        start = first
        while start < n and s[start]:
            start += 1
    loud = [i for i in range(start) if s[i] and level[i] > H_HISS_DB]
    if not loud:
        return 0.0
    end = loud[-1] + 1
    while end < start and s[end]:  # its softer tail
        end += 1
    return end * 0.01


SCRAP_MAX_VOWEL_FRAMES = 2  # 10 ms frames: a scrap with a longer vowel in it is the text's own


def loud_scrap_end(audio, sr: int) -> float:
    """Strict start cleaning, text starting with a consonant: a scrap (within 30 dB of the
    loudest, up to 200 ms) then 40 ms quieter, then the word: the scrap is the filler's "s"
    ("Styúk"), louder in voice2 than ``trim_leftover`` expects. Cut to 30 ms before the word.
    Not when the scrap holds a vowel (over 20 ms mostly under 1 kHz): that is the first syllable
    and the quiet after it a stop ("Mi-t akar" lost "Mi", "Ha holnap" would lose "Ha"); the
    leftovers measured had a vowel share of 0.06-0.37, those syllables 0.97-0.99."""
    if len(audio) < 5 * int(0.01 * sr):
        return 0.0
    level, low, n = _start_frames(audio, sr)
    loud = level > -30
    i = 0
    while i < n and not loud[i]:
        i += 1
    j = i
    while j < n and loud[j]:
        j += 1
    k = j
    while k < n and not loud[k]:
        k += 1
    if j - i <= 20 and k - j >= 4 and k < n:
        if int((low[i:j] > 0.6).sum()) > SCRAP_MAX_VOWEL_FRAMES:
            return 0.0  # a syllable of the text, not a leftover
        return max(0.0, (k - 3) * 0.01)
    return 0.0


def quiet_before(audio, sr: int, at: float, back_s: float = 0.18) -> float:
    """The quietest 10 ms in the ``back_s`` before ``at`` (seconds): the comma's pause after
    "nos," in front of a first word that starts softly. A word starting with "h" is said under
    the speech's level, so the cut 30 ms into Whisper's start of it took the "h" ("Ha holnap"
    -> "a holnap", heard as "ahol nap"); the pause in front is the place to cut."""
    import numpy as np

    frame = int(0.01 * sr)
    end = min(int(at * sr), len(audio))
    start = max(0, end - int(back_s * sr))
    n = (end - start) // frame
    if n < 2:
        return at
    frames = np.asarray(audio[start : start + n * frame], dtype=np.float32).reshape(n, frame)
    quietest = int(np.argmin((frames**2).mean(axis=1)))
    return (start + quietest * frame) / sr


_COLON = re.compile(r"(?<=\w):\s+")


def colon_as_stop(text: str) -> str:
    """A colon after a word becomes a full stop: F5 said "csak ennyit mondott: holnap reggel
    indulunk" with no pause at all, with a comma or a dash too for voice1; with a full stop (the
    sentence split then pauses there) both voices were right by ear. "10:30" stays."""
    return _COLON.sub(". ", text)


PART_PAUSE_S = 0.12  # between the parts of a long sentence (they are cut at a comma or a dash)
# room left in each part for the words of its neighbours read with it (``part_context``): parts
# fill up to the limit, and a context word that does not fit is left out
CONTEXT_BYTES = 30


def part_context(parts: list[str], k: int) -> tuple[str, str]:
    """For part ``k`` of a long sentence: the last word of the part before it, read in front of it
    instead of the filler, and the first word of the next one, read after it; both are cut off
    again. Then the part goes on mid-sentence and does not end like a sentence (ear check on both
    voices: preferred to every part read afresh)."""
    lead = parts[k - 1].split()[-1] if k > 0 and parts[k - 1].split() else ""
    tail = parts[k + 1].split()[0] if k + 1 < len(parts) and parts[k + 1].split() else ""
    return lead, tail


def split_parts(text: str, max_bytes: int) -> list[str]:
    """A sentence too long for one F5 reading, cut at clause boundaries (comma, dash, semicolon,
    colon), each part at most ``max_bytes`` of UTF-8. F5 starts every part afresh, with a stray
    sound in front ("Igrandiózus"), so each part is read on its own with the filler."""
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]
    clauses = re.split(r"(?<=[,;:–])\s+", text)
    parts, current = [], ""
    for clause in clauses:
        joined = f"{current} {clause}".strip()
        if current and len(joined.encode("utf-8")) > max_bytes:
            parts.append(current)
            current = clause
        else:
            current = joined
    if current:
        parts.append(current)
    out = []
    for part in parts:  # a clause longer than the limit: as many words as fit, then the next
        line = ""
        for word in part.split():
            joined = f"{line} {word}".strip()
            if line and len(joined.encode("utf-8")) > max_bytes:
                out.append(line)
                line = word
            else:
                line = joined
        if line:
            out.append(line)
    return out


def tail_cut(
    words: list[tuple[str, float, float]], tail: str, audio, sr: int
) -> tuple[float | None, bool]:
    """Where to cut off ``tail`` (the next part's first word, read after a part of a long sentence
    so that the part does not end like a sentence): the quietest 10 ms between the end of the word
    before it and 80 ms into it (Whisper puts a word's start early). (None, False) when it is not
    heard among the last three words; (cut, True) otherwise."""
    wanted = first_word(tail)
    for i in range(len(words) - 1, max(-1, len(words) - 4), -1):
        word, start, _end = words[i]
        if i and same_word(word, wanted):
            before = words[i - 1][2]
            lo = min(before, start) - 0.05
            return quiet_before(audio, sr, start + 0.08, back_s=max(0.03, start + 0.08 - lo)), True
    return None, False


VOWELS = set("aáeéiíoóöőuúüű")


def starts_with_sibilant(text: str) -> bool:
    """Whether the text starts with s, sz, z, zs, c or cs: the "s" at the end of "nos, " runs
    into such a start ("sSzemmel", "Scsendben") with some voices (see f5_voices.OPTIONS)."""
    word = letters(first_word(text))
    return bool(word) and word[0] in "szc"


def soft_start(text: str) -> bool:
    """A first word starting with "h" or a vowel: said softly, and Whisper puts its start late, so
    the filler is cut in the pause before it (``quiet_before``), not 30 ms into it."""
    word = letters(first_word(text))
    return word[:1] == "h" or word[:1] in VOWELS


def starts_with_vowel(text: str) -> bool:
    word = letters(first_word(text))
    return bool(word) and word[0] in VOWELS


def _bands(audio, sr: int, window_s: float):
    """Per 10 ms (25 ms frames) of the start: the 70-400 Hz hum and the 2-8 kHz hiss in dB."""
    import numpy as np

    win, hop = int(0.025 * sr), int(0.01 * sr)
    n = (min(len(audio), int(window_s * sr)) - win) // hop + 1
    if n < 3:
        return None, None
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = np.asarray(audio, dtype=np.float32)[idx] * np.hanning(win)
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-12
    freq = np.fft.rfftfreq(win, 1 / sr)
    hum = 10 * np.log10(spec[:, (freq > 70) & (freq < 400)].sum(axis=1))
    hiss = 10 * np.log10(spec[:, (freq > 2000) & (freq < 8000)].sum(axis=1))
    return hum, hiss


def start_voicing(audio, sr: int, window_s: float = 0.15) -> float:
    """How voiced the hiss at the start is: in the first ``window_s``, over the frames whose 2-8 kHz
    hiss is within 6 dB of its loudest, the 70-400 Hz hum against that hiss (dB, mean). An "s" or
    "sz" was -18 to -31, a good "zs" -1 to 10, a start with no hiss (a vowel: the sibilant left
    out, "Szép" -> "ép") 13 and more."""
    import numpy as np

    hum, hiss = _bands(audio, sr, window_s)
    if hum is None:
        return 0.0
    top = hiss >= hiss.max() - 6
    return float(np.mean(hum[top] - hiss[top]))


def start_hiss_length(audio, sr: int) -> float:
    """From where the sound starts (hum or hiss within 25 dB of the loudest) to where the first
    hiss (its loudest in the first 150 ms) falls 12 dB: the length of a start "zs". voice2's
    stuttered "z-zsófi" was 160-270 ms, a good "zs" 70-150 ms. The whole window when it never
    falls."""
    import numpy as np

    hum, hiss = _bands(audio, sr, 0.45)
    if hum is None:
        return 0.0
    loud = np.maximum(hum, hiss)
    start = int(np.argmax(loud >= loud.max() - 25))
    peak = int(np.argmax(hiss[:15]))
    fallen = hiss[peak:] < hiss[peak] - 12
    end = peak + int(np.argmax(fallen)) if fallen.any() else len(hiss)
    return (end - start) * 0.01


ZS_VOICING = (-5.0, 12.0)  # voice2, 72 readings marked by ear: out of it 34 of 35 were wrong
ZS_MAX_S = 0.15  # voice2: of those within ZS_VOICING, longer ones were 14 of 20 stuttered ("z-zs")
HISS_VOICING_MAX = 0.0  # an "s" / "sz" start: above it the hiss is missing
S_MAX_S = (
    0.13  # voice1: a good "sz"/"s" start 80-100 ms, "S-szép" (the "s" of "nos" run into it) 150 ms
)


def sibilant_start_ok(audio, sr: int, text: str) -> bool:
    """Whether a text starting with "zs", "sz" or "s" starts with that sound after the cut: "zs"
    voiced ("Zsófi" was read "Sófi", or the filler's vowel was left), "s" / "sz" hissed (the "Sz" of
    "Szép" was left out, Whisper still heard "szép") - and a "zs" not too long ("z-zsófi" was
    stuttered), an "s" / "sz" not too long either (the "s" of "nos" ran into it: "S-szép"). Other
    starts are not checked."""
    if not right_start_sound(audio, sr, text):
        return False
    word = letters(first_word(text))
    if not word.startswith(("zs", "s")):
        return True
    longest = ZS_MAX_S if word.startswith("zs") else S_MAX_S
    return start_hiss_length(audio, sr) <= longest + 1e-6


def start_sound_miss(audio, sr: int, text: str) -> float:
    """How far (dB) the voicing of a "zs", "sz" or "s" start is from what that sound should have; 0
    when right, and for other starts. When no reading passes, the nearest one is kept: the limits
    were measured on voice2, and voice1's one right "Zsófi" (-7.5 dB) was just outside, the wrong
    ones ("Sófi") at -36 dB and under, yet a livelier "Sófi" was chosen."""
    word = letters(first_word(text))
    if word.startswith("zs"):
        low, high = ZS_VOICING
        voicing = float(start_voicing(audio, sr))
        return max(0.0, low - voicing, voicing - high)
    if word.startswith("s"):
        return max(0.0, float(start_voicing(audio, sr)) - HISS_VOICING_MAX)
    return 0.0


def right_start_sound(audio, sr: int, text: str) -> bool:
    """The voicing part of ``sibilant_start_ok`` alone: a too long "zs" passes too."""
    return start_sound_miss(audio, sr, text) == 0.0


def vowel_onset(audio, sr: int, window_s: float = 0.8) -> float:
    """Where the first vowel starts (20 ms before it), for a text that begins with a vowel: all
    that comes before is left of the filler. The 24 kHz voice made that leftover hiss loud enough
    to pass for speech ("A tűzoltók" started with a faint "s"). A vowel frame = loud (within
    30 dB of the loudest) and mostly sound under 1 kHz. 0 when no such frame is found."""
    import numpy as np

    frame = int(0.01 * sr)
    n_all = len(audio) // frame
    if n_all < 5:
        return 0.0
    frames = np.asarray(audio[: n_all * frame], dtype=np.float32).reshape(n_all, frame)
    level = 10 * np.log10((frames**2).mean(axis=1) + 1e-12)
    n = min(n_all, int(window_s / 0.01))
    spec = np.abs(np.fft.rfft(frames[:n] * np.hanning(frame), axis=1)) ** 2
    low = spec[:, np.fft.rfftfreq(frame, 1 / sr) < 1000].sum(axis=1) / (spec.sum(axis=1) + 1e-12)
    for i in range(n):
        if level[i] > level.max() - 30 and low[i] > 0.6:
            return max(0.0, (i - 2) * 0.01)
    return 0.0


def trailing_silence(audio, sr: int, keep_s: float = 0.05) -> float:
    """Seconds of near-silence at the end beyond ``keep_s``. F5 leaves some after the speech, and
    with the app's own pause after the sentence that made pauses of up to 1.6 s."""
    import numpy as np

    frame = int(0.01 * sr)
    n = len(audio) // frame
    if n < 5:
        return 0.0
    level = 10 * np.log10(
        (np.asarray(audio[: n * frame], dtype=np.float32).reshape(n, frame) ** 2).mean(axis=1)
        + 1e-12
    )
    loud = np.flatnonzero(level > level.max() - 45)
    if not loud.size:
        return 0.0
    end = (loud[-1] + 1) * frame / sr
    return max(0.0, len(audio) / sr - end - keep_s)


MAX_PAUSE_S = 0.6  # longest pause kept inside one reading


def shorten_pauses(audio, sr: int, longest_s: float = MAX_PAUSE_S):
    """``audio`` with every silence longer than ``longest_s`` shortened to it. F5 sometimes holds
    a long pause inside a reading (1.6 s after "Szar!" before the next sentence)."""
    import numpy as np

    audio = np.asarray(audio, dtype=np.float32)
    frame = int(0.01 * sr)
    n = len(audio) // frame
    if n < 5:
        return audio
    level = 10 * np.log10((audio[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12)
    quiet = level < level.max() - 45
    keep = int(longest_s / 0.01)
    parts, start, i = [], 0, 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        if j - i > keep and i > 0 and j < n:  # inside the speech: keep half each side
            half = keep // 2
            parts.append(audio[start * frame : (i + half) * frame])
            start = j - (keep - half)
        i = j
    parts.append(audio[start * frame :])
    return np.concatenate(parts)
