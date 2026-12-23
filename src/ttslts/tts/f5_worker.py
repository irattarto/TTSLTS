"""F5-TTS reader process: runs in the F5 environment (``f5_runtime``), driven by ``f5_engine``.

Protocol, one JSON object per line. In on stdin:

  {"op": "load", "model": ..., "vocab": ..., "ref_audio": ..., "ref_text": ..., "device": "cuda",
   "whisper_dir": ..., "filler": true}
  {"op": "say", "text": "one sentence", "speed": 1.0, "seed": 3, "out": "x.npy"}

out on stdout: {"type": "loaded", "device": ...}, {"type": "said", "out": ..., "sr": 24000,
"ok": true} or {"type": "error", "message": ...}. Everything else the libraries print goes to
stderr, so stdout stays clean.
"""

from __future__ import annotations

import json
import sys
import time
import traceback

TRIES = 2  # readings per sentence when the melody comes out flat
# ... and when the start comes out wrong: with two, both readings of 3 of 18 sentences in one text
# started wrong, and the one kept still had "anos" or the "s" of the filler in front
WRONG_START_TRIES = 4
SIBILANT_TRIES = 4  # strict start, "zs" / "sz" / "s" start: half of voice2's "Zsófi" came out wrong
WHISPER_S = 3.0  # only the start is transcribed: enough to find the first two words


def main() -> None:
    out = sys.stdout
    sys.stdout = sys.stderr  # library prints must not mix into the protocol

    def send(**msg):
        out.write(json.dumps(msg) + "\n")
        out.flush()

    reader = None
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        try:
            if msg.get("op") == "load":
                reader = Reader(msg)
                # how much text F5 reads in one go at speed 1 (its own rule), so the app can cut
                # long sentences into parts that each come back as soon as they are read
                limit = int(reader.ref_bytes / reader.ref_seconds * (22 - reader.ref_seconds))
                send(type="loaded", device=reader.device, part_bytes=limit)
            elif msg.get("op") == "say":
                if reader is None:
                    raise RuntimeError("no voice loaded")
                send(type="said", **reader.say(msg))
            elif msg.get("op") == "quit":
                return
        except Exception as exc:  # reported to the app, which shows it
            traceback.print_exc()
            send(type="error", message=f"{type(exc).__name__}: {exc}")


def cuda_runs(torch) -> bool:
    """Whether PyTorch can really compute on the card: a build made before the card's
    generation reports CUDA as available and fails at the first step ("no kernel image")."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool((torch.ones(1, device="cuda") + 1).item() == 2)
    except RuntimeError as e:  # torch.AcceleratorError is a RuntimeError
        print(f"CUDA does not run here: {e}".splitlines()[0], file=sys.stderr)
        return False


class Reader:
    def __init__(self, msg: dict):
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio

        def load(fp, *a, **kw):  # without torchcodec's FFmpeg DLLs, which are not there
            data, sr = sf.read(str(fp), dtype="float32")
            return torch.from_numpy(data[np.newaxis, :] if data.ndim == 1 else data.T), sr

        torchaudio.load = load
        from f5_tts.api import F5TTS

        from ttslts.tts.f5_text import reference_text

        self.np, self.sf, self.torch, self.torchaudio = np, sf, torch, torchaudio
        self.device = msg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda" and not cuda_runs(torch):
            self.device = "cpu"
        self.vocab = set(open(msg["vocab"], encoding="utf-8").read().split("\n"))
        self.model = F5TTS(
            model="F5TTS_v1_Base", ckpt_file=msg["model"], vocab_file=msg["vocab"],
            device=self.device, use_ema=True,
        )  # fmt: skip
        self.ref_audio = msg["ref_audio"]
        info = sf.info(self.ref_audio)
        self.ref_seconds = info.frames / info.samplerate
        ref = open(msg["ref_text"], encoding="utf-8").read()
        self.ref_text = reference_text(ref, self.vocab)
        self.ref_bytes = len(self.ref_text.encode("utf-8"))
        self.whisper_dir = msg.get("whisper_dir")
        self.filler = msg.get("filler", True) is not False  # f5_voices.uses_filler
        self.strict_start = msg.get("strict_start") is True  # f5_voices.strict_start
        self.sibilant_filler = msg.get("sibilant_filler") or ""  # f5_voices.sibilant_filler
        self.start_zs = msg.get("start_zs") or ""  # f5_voices.start_zs
        self._asr = None

    def asr(self):
        """Whisper small, on the graphics card when F5 is (0.5 s per start check instead of 5-9
        on the CPU). It uses the CUDA libraries that come with PyTorch."""
        if self._asr is None:
            import os

            from faster_whisper import WhisperModel

            if self.device == "cuda":
                try:
                    os.add_dll_directory(os.path.join(os.path.dirname(self.torch.__file__), "lib"))
                    self._asr = WhisperModel(
                        "small", device="cuda", compute_type="float16",
                        download_root=self.whisper_dir,
                    )  # fmt: skip
                except (OSError, RuntimeError, ValueError) as exc:
                    print(f"Whisper on the GPU failed ({exc}); using the CPU", file=sys.stderr)
            if self._asr is None:
                self._asr = WhisperModel(
                    "small", device="cpu", compute_type="int8", download_root=self.whisper_dir
                )
        return self._asr

    def words(self, wav, sr, whole: bool = False) -> list[tuple[str, float, float]]:
        x = self.torch.from_numpy(wav if whole else wav[: int(WHISPER_S * sr)])
        x16 = self.torchaudio.functional.resample(x, sr, 16000).numpy()
        segments, _ = self.asr().transcribe(
            x16, language="hu", word_timestamps=True, condition_on_previous_text=False
        )
        return [(w.word, w.start, w.end) for s in segments for w in (s.words or [])]

    def say(self, msg: dict) -> dict:
        from ttslts.tts.f5_text import (
            CONTEXT_BYTES,
            FILLER,
            PART_PAUSE_S,
            part_context,
            prepare_text,
            split_parts,
        )

        np = self.np
        text = prepare_text(msg["text"], self.vocab)
        speed = float(msg.get("speed", 1.0))
        # what F5 would read in one go (its own rule), less the filler: a longer sentence is cut
        # into parts here, so that every part gets the filler (F5's own parts each started with
        # a stray sound: "Igrandiózus")
        limit = int(self.ref_bytes / self.ref_seconds * (22 - self.ref_seconds) * speed)
        parts = split_parts(text, limit - len(FILLER.encode("utf-8")) * self.filler)
        if len(parts) > 1:  # cut here: again with room for the neighbours' words
            parts = split_parts(text, limit - CONTEXT_BYTES)
        seed = int(msg.get("seed", 0))
        results = []
        for k, part in enumerate(parts):
            context = msg  # one part: the engine's own lead and tail, if it cut the sentence
            if len(parts) > 1:
                lead, tail = part_context(parts, k)
                context = {**msg, "lead": lead, "tail": tail}
            results.append(self.read_part(part, seed + 100 * k, speed, context))
        sr = results[0][3]
        gap = np.zeros(int(PART_PAUSE_S * sr), dtype=np.float32)
        wav = np.concatenate([x for r in results for x in (gap, r[2])][1:])
        ok = all(r[0] for r in results)
        melody = float(np.mean([r[1] for r in results]))
        np.save(msg["out"], wav)  # float32 samples; the app has numpy but not soundfile
        return {"out": msg["out"], "sr": int(sr), "ok": bool(ok), "melody": melody}

    def read_part(self, text: str, seed: int, speed: float, msg: dict):
        """One reading of ``text`` (short enough for F5 in one go): filler, cut, checks and a
        second try when the start is wrong or the melody flat. Returns (ok, melody, wav, sr)."""
        from f5_tts.infer.utils_infer import infer_process
        from f5_tts.model.utils import seed_everything

        from ttslts.tts.f5_text import (
            FILLER,
            FILLER_MAX_S,
            NO_FILLER_CHARS,
            SHORT_MIN_S,
            VOICED_START,
            filler_cut,
            filler_joined,
            first_word,
            heard_enough,
            held_vowel_onset,
            hiss_before_h,
            hiss_before_voiced,
            is_lively,
            keep_enough,
            leading_silence,
            letters,
            loud_scrap_end,
            melody_range,
            pause_cut,
            quiet_before,
            short_filler_cut,
            shorten_pauses,
            sibilant_start_ok,
            soft_start,
            start_hiss_length,
            start_sound_miss,
            start_voicing,
            starts_with_sibilant,
            starts_with_text,
            starts_with_vowel,
            tail_cut,
            trailing_silence,
            trim_leftover,
            vowel_onset,
        )

        np = self.np
        readings = []
        # a word or two alone (Pronunciations > Listen): F5 gets more time for it (its own ~0.9 s
        # gave a stray vowel and a scrap, or noise), and the filler is cut where Whisper hears the
        # next word after "nos", or at the comma's pause: the word itself is not looked for, as
        # Whisper hears a lone spelled-out word as anything ("écsbí ó" -> "HBU")
        short = len(text) < NO_FILLER_CHARS
        respelled = bool(self.start_zs) and text[:2] == "zs"
        said = text  # what the model is given; ``text`` stays for the checks
        if respelled:  # voice2: "Sófi" at the start, "zzs" helps
            said = self.start_zs + text[2:]
        filler = FILLER if self.filler else ""
        if filler and self.sibilant_filler and starts_with_sibilant(text) and not respelled:
            filler = self.sibilant_filler  # voice2: "no, " - the "s" of "nos" ran into "sz"
        # a "zzs" start keeps "nos, ": "no, zzsuzsa" was heard as one word ("Hánozózsa") in 2 of
        # 4 readings and cut too early ("ano zsuzsa"); "nos, zzsuzsa" came apart in all 4
        # a part of a long sentence: the end of the part before it is read in front instead of
        # the filler ("végigment, az úton": the part goes on mid-sentence, not afresh), and the
        # start of the next one after it, cut off again (the part does not end like a sentence)
        lead, tail = str(msg.get("lead", "")).strip(), str(msg.get("tail", "")).strip()
        limit = self.ref_bytes / self.ref_seconds * (22 - self.ref_seconds) * speed
        if short or not self.filler:
            lead = tail = ""
        if tail and len(f"{filler}{said} {tail}".encode()) > limit:
            tail = ""  # F5 would cut the text in two itself
        if lead and len(f"{lead} {said} {tail}".encode()) > limit:
            lead = ""
        if lead:
            filler = lead + " "
        if tail:
            said = f"{said} {tail}"
        fix_duration = None
        if short:
            per_byte = self.ref_seconds / self.ref_bytes / max(speed, 0.1)
            natural = per_byte * len((filler + text).encode("utf-8"))
            least = per_byte * len(filler.encode("utf-8")) + SHORT_MIN_S
            fix_duration = self.ref_seconds + max(natural, least)
        # a voice without the filler: its start is still checked by listening, and read again
        # when a stray sound comes before the first word
        check_start = not self.filler and not short
        first = letters(first_word(text))
        measured = bool(self.strict_start and filler) and first.startswith(("zs", "s"))
        tries = max(SIBILANT_TRIES, WRONG_START_TRIES) if measured else WRONG_START_TRIES
        for attempt in range(tries):
            t0 = time.perf_counter()
            seed_everything(seed + 1000 * attempt)
            wav, sr, _ = infer_process(
                self.ref_audio, self.ref_text, filler + said, self.model.ema_model,
                self.model.vocoder, self.model.mel_spec_type, show_info=lambda *a: None,
                speed=speed, nfe_step=int(msg.get("nfe", 32)),
                device=self.device, fix_duration=fix_duration,
            )  # fmt: skip
            wav = np.asarray(wav, dtype=np.float32)
            t1 = time.perf_counter()
            tail_ok = True
            if tail:  # cut the next part's word off the end
                end, tail_ok = tail_cut(self.words(wav, sr, whole=True), tail, wav, sr)
                if end is None:  # not heard: by the voice's pace
                    per_byte = self.ref_seconds / self.ref_bytes / max(speed, 0.1)
                    loud = len(wav) / sr - trailing_silence(wav, sr, keep_s=0.0)
                    end = max(0.0, loud - per_byte * len(f" {tail}".encode()))
                wav = wav[: int(end * sr)].copy()
            if filler and short:
                words = self.words(wav, sr)
                print(
                    "heard: " + " ".join(f"{w}@{s:.2f}" for w, s, _ in words[:5]), file=sys.stderr
                )
                onset = leading_silence(wav, sr)
                # the text's own first word, when Whisper hears it ("valaki": "nos" was heard as
                # "most", and the pause after "valaki" was taken for the comma's); else the word
                # after "nos" (a spelled-out "écsbí ó" is heard as anything), else the pause
                cut, found = filler_cut(words, text)
                # "Anosvinetú" heard as one word: the share guessed inside it cut too early ("Ano"
                # stayed); read again instead, as before
                by_word = found and cut <= onset + FILLER_MAX_S and not filler_joined(words, filler)
                if not by_word:
                    cut = short_filler_cut(words, onset)
                if cut is None and not filler_joined(words, filler):
                    cut = pause_cut(wav, sr)
                if cut is not None and keep_enough(cut, len(wav) / sr, text) != cut:
                    cut = None  # it would take most of the text away: a pause inside a word
                ok = cut is not None  # else read again
                if ok and by_word and soft_start(text):  # 30 ms into "hol" took the "h"
                    cut = quiet_before(wav, sr, cut)
                if cut is None:  # where "nos, " should end by the voice's own pace
                    per_byte = self.ref_seconds / self.ref_bytes / max(speed, 0.1)
                    cut = keep_enough(
                        onset + per_byte * len(filler.encode("utf-8")), len(wav) / sr, text
                    )
            elif filler:
                words = self.words(wav, sr)
                print(
                    "heard: " + " ".join(f"{w}@{s:.2f}" for w, s, _ in words[:5]), file=sys.stderr
                )
                # a lead word is heard as up to three ("hálgat ózott,") and followed by the comma's
                # pause, longer than the filler's (voice1: "mert" 2.4 s in, after "hallgatózott,")
                cut, ok = filler_cut(words, text, look=5 if lead else 3)
                # the filler is said within about a second of the speech starting: a later cut
                # means Whisper matched the wrong word (it once took "itt rendezték meg" away)
                latest = leading_silence(wav, sr) + FILLER_MAX_S
                if lead:
                    per_byte = self.ref_seconds / self.ref_bytes / max(speed, 0.1)
                    latest += 2 * per_byte * len(lead.encode("utf-8"))
                if cut > latest:
                    cut, ok = latest, False
                safe = keep_enough(cut, len(wav) / sr, text)  # never the text itself cut away
                ok = bool(ok and safe == cut)
                cut = safe
                # a soft "h" or a short vowel: cut in the pause before it (Whisper put "igen" 60 ms
                # after its "i", and the cut 30 ms into it left "gen")
                if ok and soft_start(text):
                    cut = quiet_before(wav, sr, cut)
            else:
                cut, ok = leading_silence(wav, sr), True
            ok = ok and tail_ok
            check = time.perf_counter() - t1
            wav = wav[int(cut * sr) :].copy()
            if filler:  # what is left of "nos" before the first word (heard as an "s")
                wav = wav[int(trim_leftover(wav, sr, text=text) * sr) :].copy()
                if starts_with_vowel(text):  # all before the first vowel is filler leftover
                    wav = wav[int(vowel_onset(wav, sr) * sr) :].copy()
                if self.strict_start:  # a loud "s" or breath of the filler still in front
                    vowel = starts_with_vowel(text)
                    more = held_vowel_onset(wav, sr, text) if vowel else loud_scrap_end(wav, sr)
                    wav = wav[int(more * sr) :].copy()
                    if first[:1] in VOICED_START:  # "sReggel": no pause
                        wav = wav[int(hiss_before_voiced(wav, sr) * sr) :].copy()
                    elif first[:1] == "h":  # "s" + "hol" heard "Csolvan": the "h" is kept
                        wav = wav[int(hiss_before_h(wav, sr) * sr) :].copy()
            if (filler and ok and not short) or check_start:  # listen to the new start
                after = self.words(wav, sr)
                ok = starts_with_text(after, text)
                if not ok:
                    print("after the cut: " + " ".join(w for w, _, _ in after[:3]), file=sys.stderr)
            elif filler and ok and short:  # nothing of the word cut away with the filler
                pad = np.zeros(sr // 4, dtype=np.float32)
                after = self.words(np.concatenate([pad, wav, pad]), sr)
                ok = heard_enough(after, text)
                if not ok:
                    print("after the cut: " + " ".join(w for w, _, _ in after[:3]), file=sys.stderr)
            # with the filler: fade in over the 50 ms kept before the word, so a faint "s" left
            # there goes quiet while the word's soft start ("m", "j") at its end stays
            soft = filler and not starts_with_vowel(text)  # a vowel start is cut close: short fade
            fade = min(len(wav), int((0.05 if soft else 0.01) * sr))
            wav[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            # Whisper hears "Sófi" as "Zsófi" and "ép" as "szép": the start sound is measured (as
            # it will be heard, faded in)
            if filler and ok and self.strict_start and not sibilant_start_ok(wav, sr, text):
                ok = False
                print(
                    f"start sound: voicing {start_voicing(wav, sr):.1f} dB, "
                    f"hiss {start_hiss_length(wav, sr) * 1000:.0f} ms",
                    file=sys.stderr,
                )
            wav = wav[: len(wav) - int(trailing_silence(wav, sr) * sr)]  # pauses: the app's own
            wav = shorten_pauses(wav, sr)
            melody = melody_range(wav, sr)
            verdict = "ok" if ok else "WRONG"
            print(
                f"read {len(wav) / sr:.1f} s in {t1 - t0:.1f} s, start check {check:.1f} s, "
                f"cut at {cut:.2f} s, start {verdict}, melody {melody:.1f} st (try {attempt + 1})",
                file=sys.stderr,
            )
            near = -start_sound_miss(wav, sr, text) if measured else 0.0
            readings.append((ok, near, melody, wav))
            good = any(r[0] for r in readings)
            if (ok and is_lively(melody, text)) or (good and attempt + 1 >= TRIES):
                break  # the tries over TRIES are for a wrong start (or start sound) only
        # a good start, then the start sound nearest to the right one, then melody
        ok, _near, melody, wav = max(readings, key=lambda r: r[:3])
        return ok, melody, wav, sr


if __name__ == "__main__":
    main()
