"""Text to speech with an F5-TTS voice, read by ``f5_worker`` in the F5 environment.

F5 needs PyTorch, which the app itself does not have, so the voice lives in a separate process
that stays loaded between readings. The text is split into sentences here, with the same pauses
as Piper (``piper_engine.split_with_pauses``); the process reads one sentence at a time.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from ttslts import paths
from ttslts.tts import f5_voices

log = logging.getLogger(__name__)


# F5 reads faster by giving the text less time, and then drops short unstressed words: at 1.2
# "mert" went missing (measured: 1 of 8 lost at 1.2, none at 1.1). Speed above this is made by
# shortening the pauses between sentences instead.
F5_MAX_SPEED = 1.1
F5_SENTENCE_EXTRA_S = 0.2  # added to the pause after a sentence


class F5Error(RuntimeError):
    pass


class F5Voice:
    """One loaded F5 voice in its own process. ``command`` is how to start the worker's Python."""

    def __init__(self, command: list[str], env: dict[str, str], files: dict[str, Path], gpu: bool):
        self.files = files
        self.filler = f5_voices.uses_filler(files)
        self.strict_start = f5_voices.strict_start(files)
        self.sibilant_filler = f5_voices.sibilant_filler(files)
        self.start_zs = f5_voices.start_zs(files)
        self.sample_rate = 24000
        self._lock = threading.Lock()
        self._tmp = Path(tempfile.mkdtemp(prefix="ttslts-f5-"))
        log_path = paths.config_dir() / "f5.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log_path, "w", encoding="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self._proc = subprocess.Popen(
            [*command, "-u", "-m", "ttslts.tts.f5_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            encoding="utf-8",
            creationflags=flags,
            env={
                **os.environ,
                "PYTHONIOENCODING": "utf-8",
                "HF_HOME": str(paths.models_dir() / "hf"),
                **env,
            },
        )
        reply = self._ask(
            op="load",
            model=str(files["model"]),
            vocab=str(files["vocab"]),
            ref_audio=str(files["ref_audio"]),
            ref_text=str(files["ref_text"]),
            device="cuda" if gpu else "cpu",
            whisper_dir=str(paths.models_dir() / "whisper"),
            filler=self.filler,
            strict_start=self.strict_start,
            sibilant_filler=self.sibilant_filler,
            start_zs=self.start_zs,
        )
        self.device = reply.get("device", "cpu")
        self.part_bytes = int(reply.get("part_bytes", 0))  # 0: the worker cuts long ones itself

    def _ask(self, **msg) -> dict:
        proc = self._proc
        if proc.poll() is not None:
            raise F5Error(f"The F5 voice process has stopped. Details: {self._log.name}")
        try:
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise F5Error(f"The F5 voice process has stopped. Details: {self._log.name}")
                try:
                    reply = json.loads(line)
                except ValueError:
                    continue
                if reply.get("type") == "error":
                    raise F5Error(f"F5 voice: {reply.get('message')}. Details: {self._log.name}")
                return reply
        except OSError as exc:
            raise F5Error(f"The F5 voice process does not answer: {exc}") from exc

    def say(
        self,
        sentence: str,
        speed: float = 1.0,
        seed: int = 0,
        nfe: int = 32,
        lead: str = "",
        tail: str = "",
    ) -> np.ndarray:
        """``lead`` / ``tail``: for a part of a long sentence, the neighbouring parts' words read
        with it and cut off again (``f5_text.part_context``)."""
        out = self._tmp / f"s{seed}.npy"
        with self._lock:
            reply = self._ask(
                op="say", text=sentence, speed=speed, seed=seed, nfe=nfe, out=str(out),
                lead=lead, tail=tail,
            )  # fmt: skip
        audio = np.load(reply["out"])
        out.unlink(missing_ok=True)
        self.sample_rate = int(reply["sr"])
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    def pieces(
        self,
        text: str,
        speed: float = 1.0,
        cancelled: Callable[[], bool] | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> Iterator[np.ndarray]:
        """The reading of ``text`` sentence by sentence, each with the pause before it, so
        playback can start with the first sentence while the next ones are being made.
        ``progress(n, total)`` is told before sentence n (from 1) is made."""
        from ttslts.tts.f5_text import (
            CONTEXT_BYTES,
            FILLER,
            PART_PAUSE_S,
            colon_as_stop,
            join_short,
            part_context,
            split_parts,
        )
        from ttslts.tts.hu_numbers import spell_numbers
        from ttslts.tts.hu_text import normalize_hungarian, spell_acronyms
        from ttslts.tts.piper_engine import LINE_PAUSE_S, split_with_pauses

        # numbers as words: F5 reads characters and saw almost no digits in training; this runs
        # before the sentence split, so "1848. március 15." is not cut at its full stops
        text = spell_numbers(spell_acronyms(normalize_hungarian(text)))  # "SNS": es-en-es
        text = colon_as_stop(text)  # F5 ran "mondott: holnap" together
        gain = None
        pause = None
        chunks = join_short(split_with_pauses(text), LINE_PAUSE_S)
        # F5's own silence at the end of a reading is trimmed (with it pauses ran to 1.6 s), so a
        # sentence end gets a little more than Piper's pause: without it the sentences ran together
        chunks = [(c, pause + F5_SENTENCE_EXTRA_S) for c, pause in chunks]
        f5_speed = min(speed, F5_MAX_SPEED)
        chunks = [(c, pause_after, "", "") for c, pause_after in chunks]
        if self.part_bytes:  # long sentences in parts, each played as soon as it is read
            limit = int(self.part_bytes * f5_speed) - len(FILLER.encode("utf-8")) * self.filler
            cut = []
            for sentence, pause_after, _, _ in chunks:
                parts = split_parts(sentence, limit)
                if len(parts) > 1:  # with room for the neighbours' words read with each part
                    parts = split_parts(sentence, int(self.part_bytes * f5_speed) - CONTEXT_BYTES)
                for k, part in enumerate(parts):
                    last = k == len(parts) - 1
                    cut.append(
                        (part, pause_after if last else PART_PAUSE_S, *part_context(parts, k))
                    )
            chunks = cut
        for n, (sentence, pause_after, lead, tail) in enumerate(chunks):
            if cancelled and cancelled():
                return
            if progress is not None:
                progress(n + 1, len(chunks))
            audio = self.say(sentence, f5_speed, seed=n, lead=lead, tail=tail)
            if not audio.size:
                continue
            peak = float(np.abs(audio).max())
            if gain is None:  # one loudness for the whole reading: set by its first sentence
                gain = 0.9 / peak if peak > 0 else 1.0
            audio = audio * gain
            peak = float(np.abs(audio).max())
            if peak > 0.98:  # a louder sentence later on is only kept from clipping
                audio = audio * (0.98 / peak)
            if pause is not None:
                gap = int(pause / max(speed, 0.1) * self.sample_rate)  # faster: shorter pauses
                audio = np.concatenate([np.zeros(gap, np.float32), audio])
            yield audio.astype(np.float32)
            pause = pause_after

    def synthesize(
        self,
        text: str,
        speed: float = 1.0,
        cancelled: Callable[[], bool] | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> tuple[np.ndarray, int]:
        parts = list(self.pieces(text, speed, cancelled, progress))
        if not parts:
            return np.zeros(0, dtype=np.float32), self.sample_rate
        return np.concatenate(parts), self.sample_rate

    def close(self) -> None:
        proc = self._proc
        if proc.poll() is None:
            try:
                proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
        self._log.close()
        for f in self._tmp.glob("*"):
            f.unlink(missing_ok=True)
        try:
            self._tmp.rmdir()
        except OSError:
            pass
