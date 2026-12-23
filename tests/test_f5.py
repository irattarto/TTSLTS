import sys

import numpy as np
import pytest

from ttslts.controller import Controller
from ttslts.settings import Settings
from ttslts.tts import f5_runtime, f5_text, f5_voices
from ttslts.tts.f5_engine import F5Error, F5Voice

VOCAB = set(" !',-.:;?\"abcdefghijklmnopqrstuvwxyzáéíóöőúüű0123456789") | {"–", "„", "…"}


def test_text_is_lowercased_and_kept_to_the_vocabulary():
    # capitals are not in the Hungarian vocabulary: they would be read as spaces ("tésőbb")
    assert f5_text.prepare_text("Később  a „Duna” (partján)", VOCAB) == "később a duna, partján,"
    assert f5_text.prepare_text("Ő ÜGETETT ★", VOCAB) == "ő ügetett"


def test_reference_text_ends_in_a_full_stop_and_a_space():
    assert f5_text.reference_text("Jól látták", VOCAB) == "jól látták. "
    assert f5_text.reference_text("Jól látták?", VOCAB) == "jól látták? "


def test_filler_is_cut_just_before_the_first_word():
    words = [(" Nos,", 0.0, 0.42), (" Reggelente", 0.55, 1.1), (" a", 1.1, 1.2)]
    cut, ok = f5_text.filler_cut(words, "reggelente")
    assert ok and cut == pytest.approx(0.58)


def test_a_stray_sound_heard_as_a_word_is_cut_too():
    words = [(" U", 0.0, 0.2), (" nos,", 0.2, 0.6), (" madarak", 0.7, 1.2)]
    cut, ok = f5_text.filler_cut(words, "madarak")
    assert ok and cut == pytest.approx(0.73)


def test_filler_and_first_word_heard_as_one():
    cut, ok = f5_text.filler_cut([(" Nosvinetu", 0.2, 1.2), (" és", 1.3, 1.4)], "winnetou")
    assert ok and 0.2 < cut < 0.7  # inside the merged word, where "vinetu" starts


def test_doktor_heard_as_dr_is_the_first_word():
    # Whisper writes "Dr." for a spoken "doktor": no reading of "Doktor Jani Krisztina" passed
    words = [(" Anos", 0.0, 0.5), (" Dr.", 0.64, 1.1), (" Janikristina", 1.24, 2.0)]
    cut, ok = f5_text.filler_cut(words, "doktor jani krisztina, kardiológus.")
    assert ok and cut == pytest.approx(0.67)
    assert f5_text.starts_with_text([(" Dr.", 0.0, 0.4), (" Jani", 0.5, 0.9)], "doktor jani")


def test_filler_heard_like_the_first_word_is_not_taken_for_it():
    # "Anos" has 4 of the 6 letters of "azonos": the cut at its start kept "anos azonos nevű"
    words = [(" Anos", 0.0, 0.5), (" azonos", 0.84, 1.2), (" nevű,", 1.24, 1.6)]
    cut, ok = f5_text.filler_cut(words, "azonos nevű, de más személyek.")
    assert ok and cut == pytest.approx(0.87)
    assert not f5_text.starts_with_text(words, "azonos nevű")  # the filler still in front
    assert f5_text.starts_with_text(words[1:], "azonos nevű")
    # a first word heard a little off, with nothing closer after it, still counts
    cut, ok = f5_text.filler_cut([(" Nos,", 0.0, 0.4), (" Jani", 0.68, 1.0)], "jáni krisztina")
    assert ok and cut == pytest.approx(0.71)


def test_a_start_that_matches_nothing_is_reported():
    cut, ok = f5_text.filler_cut([(" Nos,", 0.0, 0.4), (" valami", 0.6, 1.0)], "reggelente")
    assert not ok and cut == pytest.approx(0.5)
    assert f5_text.filler_cut([], "x") == (0.0, False)


def make_voice_folder(tmp_path, name="voice1-f5", text="Jól látták."):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "voice1-f5-update12300.safetensors").write_bytes(b"weights")
    (folder / "vocab.txt").write_text("\n".join(sorted(VOCAB)), encoding="utf-8")
    (folder / "reference.wav").write_bytes(b"RIFF")
    (folder / "reference.txt").write_text(text, encoding="utf-8")
    return folder / "voice1-f5-update12300.safetensors"


def test_adding_an_f5_voice(tmp_path):
    base = tmp_path / "models"
    voice_id = f5_voices.add_voice(make_voice_folder(tmp_path), base)
    assert voice_id == "f5:voice1"  # named after its folder
    assert f5_voices.installed_voices(base) == ["f5:voice1"]
    files = f5_voices.voice_files(voice_id, base)
    assert files["model"].read_bytes() == b"weights"
    assert files["ref_text"].read_text(encoding="utf-8") == "Jól látták."
    assert f5_voices.display_name(voice_id) == "voice1 (own F5 voice)"
    assert f5_voices.is_f5(voice_id) and not f5_voices.is_f5("hu_HU-imre-medium")
    assert f5_voices.uses_filler(files)  # no voice.json: the filler as before


def test_a_voice_can_go_without_the_filler(tmp_path):
    model = make_voice_folder(tmp_path)
    (model.parent / "voice.json").write_text('{"filler": false}', encoding="utf-8")
    base = tmp_path / "models"
    files = f5_voices.voice_files(f5_voices.add_voice(model, base), base)
    assert not f5_voices.uses_filler(files)  # copied along with the voice
    files["options"].write_text("not json", encoding="utf-8")
    assert f5_voices.uses_filler(files)


def test_an_f5_voice_needs_its_sample_and_text(tmp_path):
    model = make_voice_folder(tmp_path)
    (model.parent / "reference.wav").unlink()
    with pytest.raises(f5_voices.NotAnF5Voice, match="reference.wav"):
        f5_voices.add_voice(model, tmp_path / "models")
    with pytest.raises(f5_voices.NotAnF5Voice):
        f5_voices.add_voice(tmp_path / "x.onnx", tmp_path / "models")
    empty = make_voice_folder(tmp_path, "other", text="  ")
    with pytest.raises(f5_voices.NotAnF5Voice, match="empty"):
        f5_voices.add_voice(empty, tmp_path / "models")


FAKE_WORKER = """
import json, sys
import numpy as np
for line in sys.stdin:
    msg = json.loads(line)
    if msg["op"] == "load":
        print(json.dumps({"type": "loaded", "device": msg["device"]}), flush=True)
    elif msg["op"] == "say":
        if "rossz" in msg["text"]:
            print(json.dumps({"type": "error", "message": "broken"}), flush=True)
            continue
        np.save(msg["out"], np.full(100, 0.5, dtype=np.float32))
        print(json.dumps({"type": "said", "out": msg["out"], "sr": 1000, "ok": True}), flush=True)
    elif msg["op"] == "quit":
        break
"""


@pytest.fixture
def fake_voice(tmp_path):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER)
    files = {k: tmp_path / k for k in ("model", "vocab", "ref_audio", "ref_text")}
    voice = F5Voice([sys.executable, str(script)], {}, files, gpu=False)
    yield voice
    voice.close()


def test_sentences_are_read_one_by_one_with_pauses(fake_voice):
    audio, sr = fake_voice.synthesize(
        "Az első mondat elég hosszú ahhoz, hogy maga menjen. "
        "A második mondat is elég hosszú, ez is külön megy!"
    )
    assert sr == 1000 and fake_voice.device == "cpu"
    pause = int((0.25 + 0.2) * sr)  # after a full stop: Piper's pause and a little more
    assert len(audio) == 100 + pause + 100
    assert np.abs(audio).max() == pytest.approx(0.9)


def test_stop_ends_the_reading_between_sentences(fake_voice):
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 1

    long = "Ez a mondat elég hosszú ahhoz, hogy külön olvassa fel."
    audio, _ = fake_voice.synthesize(f"{long} {long} {long}", cancelled=cancelled)
    assert len(audio) == 100


def test_a_failed_sentence_is_reported(fake_voice):
    with pytest.raises(F5Error, match="broken"):
        fake_voice.synthesize("Ez rossz mondat.")
    audio, _ = fake_voice.synthesize("De ez jó.")  # the process is still usable
    assert len(audio) == 100


def test_controller_reads_with_the_f5_voice(monkeypatch):
    controller = Controller(Settings(piper_voice="f5:voice1"), save=lambda s: None)
    got = []

    class Voice:
        def synthesize(self, text, speed, cancelled, progress=None):
            got.append((text, speed))
            return np.ones(10, dtype=np.float32), 24000

    monkeypatch.setattr(controller, "f5", lambda: Voice())
    audio, sr = controller.render_tts("Szia")
    assert sr == 24000 and got == [("Szia", 1.0)]


def test_f5_voice_needs_its_environment(monkeypatch):
    monkeypatch.setattr(f5_runtime, "is_installed", lambda base=None: False)
    controller = Controller(Settings(piper_voice="f5:voice1"), save=lambda s: None)
    with pytest.raises(ValueError, match="F5 environment"):
        controller.f5()


def test_starting_the_voice_changer_ends_the_f5_process():
    controller = Controller(Settings(), save=lambda s: None)
    closed = []
    controller._f5 = type("V", (), {"close": lambda self: closed.append(True)})()
    controller._f5_key = ("f5:x", True)
    controller._release_tts_models()
    assert closed and controller._f5 is None


def test_f5_environment_is_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert not f5_runtime.is_installed(tmp_path / "none")
    assert f5_runtime.root().name == "runtime-f5"
    assert "GB" in f5_runtime.consent_text()


def test_piper_settings_are_off_for_an_f5_voice(qt_application, tmp_path, monkeypatch):
    from ttslts.ui.main_window import MainWindow

    controller = Controller(Settings(), save=lambda s: None)
    w = MainWindow(controller, tray_available=False)
    try:
        assert w.variation_spin.isEnabled()
        w.settings.piper_voice = "f5:voice1"
        w._apply_voice_kind()
        assert not w.variation_spin.isEnabled() and not w.rhythm_spin.isEnabled()
    finally:
        w._quitting = True
        w.close()
        w.deleteLater()


def test_a_number_heard_as_digits_still_matches():
    words = [(" Nos,", 0.0, 0.4), (" 1848", 0.5, 1.6), (" március", 1.6, 2.0)]
    cut, ok = f5_text.filler_cut(words, "ezernyolcszáznegyvennyolc március")
    assert ok and cut == pytest.approx(0.53)


def test_a_short_first_word_needs_the_next_one_too():
    # "a huszonegyedik": the first "a" Whisper hears is not the text's, the later one is
    words = [(" Ánosz", 0.0, 0.5), (" a", 0.5, 0.6), (" kert", 0.6, 1.0), (" a", 1.0, 1.1)]
    cut, ok = f5_text.filler_cut(words, "a huszonegyedik században")
    assert not ok and cut < 0.6  # no false match far into the reading
    words = [(" Nos,", 0.0, 0.4), (" a", 0.5, 0.6), (" huszonegyedik", 0.6, 1.4)]
    cut, ok = f5_text.filler_cut(words, "a huszonegyedik században")
    assert ok and cut == pytest.approx(0.53)


class FakeSd:
    class CallbackStop(Exception):
        pass

    class OutputStream:
        def __init__(self, callback, finished_callback, **kw):
            self.callback, self.finished = callback, finished_callback

        def start(self):
            pass

        def abort(self):
            pass

        def close(self):
            pass

    def stop(self):
        pass


def test_speech_stream_plays_pieces_without_gaps(monkeypatch):
    from ttslts.audio import devices

    monkeypatch.setattr(devices, "_sd", lambda: FakeSd())
    stream = devices.SpeechStream(1000, None)
    stream.add(np.ones(3, dtype=np.float32))
    stream.add(np.full(4, 2.0, dtype=np.float32))
    out = np.zeros((5, 1), dtype=np.float32)
    stream._fill(out, 5, None, None)
    assert out[:, 0].tolist() == [1, 1, 1, 2, 2]  # across the join
    stream._fill(out, 5, None, None)  # the next piece is not made yet: silence, no end
    assert out[:, 0].tolist() == [2, 2, 0, 0, 0]
    stream.finish()  # adds the end silence, then the stream stops
    played = []
    with pytest.raises(FakeSd.CallbackStop):
        for _ in range(100):
            stream._fill(out, 5, None, None)
            played += out[:, 0].tolist()
    assert len(played) >= int(devices.END_SILENCE_S * 1000) - 5 and not any(played)
    stream.stop()


def test_f5_speech_starts_with_the_first_sentence(monkeypatch):
    import threading

    from PySide6.QtCore import Qt

    from ttslts.audio import devices

    controller = Controller(Settings(piper_voice="f5:voice1"), save=lambda s: None)
    played, made = [], []

    class Voice:
        sample_rate = 24000

        def pieces(self, text, speed, cancelled, progress=None):
            for n in range(3):
                made.append(n)
                yield np.full(7 * 24000, n, dtype=np.float32)  # 7 s: more than the start buffer

    class Stream:
        def __init__(self, sr, device):
            played.append(("open", sr, len(made)))  # opened after the first sentence only

        def add(self, audio):
            played.append(("add", int(audio[0])))

        def finish(self):
            played.append(("finish",))

    monkeypatch.setattr(controller, "f5", lambda: Voice())
    monkeypatch.setattr(devices, "SpeechStream", Stream)
    monkeypatch.setattr(devices, "resolve", lambda *a: None)
    done = threading.Event()
    controller.ttsBusy.connect(
        lambda busy: None if busy else done.set(), Qt.ConnectionType.DirectConnection
    )
    controller.speak("Egy. Kettő. Három.")
    assert done.wait(5)
    assert played == [("open", 24000, 1), ("add", 0), ("add", 1), ("add", 2), ("finish",)]


def test_melody_range_tells_flat_from_lively():
    sr = 16000
    t = np.arange(2 * sr) / sr
    flat = np.sin(2 * np.pi * 110 * t).astype(np.float32)
    glide = np.sin(2 * np.pi * np.cumsum(np.geomspace(80, 160, len(t))) / sr).astype(np.float32)
    assert f5_text.melody_range(flat, sr) < 1
    assert 8 < f5_text.melody_range(glide, sr) < 12  # an octave, 10th to 90th percentile
    assert not f5_text.is_lively(3.0, "egy hosszabb mondat, amely laposra sikerült")
    assert f5_text.is_lively(3.0, "Igen.")  # a few words are flat anyway


def test_words_whisper_joins_differently_still_match():
    words = [(" Nos,", 0.0, 0.4), (" Anap", 0.5, 0.9), (" lassan", 0.9, 1.3)]
    cut, ok = f5_text.filler_cut(words, "a nap lassan lebukott")
    assert ok and cut == pytest.approx(0.53)
    words = [(" Nos,", 0.0, 0.4), (" Oldsetter", 0.5, 1.0), (" hend", 1.0, 1.3)]
    cut, ok = f5_text.filler_cut(words, "old shatterhand a tűz mellett")
    assert ok and cut == pytest.approx(0.53)


def test_an_own_f5_voice_is_chosen_when_none_is(qt_application, isolated_home, tmp_path):
    from ttslts.tts import piper_download
    from ttslts.ui.main_window import MainWindow

    f5_voices.add_voice(make_voice_folder(tmp_path))  # into the test's app folder
    piper = piper_download.voice_paths("hu_HU-imre-medium")
    piper[0].parent.mkdir(parents=True, exist_ok=True)
    for p in piper:
        p.write_text("{}")
    for saved, chosen in (("", "f5:voice1"), ("hu_HU-imre-medium", "hu_HU-imre-medium")):
        w = MainWindow(Controller(Settings(piper_voice=saved), save=lambda s: None), False)
        try:
            assert w.settings.piper_voice == chosen  # a choice already made stays
        finally:
            w._quitting = True
            w.close()
            w.deleteLater()


def test_short_sentences_are_read_with_the_next_one():
    sentences = [
        ("„Milyen az ellenzéki lét?", 0.35),
        ("Szar!", 0.35),
        ("De nem azért, mert ellenzéki, hanem mert a szakadék felé robog.", 0.25),
    ]
    joined = f5_text.join_short(sentences, 0.4)
    # only the very short one goes with the next: the question keeps its own pause
    assert joined == [sentences[0], (f"{sentences[1][0]} {sentences[2][0]}", 0.25)]
    # never over a line break, and a short last one goes with the one before
    two = [("Ez egy elég hosszú mondat, amely maga megy.", 0.25), ("Igen.", 0.25)]
    assert f5_text.join_short(two, 0.4) == [(f"{two[0][0]} Igen.", 0.25)]
    assert f5_text.join_short([("Cím", 0.7), ("Szöveg.", 0.25)], 0.4) == [
        ("Cím", 0.7),
        ("Szöveg.", 0.25),
    ]


def test_the_cut_never_takes_the_text_away():
    # "Szar!": Whisper put the cut after the whole word; at least half of it must be left
    assert f5_text.keep_enough(0.62, 0.65, "szar!") == pytest.approx(0.65 - 0.5 * 5 * 0.065)
    assert f5_text.keep_enough(0.8, 6.0, "a nap lassan lebukott") == 0.8


def test_short_f5_speech_plays_when_all_is_made(monkeypatch):
    import threading

    from PySide6.QtCore import Qt

    from ttslts.audio import devices

    controller = Controller(Settings(piper_voice="f5:voice1"), save=lambda s: None)
    played = []

    class Voice:
        sample_rate = 24000

        def pieces(self, text, speed, cancelled, progress=None):
            yield np.ones(24000, dtype=np.float32)  # 1 s: under the start buffer

    class Stream:
        def __init__(self, sr, device):
            played.append("open")

        def add(self, audio):
            played.append(len(audio))

        def finish(self):
            played.append("finish")

    monkeypatch.setattr(controller, "f5", lambda: Voice())
    monkeypatch.setattr(devices, "SpeechStream", Stream)
    monkeypatch.setattr(devices, "resolve", lambda *a: None)
    done = threading.Event()
    controller.ttsBusy.connect(
        lambda busy: None if busy else done.set(), Qt.ConnectionType.DirectConnection
    )
    controller.speak("Igen.")
    assert done.wait(5)
    assert played == ["open", 24000, "finish"]


def test_leading_silence_before_a_word():
    sr = 1000
    audio = np.concatenate([np.zeros(300), np.ones(200)]).astype(np.float32)
    assert f5_text.leading_silence(audio, sr) == pytest.approx(0.25)
    assert f5_text.leading_silence(np.ones(100, np.float32), sr) == 0.0


def test_f5_speed_is_capped_and_the_rest_shortens_pauses(fake_voice, monkeypatch):
    asked = []
    real = fake_voice.say
    monkeypatch.setattr(
        fake_voice, "say", lambda t, speed, seed, **k: (asked.append(speed), real(t))[1]
    )
    long = "Ez a mondat elég hosszú ahhoz, hogy külön olvassa fel."
    audio, sr = fake_voice.synthesize(f"{long} {long}", speed=1.25)
    assert asked == [1.1, 1.1]  # F5 itself never reads faster than this
    assert len(audio) == 100 + int((0.25 + 0.2) / 1.25 * sr) + 100


def test_brackets_and_hanging_hyphens_are_read_naturally():
    vocab = VOCAB
    assert f5_text.prepare_text("a Körök (DPK) első", vocab) == "a körök, dpk, első"
    assert f5_text.prepare_text("kép- és hangfelvétel", vocab) == "kép és hangfelvétel"
    assert f5_text.prepare_text("bel- vagy külföldi", vocab) == "bel vagy külföldi"
    assert (
        f5_text.prepare_text("a szöveg (zárójelben) vége.", vocab) == "a szöveg, zárójelben, vége."
    )


def test_the_start_after_the_cut_is_checked():
    text = "itt rendezték meg szombaton"
    assert f5_text.starts_with_text([(" Itt", 0.0, 0.2), (" rendezték", 0.2, 0.8)], text)
    assert f5_text.starts_with_text([(" Ittrendezték", 0.0, 0.8)], text)  # joined by Whisper
    assert not f5_text.starts_with_text([(" szombaton", 0.0, 0.6)], text)  # words were cut away
    assert not f5_text.starts_with_text([(" s", 0.0, 0.1), (" ott", 0.1, 0.3)], "a nap")


def test_a_start_missing_its_first_word_does_not_pass():
    text = "itt rendezték meg szombaton"
    assert not f5_text.starts_with_text([(" rendezték", 0.0, 0.4), (" meg", 0.4, 0.6)], text)


def test_what_is_left_of_the_filler_is_cut():
    sr = 1000
    word = np.full(500, 0.5, np.float32)
    faint = np.full(100, 0.002, np.float32)  # 48 dB under the word: a faint "s"
    assert f5_text.trim_leftover(np.concatenate([faint, word]), sr) == pytest.approx(0.05)
    scrap = np.full(40, 0.2, np.float32)  # a short louder scrap, a gap, then the word
    gap = np.zeros(60, np.float32)
    assert f5_text.trim_leftover(np.concatenate([scrap, gap, word]), sr) == pytest.approx(0.05)
    assert f5_text.trim_leftover(word, sr) == 0.0  # nothing in front: nothing cut


def test_quotes_and_word_hyphens_are_left_out():
    # quotation marks were read as sounds („milyen -> imilyen, ország" -> országkő)
    said = f5_text.prepare_text('„Milyen az ország" – válaszolta', VOCAB)
    assert said == "milyen az ország – válaszolta"
    assert (
        f5_text.prepare_text("kisebb-nagyobb csoportokban", VOCAB) == "kissebb nagyobb csoportokban"
    )


def test_long_sentences_are_cut_at_clause_boundaries():
    text = (
        "a lezsák sándor által alapított, harminc milliárd forintból felépített, "
        "grandiózus ligetben"
    )
    parts = f5_text.split_parts(text, 60)
    assert parts == ["a lezsák sándor által alapított,", "harminc milliárd forintból felépített,",
                     "grandiózus ligetben"]  # fmt: skip
    assert all(len(p.encode("utf-8")) <= 60 for p in parts)
    assert f5_text.split_parts("rövid mondat.", 60) == ["rövid mondat."]
    long_clause = " ".join(["szó"] * 40)
    assert all(len(p.encode("utf-8")) <= 60 for p in f5_text.split_parts(long_clause, 60))


def test_a_word_with_its_start_cut_away_is_not_the_word():
    assert not f5_text.same_word("oldalinak", "jobboldalinak")
    assert f5_text.same_word("Vinnetu", "winnetou")  # v and w are one
    assert not f5_text.starts_with_text([(" oldalinak", 0.0, 0.5)], "jobboldalinak vagy")


def test_kisebb_is_read_with_a_long_s():
    assert f5_text.prepare_text("A kisebb és a legkisebb kisebbség", VOCAB) == (
        "a kissebb és a legkissebb kissebbség"
    )


def test_a_vowel_start_is_cut_to_the_vowel():
    sr = 24000
    rng = np.random.default_rng(1)
    scrap = (np.diff(rng.standard_normal(int(0.04 * sr) + 1)) * 0.05).astype(np.float32)  # hiss
    pause = np.zeros(int(0.3 * sr), np.float32)
    t = np.arange(int(0.4 * sr)) / sr
    vowel = (0.5 * np.sin(2 * np.pi * 140 * t)).astype(np.float32)
    audio = np.concatenate([scrap, pause, vowel])
    assert f5_text.vowel_onset(audio, sr) == pytest.approx(0.32, abs=0.011)  # 20 ms before "a"
    assert f5_text.vowel_onset(vowel, sr) == 0.0
    assert f5_text.starts_with_vowel("A tűzoltók") and not f5_text.starts_with_vowel("Zsófi a")
    assert f5_text.trim_leftover(audio, sr) == pytest.approx(0.29, abs=0.011)  # scrap + pause


def test_silence_after_the_speech_is_trimmed():
    sr = 1000
    audio = np.concatenate([np.full(500, 0.5, np.float32), np.zeros(600, np.float32)])
    assert f5_text.trailing_silence(audio, sr) == pytest.approx(0.55)
    assert f5_text.trailing_silence(np.full(500, 0.5, np.float32), sr) == 0.0


def test_long_pauses_inside_a_reading_are_shortened():
    sr = 1000
    word = np.full(300, 0.5, np.float32)
    audio = np.concatenate([word, np.zeros(1600, np.float32), word])
    out = f5_text.shorten_pauses(audio, sr)
    assert len(out) == pytest.approx(300 + 600 + 300, abs=10)
    short = np.concatenate([word, np.zeros(300, np.float32), word])
    assert len(f5_text.shorten_pauses(short, sr)) == len(short)  # a normal pause stays


def test_a_short_first_word_is_not_taken_for_a_scrap():
    sr = 1000
    a_word = np.full(80, 0.4, np.float32)  # "A", then a small pause, then the next word
    audio = np.concatenate([a_word, np.zeros(60, np.float32), np.full(400, 0.5, np.float32)])
    assert f5_text.trim_leftover(audio, sr, text="A tűzoltók gyorsan") == 0.0
    assert f5_text.trim_leftover(audio, sr, text="Reggelente a madarak") > 0.08  # a scrap there


def _status_log(controller):
    from PySide6.QtCore import Qt

    log = []
    controller.status.connect(log.append, Qt.ConnectionType.DirectConnection)
    return log


def _wait_for(cond, timeout=5.0):
    import time

    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.02)
    return cond()


def test_status_follows_an_f5_reading_to_its_end(monkeypatch):
    import threading

    from ttslts.audio import devices

    controller = Controller(Settings(piper_voice="f5:voice1"), save=lambda s: None)
    log = _status_log(controller)
    played_out = threading.Event()

    class Voice:
        sample_rate = 24000

        def pieces(self, text, speed, cancelled, progress=None):
            for n in range(1, 4):
                progress(n, 3)
                yield np.zeros(7 * 24000, dtype=np.float32)

    class Stream:
        def __init__(self, sr, device):
            self.done = played_out

        def add(self, audio):
            pass

        def finish(self):
            pass

    monkeypatch.setattr(controller, "f5", lambda: Voice())
    monkeypatch.setattr(devices, "SpeechStream", Stream)
    monkeypatch.setattr(devices, "resolve", lambda *a: None)
    controller.speak("Egy. Kettő. Három.")
    assert _wait_for(lambda: log[-1:] == ["Speaking…"] and len(log) >= 5)
    assert log[:4] == [
        "Synthesizing…",
        "Making sentence 1 of 3…",
        "Speaking…",
        "Speaking, making sentence 2 of 3…",
    ]
    assert "Ready" not in log  # still playing
    played_out.set()
    assert _wait_for(lambda: log[-1] == "Ready")


def test_stop_and_a_new_job_keep_ready_from_showing(monkeypatch):
    import threading

    controller = Controller(Settings(), save=lambda s: None)
    log = _status_log(controller)
    playing = threading.Event()
    controller._ready_when_played(controller._new_tts_job(), done=playing)
    controller.stop_speaking()
    controller._ready_when_played(controller._new_tts_job(), done=playing)
    controller._new_tts_job()  # e.g. Save started while it played
    playing.set()
    import time

    time.sleep(0.5)
    assert log == ["Stopped"]


def test_saving_tells_each_step(monkeypatch, tmp_path):
    from PySide6.QtCore import Qt

    controller = Controller(Settings(piper_voice="f5:voice1"), save=lambda s: None)
    log = _status_log(controller)

    class Voice:
        def synthesize(self, text, speed, cancelled, progress=None):
            progress(1, 2)
            progress(2, 2)
            return np.zeros(2400, dtype=np.float32), 24000

    monkeypatch.setattr(controller, "f5", lambda: Voice())
    import threading

    done = threading.Event()
    controller.ttsBusy.connect(
        lambda busy: None if busy else done.set(), Qt.ConnectionType.DirectConnection
    )
    path = tmp_path / "speech.mp3"
    controller.save_wav("Egy. Kettő.", str(path))
    assert done.wait(5)
    assert log == [
        "Synthesizing…",
        "Making sentence 1 of 2…",
        "Making sentence 2 of 2…",
        "Saving MP3…",
        f"Saved {path}",
    ]
    assert path.stat().st_size > 0


def test_a_lone_word_is_cut_where_the_word_after_nos_starts():
    words = [(" Anos", 0.1, 0.5), (" HBU", 0.62, 1.0)]  # "écsbí ó", heard as anything
    assert f5_text.short_filler_cut(words, 0.1) == pytest.approx(0.59)
    assert f5_text.short_filler_cut([(" Ennos,", 0.0, 0.4), (" igen.", 0.5, 0.8)], 0.0) == (
        pytest.approx(0.47)
    )
    # joined with the word, too late, or not heard at all: no cut from the words
    assert f5_text.short_filler_cut([(" Enosvinetú", 0.0, 0.9)], 0.0) is None
    assert f5_text.short_filler_cut([(" Igen", 2.0, 2.3), (" nos", 2.4, 2.6)], 0.1) is None
    assert f5_text.short_filler_cut([(" Igen.", 0.1, 0.4)], 0.1) is None


def test_pause_after_nos_is_found_by_loudness():
    sr = 24000
    t = np.arange(sr) / sr
    tone = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    silent = np.zeros(int(0.1 * sr), np.float32)
    audio = np.concatenate([silent, tone[: int(0.4 * sr)], silent, tone[: int(0.5 * sr)]])
    assert f5_text.pause_cut(audio, sr) == pytest.approx(0.6 - 0.03, abs=0.015)
    assert f5_text.pause_cut(np.concatenate([silent, tone]), sr) is None  # no pause


def _tone(sr, seconds, freq, amp):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_strict_start_finds_the_held_vowel_after_a_loud_hiss():
    sr = 24000
    rng = np.random.default_rng(0)
    hiss = (0.1 * rng.standard_normal(int(0.04 * sr))).astype(np.float32)  # loud "s", ~-14 dB
    blip = _tone(sr, 0.02, 150, 0.5)  # a murmur too short to be the vowel
    quiet = np.zeros(int(0.05 * sr), np.float32)
    audio = np.concatenate([hiss, blip, quiet, _tone(sr, 0.4, 150, 0.5)])
    assert f5_text.held_vowel_onset(audio, sr) == pytest.approx(0.11, abs=0.011)
    assert f5_text.held_vowel_onset(_tone(sr, 0.4, 150, 0.5), sr) == 0.0  # clean: nothing


def test_strict_start_skips_a_loud_s_before_a_consonant():
    sr = 24000
    rng = np.random.default_rng(1)
    hiss = (0.1 * rng.standard_normal(int(0.15 * sr))).astype(np.float32)
    gap = (0.001 * rng.standard_normal(int(0.07 * sr))).astype(np.float32)
    audio = np.concatenate([hiss, gap, _tone(sr, 0.4, 150, 0.5)])
    assert f5_text.loud_scrap_end(audio, sr) == pytest.approx(0.22 - 0.03, abs=0.011)
    assert f5_text.loud_scrap_end(_tone(sr, 0.4, 150, 0.5), sr) == 0.0


def test_strict_start_keeps_a_first_syllable_before_a_stop():
    sr = 24000
    rng = np.random.default_rng(2)
    syllable = _tone(sr, 0.08, 150, 0.5)  # "Mi" of "Mit akar": a vowel, then the "t" closure
    gap = (0.001 * rng.standard_normal(int(0.06 * sr))).astype(np.float32)
    audio = np.concatenate([syllable, gap, _tone(sr, 0.4, 150, 0.5)])
    assert f5_text.loud_scrap_end(audio, sr) == 0.0


def test_a_soft_h_start_is_cut_in_the_pause_before_it():
    sr = 24000
    rng = np.random.default_rng(3)
    nos = _tone(sr, 0.3, 150, 0.5)
    pause = (0.0005 * rng.standard_normal(int(0.1 * sr))).astype(np.float32)
    h = (0.01 * rng.standard_normal(int(0.05 * sr))).astype(np.float32)  # quiet "h"
    audio = np.concatenate([nos, pause, h, _tone(sr, 0.3, 150, 0.5)])
    whisper_cut = 0.3 + 0.1 + 0.05 + 0.03  # 30 ms into the vowel: the "h" lost
    cut = f5_text.quiet_before(audio, sr, whisper_cut)
    assert 0.3 <= cut < 0.4  # inside the pause, the "h" kept
    assert f5_text.quiet_before(audio, sr, 0.005) == 0.005  # nothing before: unchanged


def test_strict_start_is_a_voice_option(tmp_path):
    files = {"options": tmp_path / "voice.json"}
    assert not f5_voices.strict_start(files)  # no file
    files["options"].write_text('{"strict_start": true}', encoding="utf-8")
    assert f5_voices.strict_start(files) and f5_voices.uses_filler(files)
    files["options"].write_text("[1]", encoding="utf-8")
    assert not f5_voices.strict_start(files) and f5_voices.uses_filler(files)


def test_a_pause_inside_the_word_is_not_taken_for_the_one_after_nos():
    sr = 24000
    t = np.arange(sr * 2) / sr
    tone = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    silent = np.zeros(int(0.1 * sr), np.float32)
    # "nosvine" said in one go (1.2 s), then a pause, then "tu": no comma pause to cut at
    audio = np.concatenate([silent, tone[: int(1.2 * sr)], silent, tone[: int(0.3 * sr)]])
    assert f5_text.pause_cut(audio, sr) is None


def test_a_cut_word_is_noticed_by_how_much_is_heard():
    assert not f5_text.heard_enough([(" Tu?", 0.1, 0.3)], "vinetu")
    assert f5_text.heard_enough([(" FBI", 0.1, 0.6)], "ef bí áj")  # spelled differently: fine
    assert f5_text.heard_enough([(" Csuk!", 0.1, 0.4)], "tyúk")
    assert not f5_text.heard_enough([], "igen")


def test_nos_run_into_the_word_is_noticed():
    assert f5_text.filler_joined([(" Anosvinetú", 0.0, 0.9)])
    assert not f5_text.filler_joined([(" Anos", 0.0, 0.4), (" vinetu", 0.5, 0.9)])
    assert not f5_text.filler_joined([(" Onnos,", 0.0, 0.4)])
    assert not f5_text.filler_joined([])


def test_hissing_starts_can_have_their_own_filler(tmp_path):
    for text in ("szemmel vejsz", "Zsófi", "csak", "Sajnos.", "zene"):
        assert f5_text.starts_with_sibilant(text)
    for text in ("igen", "tyúk", "A szél", "dzsungel", ""):
        assert not f5_text.starts_with_sibilant(text)
    files = {"options": tmp_path / "voice.json"}
    assert f5_voices.sibilant_filler(files) == ""
    files["options"].write_text('{"sibilant_filler": "no, ", "strict_start": true}', "utf-8")
    assert f5_voices.sibilant_filler(files) == "no, " and f5_voices.strict_start(files)


def test_strict_start_keeps_a_short_first_word():
    sr = 24000
    quiet = np.zeros(int(0.03 * sr), np.float32)
    a_word = _tone(sr, 0.04, 150, 0.08)  # "A": short and about 16 dB under the loudest
    gap = np.zeros(int(0.06 * sr), np.float32)
    audio = np.concatenate([quiet, a_word, gap, _tone(sr, 0.4, 150, 0.5)])  # then "rózsa"
    assert f5_text.held_vowel_onset(audio, sr, "A rózsa a garázsban maradt.") == pytest.approx(
        0.03, abs=0.011
    )
    # without the short word the held vowel is the "ó", as before
    assert f5_text.held_vowel_onset(audio, sr, "Ottó") == pytest.approx(0.13, abs=0.011)
    # never more than STRICT_MAX_S: a long quiet start is not cut away whole
    late = np.concatenate([np.zeros(int(0.5 * sr), np.float32), _tone(sr, 0.4, 150, 0.5)])
    late[: int(0.5 * sr)] += _tone(sr, 0.5, 3000, 0.02)
    assert f5_text.held_vowel_onset(late, sr, "Ottó") == 0.0


def test_strict_start_cuts_the_s_of_nos_before_a_voiced_start():
    sr = 24000
    rng = np.random.default_rng(2)
    t = np.arange(int(0.07 * sr)) / sr
    hiss = (0.15 * np.sin(2 * np.pi * 3500 * t) + 0.02 * rng.standard_normal(len(t))).astype(
        np.float32
    )
    word = _tone(sr, 0.5, 150, 0.5)  # "Lassan": voiced, under 1 kHz
    assert f5_text.hiss_before_voiced(np.concatenate([hiss, word]), sr) == pytest.approx(
        0.06, abs=0.011
    )
    assert f5_text.hiss_before_voiced(word, sr) == 0.0  # starts clean
    # hiss inside the word ("Mindenki": the "nd") is not taken for a leftover
    inside = np.concatenate([word[: int(0.2 * sr)], hiss, word])
    assert f5_text.hiss_before_voiced(inside, sr) == 0.0
    assert "r" in f5_text.VOICED_START and "s" not in f5_text.VOICED_START


def test_strict_start_cuts_the_s_of_nos_but_keeps_the_h():
    sr = 24000
    rng = np.random.default_rng(3)

    def noise(seconds, freq, amp):
        t = np.arange(int(seconds * sr)) / sr
        return (amp * np.sin(2 * np.pi * freq * t) + amp / 8 * rng.standard_normal(len(t))).astype(
            np.float32
        )

    vowel = _tone(sr, 0.5, 150, 0.5)  # "ol van": voiced, under 1 kHz
    h = noise(0.05, 1200, 0.02)  # soft, under 2 kHz
    s = noise(0.10, 3500, 0.15)  # the "s" of "nos": loud hiss
    assert f5_text.hiss_before_h(np.concatenate([s, h, vowel]), sr) == pytest.approx(
        0.10, abs=0.011
    )
    assert f5_text.hiss_before_h(np.concatenate([h, vowel]), sr) == 0.0  # "Hol" starts clean
    # "Hirtelen": the "h" before "i" is a hiss itself, but a soft one
    assert f5_text.hiss_before_h(np.concatenate([noise(0.06, 3000, 0.02), vowel]), sr) == 0.0
    assert f5_text.hiss_before_h(vowel, sr) == 0.0
    # "Hideg": a loud hissed "h" before "i", but breathy (much under 1 kHz): it stays
    breathy = noise(0.05, 3000, 0.1) + noise(0.05, 400, 0.12)
    assert f5_text.hiss_before_h(np.concatenate([breathy, vowel]), sr) == 0.0
    assert f5_text.hiss_before_h(np.concatenate([s, breathy, vowel]), sr) == pytest.approx(
        0.10, abs=0.011
    )
    # "Hát": the open "á" has much over 1 kHz; the "s" in front still goes, the "sz" of the
    # word itself stays
    a = noise(0.4, 1200, 0.5) + noise(0.4, 500, 0.3)
    assert f5_text.hiss_before_h(np.concatenate([s, h, a]), sr) == pytest.approx(0.10, abs=0.011)
    hosszu = np.concatenate([h, a[: int(0.15 * sr)], s, a])
    assert f5_text.hiss_before_h(hosszu, sr) == 0.0


def test_a_voice_can_spell_a_starting_zs_its_own_way(tmp_path):
    files = {"options": tmp_path / "voice.json"}
    assert f5_voices.start_zs(files) == ""
    files["options"].write_text('{"start_zs": "zzs", "strict_start": true}', "utf-8")
    assert f5_voices.start_zs(files) == "zzs" and f5_voices.strict_start(files)


def test_the_filler_used_is_noticed_run_into_the_word():
    assert f5_text.filler_joined([(" Hánozózsa", 0.0, 1.0)], "no, ")  # "no, zzsuzsa"
    assert not f5_text.filler_joined([(" Ano", 0.0, 0.4), (" zsuzsa", 0.5, 1.0)], "no, ")
    assert f5_text.filler_joined([(" Anosvinetú", 0.0, 0.9)])  # "nos, " by default


def test_the_start_sound_of_zs_and_sz_is_measured():
    sr = 24000
    rng = np.random.default_rng(2)
    hiss = (0.05 * rng.standard_normal(int(0.12 * sr))).astype(np.float32)
    vowel = _tone(sr, 0.4, 150, 0.5)
    zs = np.concatenate([hiss + _tone(sr, 0.12, 150, 0.1), vowel])  # hiss with a hum: voiced
    s = np.concatenate([hiss, vowel])
    assert f5_text.sibilant_start_ok(zs, sr, "zsófi a kertben várt.")
    assert not f5_text.sibilant_start_ok(s, sr, "zsófi a kertben várt.")  # "Sófi"
    assert not f5_text.sibilant_start_ok(vowel, sr, "zsófi a kertben várt.")  # the "zs" left out
    assert f5_text.sibilant_start_ok(s, sr, "szép napunk van ma.")
    assert not f5_text.sibilant_start_ok(vowel, sr, "szép napunk van ma.")  # "ép napunk"
    assert f5_text.sibilant_start_ok(vowel, sr, "a rózsa.")  # other starts: not checked
    hum = _tone(sr, 0.25, 150, 0.1)
    noise = (0.05 * rng.standard_normal(len(hum))).astype(np.float32)
    long_zs = np.concatenate([noise + hum, vowel])
    assert f5_text.start_hiss_length(zs, sr) == pytest.approx(0.12, abs=0.03)
    assert not f5_text.sibilant_start_ok(long_zs, sr, "zsuzsa nevetett.")  # "z-zsuzsa"
    assert f5_text.right_start_sound(long_zs, sr, "zsuzsa nevetett.")  # still better than "Suzsa"
    # none passes: a "zs" a little under the limit is nearer than a plain "s" ("Sófi")
    faint = np.concatenate([hiss + _tone(sr, 0.12, 150, 0.012), vowel])
    assert not f5_text.right_start_sound(faint, sr, "zsófi a kertben várt.")
    miss = [f5_text.start_sound_miss(x, sr, "zsófi a kertben várt.") for x in (zs, faint, s)]
    assert miss[0] == 0.0 < miss[1] < miss[2]
    assert f5_text.start_sound_miss(vowel, sr, "a rózsa.") == 0.0
    # "S-szép": the "s" of "nos" ran into the "sz", 150 ms of hiss; a good "sz" was 80-100 ms
    long_s = np.concatenate([(0.05 * rng.standard_normal(int(0.2 * sr))).astype(np.float32), vowel])
    assert not f5_text.sibilant_start_ok(long_s, sr, "szép idő volt aznap.")
    assert f5_text.right_start_sound(long_s, sr, "szép idő volt aznap.")


def test_the_next_parts_word_is_cut_off_in_the_pause_before_it():
    sr = 24000
    speech = _tone(sr, 0.5, 150, 0.5)
    pause = np.zeros(int(0.1 * sr), dtype=np.float32)
    audio = np.concatenate([speech, pause, speech])  # "...végigment," pause "az"
    words = [(" vidáman", 0.0, 0.25), (" végigment,", 0.25, 0.5), (" az", 0.56, 1.1)]
    cut, found = f5_text.tail_cut(words, "az úton", audio, sr)
    assert found and 0.5 <= cut <= 0.6  # in the pause, not in either word
    assert f5_text.tail_cut(words, "majd", audio, sr) == (None, False)  # not heard
    assert f5_text.tail_cut([(" az", 0.0, 0.2)], "az", audio, sr) == (None, False)  # nothing before


def test_the_parts_of_a_long_sentence_are_read_with_their_neighbours_words(fake_voice, monkeypatch):
    asked = []
    real = fake_voice.say
    monkeypatch.setattr(
        fake_voice, "say", lambda t, speed, seed, **k: (asked.append((t, k)), real(t))[1]
    )
    fake_voice.part_bytes = 70
    text = "Amikor kiértünk az erdőből, a nap már lemenőben volt, és köd gomolygott a völgyben."
    fake_voice.synthesize(text)
    assert len(asked) > 1
    parts = [t for t, _ in asked]
    assert asked[0][1] == {"lead": "", "tail": parts[1].split()[0]}
    assert asked[-1][1] == {"lead": parts[-2].split()[-1], "tail": ""}
    assert all(len(p.encode()) <= 70 - f5_text.CONTEXT_BYTES for p in parts)
    assert f5_text.part_context(["egy"], 0) == ("", "")


def test_a_colon_after_a_word_is_read_as_a_full_stop():
    text = "Csak ennyit mondott: holnap reggel indulunk. Az idő 10:30 volt."
    assert f5_text.colon_as_stop(text) == (
        "Csak ennyit mondott. holnap reggel indulunk. Az idő 10:30 volt."
    )


def test_h_and_vowel_starts_are_cut_in_the_pause_before_them():
    assert f5_text.soft_start("Igen, persze.") and f5_text.soft_start("hol van?")
    assert f5_text.soft_start("Ősszel jött.") and not f5_text.soft_start("Kopogott valaki.")
