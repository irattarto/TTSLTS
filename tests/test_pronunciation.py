import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from ttslts import paths
from ttslts.controller import Controller
from ttslts.settings import Settings
from ttslts.tts import pronunciation
from ttslts.tts.pronunciation import BUILTIN_HU, Entry


def test_whole_words_are_respelled_case_insensitively():
    entries = [Entry("Windows", "vindóz"), Entry("Nvidia", "envídia")]
    assert pronunciation.apply("A Windows és az NVIDIA.", entries) == "A vindóz és az envídia."
    assert pronunciation.apply("Windowsra", entries) == "Windowsra"  # only whole words
    assert pronunciation.apply("Windows-ban fut", entries) == "vindóz-ban fut"  # Hungarian suffix


def test_match_case_and_longest_entry_first():
    entries = [Entry("IT", "áj tí", match_case=True), Entry("New York", "nyú jork")]
    assert pronunciation.apply("Az IT és it, New York", entries) == "Az áj tí és it, nyú jork"
    both = [Entry("York", "jork"), Entry("New York", "nyú jork")]
    assert pronunciation.apply("New York", both) == "nyú jork"


def test_an_entry_with_endings_keeps_the_hungarian_ending():
    entries = [
        Entry("Winnetou", "vinnetu", endings=True),
        Entry("Old Shatterhand", "old seterhend", endings=True),
        Entry("Windows", "vindóz"),
    ]
    text = "Winnetounak és Old Shatterhanddel, a Winnetou-t is, de Windowsra nem."
    assert pronunciation.apply(text, entries) == (
        "vinnetunak és old seterhenddel, a vinnetu-t is, de Windowsra nem."
    )
    assert pronunciation.apply("Winnetou.", entries) == "vinnetu."
    assert pronunciation.apply("AWinnetou", entries) == "AWinnetou"  # only at a word's start
    # the same word twice (the later entry wins): the one with endings only where one is glued on
    both = [Entry("it", "itt", endings=True), Entry("IT", "áj tí", match_case=True)]
    assert pronunciation.apply("IT ITnek itnek", both) == "áj tí ittnek ittnek"


def test_a_replacement_is_never_replaced_again():
    entries = [Entry("a", "b"), Entry("b", "c")]
    assert pronunciation.apply("a b", entries) == "b c"


def test_your_entry_beats_the_built_in_list_and_only_capitals_match():
    assert pronunciation.apply("Az FBI jelentése", [], BUILTIN_HU) == "Az ef bí áj jelentése"
    assert pronunciation.apply("fbi it", [], BUILTIN_HU) == "fbi it"  # not an abbreviation here
    mine = [Entry("FBI", "föderál")]
    assert pronunciation.apply("FBI", mine, BUILTIN_HU) == "föderál"


def test_saved_entries_round_trip_and_bad_files_are_ignored(tmp_path):
    file = tmp_path / "p.json"
    entries = [
        Entry("Árvíz", "árvíz tűrő", True),
        Entry("", "x"),
        Entry("y", ""),
        Entry("Ő", "ö", endings=True),
    ]
    pronunciation.save(entries, file)
    assert pronunciation.load(file) == [
        Entry("Árvíz", "árvíz tűrő", True),
        Entry("Ő", "ö", endings=True),
    ]
    file.write_text('[{"word": "régi", "say": "x"}]', encoding="utf-8")  # saved before endings
    assert pronunciation.load(file) == [Entry("régi", "x")]
    file.write_text("{ not json", encoding="utf-8")
    assert pronunciation.load(file) == []
    assert pronunciation.load(tmp_path / "missing.json") == []


def test_built_in_list_is_only_for_hungarian():
    assert pronunciation.apply_for("FBI", "hu") == "ef bí áj"
    assert pronunciation.apply_for("FBI", "en-us") == "FBI"
    assert pronunciation.apply_for("FBI", "hu", use_builtin=False) == "FBI"


def test_speech_gets_the_respelled_text(monkeypatch):
    pronunciation.save([Entry("Windows", "vindóz")])
    seen = []

    class Fake:
        def synthesize(self, text, *args, **kw):
            seen.append(text)
            return np.ones(10, dtype=np.float32), 22050

    piper = Controller(Settings(), save=lambda s: None)
    monkeypatch.setattr(piper, "piper", lambda: Fake())
    piper.render_tts("A Windows és az FBI")
    piper.settings.pron_builtin = False
    piper.render_tts("A Windows és az FBI")
    assert seen == ["A vindóz és az ef bí áj", "A vindóz és az FBI"]


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_dialog_edits_entries_and_listens(app):
    from PySide6.QtCore import Qt

    from ttslts.ui.pronunciation_dialog import PronunciationDialog

    heard = []
    dialog = PronunciationDialog(
        None, [Entry("Windows", "vindóz", False)], True, heard.append, word="Nvidia"
    )
    assert dialog.table.rowCount() == 2 and dialog.table.item(1, 0).text() == "Nvidia"
    dialog.table.item(1, 1).setText("envídia")
    dialog.table.setCurrentCell(1, 1)
    dialog._on_listen()
    assert heard == ["envídia"]
    dialog.table.item(1, 3).setCheckState(Qt.CheckState.Checked)  # with endings
    assert dialog.entries()[1] == Entry("Nvidia", "envídia", False, True)
    dialog._add_row("", "", False)  # an empty row is dropped when saving
    dialog.builtin_check.setChecked(False)
    assert [e.word for e in dialog.entries()] == ["Windows", "Nvidia"]
    assert not dialog.use_builtin()
    dialog.table.selectRow(0)
    dialog._remove_selected()
    assert [e.word for e in dialog.entries()] == ["Nvidia"]
    dialog.deleteLater()
    app.processEvents()


def test_window_saves_the_dictionary(monkeypatch, app):
    from ttslts.ui import pronunciation_dialog
    from ttslts.ui.main_window import MainWindow

    class Accepting(pronunciation_dialog.PronunciationDialog):
        def exec(self):
            self._add_row("Zoom", "zúm", False)
            self.builtin_check.setChecked(False)
            return 1

    monkeypatch.setattr(pronunciation_dialog, "PronunciationDialog", Accepting)
    window = MainWindow(Controller(Settings(), save=lambda s: None), tray_available=False)
    window._edit_pronunciations()
    assert pronunciation.load() == [Entry("Zoom", "zúm", False)]
    assert window.settings.pron_builtin is False
    assert paths.config_dir() in pronunciation.dictionary_file().parents
    window._quitting = True
    window.close()
    window.deleteLater()
    app.processEvents()


def test_listen_says_the_second_column_as_written(monkeypatch):
    from ttslts.controller import Controller
    from ttslts.settings import Settings
    from ttslts.tts import pronunciation

    controller = Controller(Settings(), save=lambda s: None)
    got = []

    class Voice:
        def synthesize(self, text, *args, **kw):
            got.append(text)
            import numpy as np

            return np.zeros(10, np.float32), 22050

    monkeypatch.setattr(controller, "piper", lambda: Voice())
    monkeypatch.setattr(pronunciation, "load", lambda: [pronunciation.Entry("EF", "É-ef", False)])
    controller.render_tts("ef bí áj", as_written=True)
    controller.render_tts("ef bí áj")
    assert got == ["ef bí áj", "É-ef bí áj"]
