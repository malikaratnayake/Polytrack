"""Review: play the clip of each unsure insect and say what it is."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QComboBox, QListWidget, QListWidgetItem, QVBoxLayout

from polytrack.app import answers
from polytrack.app.clip import Player, Track
from polytrack.app.parts import Page, Panel, button, clock, heading, in_background, plural, row, set_tone, text

ANSWERS = ((answers.INSECT, "Insect", "J"), (answers.NOT_INSECT, "Not an insect", "L"), (answers.UNSURE, "Unsure", "K"))
SHORT = {answers.INSECT: "Insect", answers.NOT_INSECT: "Not an insect", answers.UNSURE: "Unsure"}


class ReviewPage(Page):
    title = "Review"

    def __init__(self, window):
        super().__init__(window)
        self.insects: list[answers.Insect] = []
        self.shown: list[answers.Insect] = []
        self.current: answers.Insect | None = None
        self._loading = False

        self.heading = heading("Is this an insect?")
        self.lead = text("")
        self.box.addWidget(self.heading)
        self.box.addWidget(self.lead)
        self.player = Player(button("Half speed", self._half_speed, small=True))
        self.speed_button = self.player.layout().itemAt(1).layout().itemAt(3).widget()
        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self.player, 1)
        self.where = text("", size=13)
        left.addWidget(self.where)
        self.buttons = {}
        answer_row = row()
        for key, words, letter in ANSWERS:
            b = button(f"{words}  ({letter})", lambda k=key: self.answer(k), "answer")
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)    # after a click, Space still plays and pauses
            b.setAccessibleName(words)
            self.buttons[key] = b
            answer_row.addWidget(b, 1)
        left.addLayout(answer_row)
        self.why_panel = Panel("Why Polytrack was unsure")
        self.why = text("")
        self.why_panel.box.addWidget(self.why)
        left.addWidget(self.why_panel)

        side = Panel("Insects")
        side.setMinimumWidth(210)
        side.setMaximumWidth(360)
        self.filter = QComboBox()
        self.filter.setAccessibleName("Which insects to show")
        self.filter.addItems(["To answer", "Answered", "All"])
        self.filter.currentIndexChanged.connect(lambda _i: self._fill())
        side.box.addWidget(self.filter)
        self.list = QListWidget()
        self.list.setAccessibleName("Insects")
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.list.currentRowChanged.connect(self._chosen)
        side.box.addWidget(self.list, 1)
        middle = row(left, side, spacing=20)
        middle.setStretch(0, 3)
        middle.setStretch(1, 1)
        self.box.addLayout(middle, 1)
        self.back_button = button("Back to the last answer", self._back)
        self.back_button.setToolTip("Ctrl+Z")
        self.back_button.setEnabled(False)
        self.box.addLayout(row(self.back_button, None, button("See results", lambda: window.go("results"), "primary")))

        for key, _words, letter in ANSWERS:
            self._shortcut(letter, lambda k=key: self.answer(k)).setAutoRepeat(False)    # one press, one answer
        self._shortcut(QKeySequence.StandardKey.Undo, self._back)
        self.list.installEventFilter(self)

    def _shortcut(self, keys, do) -> QShortcut:
        s = QShortcut(QKeySequence(keys), self)
        s.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        s.activated.connect(do)
        return s

    def keyPressEvent(self, e):  # noqa: N802
        if e.key() == Qt.Key.Key_Space and not e.isAutoRepeat():
            self.player._toggle()
        else:
            super().keyPressEvent(e)

    def eventFilter(self, _list, e):  # noqa: N802
        if e.type() == QEvent.Type.KeyPress and e.key() == Qt.Key.Key_Space:
            self.keyPressEvent(e)
            return True
        return False

    # ---- loading
    def load(self, project):
        super().load(project)
        self.insects, self.current, self._loading, self._last = [], None, False, None
        self.back_button.setEnabled(False)
        self._fill()

    def enter(self):
        self.refresh()
        self.list.setFocus()

    def leave(self):
        self.player.view.pause()
        return True

    def refresh(self) -> None:
        """Read the insects again; the sidebar uses the number that need a look."""
        root = self.project.results if self.project else None
        if root is None:
            self.insects, self._loading = [], False
            self._fill()
            return
        self._loading = True
        project, given = self.project, self._given

        def then(result, error):
            if project is not self.project:
                return
            if given != self._given:                 # answered meanwhile, so this is out of date
                self.refresh()
                return
            self._loading = False
            if error is not None:
                self.insects = []
                self.lead.setText(f"The results could not be read: {error}")
            else:
                self.insects = result[0]
            keep = self.current.path if self.current else None
            self._fill(keep)
            self.changed.emit()

        in_background(lambda: answers.read(root), then)

    def note(self):
        if self.project is None or not self.insects:
            return False, "No insects found" if self.window_.run_page.note()[0] and not self._loading else "After a run"
        left = sum(i.needs_a_look for i in self.insects)
        return left == 0 and self.window_.run_page.note()[0], f"{left:,} to look at" if left else "Nothing left to look at"

    # ---- the list
    def _fill(self, keep: Path | None = None):
        which = self.filter.currentIndex()
        self.shown = [i for i in self.insects if which == 2 or (i.needs_a_look if which == 0 else bool(i.answer))]
        self.list.blockSignals(True)
        self.list.clear()
        for insect in self.shown:
            item = QListWidgetItem(self._line(insect))
            item.setToolTip(insect.video)
            self.list.addItem(item)
        self.list.blockSignals(False)
        self._words()
        if self.shown:
            at = next((n for n, i in enumerate(self.shown) if i.path == keep), 0)
            self.list.setCurrentRow(at)
            self._chosen(at)
        else:
            self._chosen(-1)

    @staticmethod
    def _line(insect) -> str:
        at = f"{clock(insect.start_s)}  " if insect.start_s != "" else ""
        said = f"  ·  {SHORT[insect.answer]}" if insect.answer in SHORT else ""
        return f"{at}{Path(insect.video).name}{said}"

    def _words(self):
        left, total = sum(i.needs_a_look for i in self.insects), len(self.insects)
        given = sum(bool(i.answer) for i in self.insects)
        self.filter.setItemText(0, f"To answer ({left})")
        self.filter.setItemText(1, f"Answered ({given})")
        self.filter.setItemText(2, f"All ({total})")
        if self._loading and not total:
            words = "Reading the results…"
        elif not total:
            words = "No insects were found, so there is nothing to look at." if self.window_.run_page.note()[0] else \
                "There are no insects to look at yet. They appear here after a run."
        elif not left:
            words = "Nothing is left to answer. You can look at any insect again by choosing “All”."
        else:
            words = (f"Polytrack was unsure about {plural(left, 'insect')}. Your answers go straight into the results. "
                     "You can stop at any time.")
        self.lead.setText(words)
        set_tone(self.lead, "text_sec")

    def _chosen(self, at: int):
        if not 0 <= at < len(self.shown):
            self.current = None
            self.player.show_words("" if self._loading else "Nothing to show here.")
            self.where.setText("")
            for b in self.buttons.values():
                b.setEnabled(False)
                b.setChecked(False)
            self.why_panel.hide()
            return
        insect = self.current = self.shown[at]
        self.where.setText(f"{insect.video}{f' at {clock(insect.start_s)}' if insect.start_s != '' else ''}, "
                           f"found as {insect.species.replace('-', ' ')}")
        for key, b in self.buttons.items():
            b.setEnabled(True)
            b.setChecked(insect.answer == key)
        self.why_panel.setVisible(insect.values["confirmed"] != "yes" or insect.answer == answers.INSECT)
        self.why.setText(insect.why_unsure())
        play_insect(self.player, insect, self.project.source)

    # ---- answering
    def answer(self, key: str):
        insect = self.current
        if insect is None:
            return
        try:
            insect.give(key)
        except OSError as exc:
            self.lead.setText(f"Your answer could not be saved: {exc}")
            set_tone(self.lead, "err")
            self.buttons[key].setChecked(insect.answer == key)
            return
        self._given += 1
        if self.window_.focusWidget() not in self.buttons.values():      # it was clicked, not pressed with a key
            self.list.setFocus()
        self._last = insect
        self.back_button.setEnabled(True)
        at = self.list.currentRow()
        self.list.item(at).setText(self._line(insect))
        self._words()
        self.changed.emit()
        # On to the next one that has no answer yet.
        order = [*range(at + 1, len(self.shown)), *range(at)]
        following = next((n for n in order if self.shown[n].needs_a_look), None)
        if following is not None:
            self.list.setCurrentRow(following)
        else:
            for k, b in self.buttons.items():
                b.setChecked(k == key)

    _given = 0
    _last: answers.Insect | None = None

    def _back(self):
        """Return to the insect that was answered last, to answer it again."""
        if self._last is None:
            return
        for which in (self.filter.currentIndex(), 2):
            if self._last.path not in [i.path for i in self.shown]:
                self.filter.setCurrentIndex(which)
        at = next((n for n, i in enumerate(self.shown) if i.path == self._last.path), None)
        if at is not None:
            self.list.setCurrentRow(at)

    def _half_speed(self):
        slow = self.player.view.speed == 1.0
        self.player.view.set_speed(0.5 if slow else 1.0)
        self.speed_button.setText("Normal speed" if slow else "Half speed")


def play_insect(player: Player, insect, source: str, first: int | None = None, last: int | None = None) -> bool:
    """Play the clip of one insect, or only frames `first` to `last` of it."""
    from polytrack.validation.tracks import find_video_for_csv
    track = Track.read(insect.path, insect.species.replace("-", " "), insect.confirmed)
    video = find_video_for_csv(str(insect.path), Path(source))
    if video is None:
        player.show_words(f"The video of this insect was not found in {source}.")
        return False
    if not len(track.points):
        player.show_words("This track has no positions.")
        return False
    return player.open(video, first or track.frames[0], last or track.frames[-1], [track], close_up=track)
