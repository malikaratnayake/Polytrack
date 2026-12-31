"""Results: insects of each kind, visits by flower, activity over time, export."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHeaderView, QMessageBox, QTableWidget, QTableWidgetItem, QToolTip, QVBoxLayout,
    QWidget,
)

from polytrack.app import answers
from polytrack.app.clip import Player
from polytrack.app.parts import (
    Page, Panel, button, clear, clock, heading, in_background, length, plural, row, set_tone, show_folder, text,
)
from polytrack.app.review import play_insect
from polytrack.uikit import PAL, _ui, register_style, track_theme


def time_slots(events: list[dict]) -> tuple[str, list[str], list[int]]:
    """(what the slots are, their names, how many events started in each).

    By hour of the day where every video's name says when it was recorded;
    otherwise by time since the start of the video. Never more than 24 slots."""
    hours = [datetime.fromisoformat(e["start_time"]).hour for e in events if e.get("start_time")]
    if events and len(hours) == len(events) and len(set(hours)) > 1:
        slots = range(min(hours), max(hours) + 1)
        found = Counter(hours)
        return "Hour of the day", [f"{h}:00" for h in slots], [found[h] for h in slots]
    starts = [e["start_s"] for e in events if e.get("start_s", "") != ""]
    if not starts:
        return "", [], []
    size = next((s for s in (1, 5, 15, 60, 300, 600, 1800, 3600) if max(starts) / s < 24), 7200)
    found = Counter(int(s // size) for s in starts)
    n = int(max(starts) // size) + 1
    return "Time since the start of the video", [clock(i * size) for i in range(n)], [found[i] for i in range(n)]


def _bar(p: QPainter, area: QRectF, colour, up: bool) -> None:
    """A bar rounded only at its far end."""
    r = min(4.0, area.width() / 2, area.height() / 2)
    path = QPainterPath()
    path.addRoundedRect(area, r, r)
    path.addRect(area.adjusted(0, r, 0, 0) if up else area.adjusted(0, 0, -r, 0))
    path.setFillRule(Qt.FillRule.WindingFill)
    p.fillPath(path, colour)


class Columns(QWidget):
    """How many events there were in each stretch of time."""

    def __init__(self):
        super().__init__()
        self.names: list[str] = []
        self.values: list[int] = []
        self.what = ("visit", "visits")
        self.setMinimumHeight(210)
        self.setMouseTracking(True)
        track_theme(self)

    def set(self, names, values, what):
        self.names, self.values, self.what = names, values, what
        busiest = names[values.index(max(values))] if values and max(values) else ""
        self.setAccessibleName(f"Activity over time. Most {what[1]} from {busiest}." if busiest else "Activity over time")
        self.update()

    def _slots(self) -> tuple[QRectF, float]:
        p = _ui(12).pixelSize()
        plot = QRectF(4, p + 10, self.width() - 8, self.height() - 2 * p - 24)
        return plot, plot.width() / max(1, len(self.values))

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(_ui(12))
        if not self.values:
            p.setPen(PAL["text_dim"])
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Nothing to show")
            return
        plot, step = self._slots()
        top, width = max(self.values) or 1, min(step - 2, 44)
        label = max(p.fontMetrics().horizontalAdvance(n) for n in self.names) + 12
        every = max(1, -(-int(label) // max(1, int(step))))
        for i, v in enumerate(self.values):
            x = plot.left() + step * i + (step - width) / 2
            h = plot.height() * v / top
            if v:
                _bar(p, QRectF(x, plot.bottom() - h, width, h), PAL["accent"], up=True)
                if v == top or len(self.values) <= 12:
                    p.setPen(PAL["text_pri"])
                    p.drawText(QRectF(x - 20, plot.bottom() - h - 20, width + 40, 18), Qt.AlignmentFlag.AlignCenter, str(v))
            if i % every == 0:
                p.setPen(PAL["text_sec"])
                wide = label + 4
                x = min(max(0.0, plot.left() + step * (i + 0.5) - wide / 2), self.width() - wide)
                p.drawText(QRectF(x, plot.bottom() + 5, wide, p.fontMetrics().height()),
                           Qt.AlignmentFlag.AlignHCenter, self.names[i])
        p.setPen(QPen(PAL["border"], 1))
        p.drawLine(plot.bottomLeft(), plot.bottomRight())

    def mouseMoveEvent(self, e):  # noqa: N802
        plot, step = self._slots()
        i = int((e.position().x() - plot.left()) // step)
        if 0 <= i < len(self.values):
            QToolTip.showText(e.globalPosition().toPoint(),
                              f"From {self.names[i]}: {plural(self.values[i], *self.what)}", self)


class KindRow(QWidget):
    """One species: confirmed and unsure insects as a bar. Click to see them."""

    chosen = Signal(str)

    def __init__(self, species: str, sure: int, unsure: int, most: int):
        super().__init__()
        self.species, self.sure, self.unsure, self.most = species, sure, unsure, most
        self.name = species.replace("-", " ")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(f"{self.name}: {sure} confirmed, {unsure} unsure. Press Enter to see them")
        self.setToolTip(f"{self.name}: {sure} confirmed, {unsure} unsure. Click to see them.")
        track_theme(self)

    def sizeHint(self):  # noqa: N802
        return QSize(300, _ui(14).pixelSize() * 3)

    minimumSizeHint = sizeHint

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(_ui(14, bold=True))
        line = p.fontMetrics().height()
        p.setPen(PAL["text_pri"])
        p.drawText(QRectF(4, 0, self.width() * 0.65, line), Qt.AlignmentFlag.AlignLeft, self.name)
        p.setFont(_ui(13))
        words = f"{self.sure:,}" + (f" + {self.unsure:,} unsure" if self.unsure else "")
        p.drawText(QRectF(0, 0, self.width() - 4, line), Qt.AlignmentFlag.AlignRight, words)
        full, x = self.width() - 8, 4.0
        for n, colour in ((self.sure, PAL["accent"]), (self.unsure, PAL["unsure"])):
            if n:
                w = max(3.0, full * n / max(1, self.most))
                _bar(p, QRectF(x, line + 5, w, 12), colour, up=False)
                x += w + 2
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(PAL["focus"], 2))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 5, 5)

    def mouseReleaseEvent(self, _e):  # noqa: N802
        self.chosen.emit(self.species)

    def keyPressEvent(self, e):  # noqa: N802
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.chosen.emit(self.species)
        else:
            super().keyPressEvent(e)


class Legend(QWidget):
    """What the two parts of the bars are."""

    def __init__(self):
        super().__init__()
        self.setAccessibleName("The first part of each bar is confirmed, the second unsure")
        track_theme(self)

    def sizeHint(self):  # noqa: N802
        return QSize(200, _ui(12).pixelSize() * 2)

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(_ui(12))
        x, middle = 4.0, self.height() / 2
        for words, key in (("confirmed", "accent"), ("unsure", "unsure")):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(PAL[key])
            p.drawRoundedRect(QRectF(x, middle - 5, 10, 10), 3, 3)
            p.setPen(PAL["text_sec"])
            width = p.fontMetrics().horizontalAdvance(words)
            p.drawText(QRectF(x + 16, 0, width + 4, self.height()), Qt.AlignmentFlag.AlignVCenter, words)
            x += width + 34


def make_table(columns: list[str], name: str) -> QTableWidget:
    t = QTableWidget(0, len(columns))
    t.setHorizontalHeaderLabels(columns)
    t.setAccessibleName(name)
    t.verticalHeader().hide()
    t.setShowGrid(False)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setTabKeyNavigation(False)
    t.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    register_style(t, lambda w: (w.setFont(_ui(13)),
                                 w.verticalHeader().setDefaultSectionSize(_ui(13).pixelSize() * 5 // 2)))
    return t


def fill(table: QTableWidget, rows: list[list]) -> None:
    table.setRowCount(len(rows))
    for r, values in enumerate(rows):
        for c, value in enumerate(values):
            table.setItem(r, c, QTableWidgetItem(str(value)))


class Clips(QDialog):
    """The clips behind one number: a list, and a player for the chosen one."""

    def __init__(self, title: str, columns: list[str], rows: list[tuple[list, object, int | None, int | None]],
                 source: str, parent=None):
        """`rows`: (what to show, insect, first frame, last frame)."""
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(860, 720)
        self.rows, self.source = rows, source
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(12)
        lay.addWidget(heading(title, 20))
        self.player = Player()
        lay.addWidget(self.player, 3)
        self.table = make_table(columns, title)
        fill(self.table, [r[0] for r in rows])
        lay.addWidget(self.table, 2)
        lay.addLayout(row(None, button("Close", self.accept)))
        self.table.currentCellChanged.connect(lambda r, *_: self._show(r))
        if rows:
            self.table.setCurrentCell(0, 0)
        self.finished.connect(lambda _r: self.player.view.show_words(""))

    def _show(self, r: int):
        if 0 <= r < len(self.rows):
            _words, insect, first, last = self.rows[r]
            play_insect(self.player, insect, self.source, first, last)


class ResultsPage(Page):
    title = "Results"

    def __init__(self, window):
        super().__init__(window)
        self.found: dict | None = None
        self.insects: list[answers.Insect] = []
        self._loading = False
        self.heading = heading("Results")
        self.lead = text("")
        self.export_button = button("Export spreadsheets…", self._export, "primary")
        self.folder_button = button("Show folder", lambda: show_folder(self.project.results))
        words = QVBoxLayout()
        words.addWidget(self.heading)
        words.addWidget(self.lead)
        head = row(words, self.folder_button, self.export_button)
        head.setStretch(0, 1)
        self.box.addLayout(head)

        self.body = QWidget()
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(18)
        self.box.addWidget(self.body)
        numbers = Panel()
        self.tiles = row(spacing=24)
        numbers.box.addLayout(self.tiles)
        self.numbers = {}
        for key in ("visits", "insects", "unsure"):
            column = QVBoxLayout()
            column.setSpacing(0)
            number, name, more = heading("0", 38), text("", "text_pri", 15, True), text("", size=13)
            for w in (number, name, more):
                column.addWidget(w)
            column.addStretch(1)
            self.numbers[key] = (number, name, more)
            self.tiles.addLayout(column, 1)
        self.unsure_button = button("Review them", lambda: window.go("review"), small=True)
        numbers.box.addLayout(row(None, self.unsure_button))
        body.addWidget(numbers)
        self.provisional = text("Visit counts are provisional: an insect that only flies over a flower can count as a "
                                "visit, and one long visit can be split in two. Check a sample against the clips before "
                                "you publish.", size=13)
        body.addWidget(self.provisional)

        kinds = Panel("Insects of each kind", "Tracks, not individuals: an insect that leaves and comes back is counted "
                                              "again. Choose a kind to see the clips.")
        self.kinds = QVBoxLayout()
        kinds.box.addLayout(self.kinds)
        kinds.box.addStretch(1)
        activity = Panel("Activity over time")
        self.columns = Columns()
        self.axis = text("", size=12)
        activity.box.addWidget(self.columns, 1)
        activity.box.addWidget(self.axis)
        pair = row(kinds, activity, spacing=18)
        pair.setStretch(0, 1)
        pair.setStretch(1, 1)
        body.addLayout(pair)

        self.flowers = Panel("Visits by flower", "Choose a flower and press Enter, or double-click it, to see the clips.")
        self.flower_table = make_table(["Video", "Flower", "Kind of flower", "Visits", "Unsure", "Total time", "Longest"],
                                       "Visits by flower")
        self.flower_table.setMinimumHeight(260)
        self.flower_table.activated.connect(lambda index: self._show_flower(index.row()))
        self.flowers.box.addWidget(self.flower_table)
        self.clips_button = button("See the clips", lambda: self._show_flower(self.flower_table.currentRow()), small=True)
        self.flowers.box.addLayout(row(self.clips_button, None))
        body.addWidget(self.flowers)
        self.box.addStretch(1)

    # ---- loading
    def load(self, project):
        super().load(project)
        self.found, self.insects, self._loading = None, [], False
        self._message = ""

    def enter(self):
        self._message = ""
        self.refresh()

    _message = ""

    def refresh(self):
        project, root = self.project, self.project.results
        if root is None:
            self.found, self.insects = None, []
            self._show()
            return
        self._loading = True
        self._show()

        def work():
            insects, found = answers.read(root)
            try:                                     # the files should say the same as this screen
                from polytrack.tables import write_tables
                write_tables(root)
                problem = ""
            except FileExistsError as exc:
                problem = str(exc)
            except OSError as exc:
                problem = (f"The spreadsheets in the results folder could not be brought up to date ({exc.strerror}). "
                           "If one is open in Excel, close it and come back to this page.")
            return insects, found, problem

        def then(result, error):
            if project is not self.project:
                return
            self._loading = False
            if error is not None:
                self.found, self._problem = None, f"The results could not be read: {error}"
            else:
                self.insects, self.found, self._problem = result
            self._show()
            self.changed.emit()

        in_background(work, then)

    _problem = ""

    def note(self):
        if self.project is None or self.project.results is None:
            return False, "After a run"
        if self.found is None:
            return False, ""
        done = self._finished_videos()
        return done > 0 and self.window_.run_page.note()[0], f"{plural(done, 'video')}" if done else "None yet"

    def _finished_videos(self) -> int:
        return len({s["video"] for s in self.found["summary"] if s["status"] in ("finished", "incomplete")})

    # ---- showing
    def _show(self):
        videos = self._finished_videos() if self.found else 0
        self.body.setVisible(videos > 0)
        self.export_button.setVisible(videos > 0)
        self.folder_button.setVisible(videos > 0)
        if self._loading and not videos:
            self._say("Reading the results…")
            return
        if not videos:
            self._say(self._problem or "There are no results yet. They appear here when the first video is tracked.",
                      "err" if self._problem else "text_sec")
            return
        summary = self.found["summary"]
        counted = [i for i in self.insects if i.answer != answers.NOT_INSECT]
        minutes = {s["video"]: s["video_minutes"] for s in summary if s.get("video_minutes") not in (None, "")}
        partial = len({s["video"] for s in summary if s["status"] == "incomplete"})
        again = len(self.found["duplicates"])
        words = f"From {plural(videos, 'video')}, {length(sum(minutes.values()))} in all."
        if partial:
            words += f" Of {plural(partial, 'video')}, only a part could be read."
        if again:
            words += f" {plural(again, 'video is a copy of another and was', 'videos are copies of others and were')} left out."
        if self.window_.busy:
            words += " The run is still going, so these numbers will grow."
        if self._problem or self._message:
            words = f"{self._problem or self._message}"
        self._say(words, "warn" if self._problem else "ok" if self._message else "text_sec")

        # A project that finds insects by movement confirms nothing by itself, so
        # everything it found is the headline there.
        sure = [i for i in counted if i.confirmed]
        unsure = [i for i in counted if not i.confirmed]
        visits = self.found["visits"]
        sure_visits = [v for v in visits if v["confirmed"] == "yes"]
        look = sum(i.needs_a_look for i in self.insects)
        self._tile("visits", len(sure_visits), "flower visit", "flower visits", "by confirmed insects" + (
            f", and {len(visits) - len(sure_visits):,} by unsure ones" if len(visits) > len(sure_visits) else ""))
        self._tile("insects", len(sure), "confirmed insect", "confirmed insects",
                   f"and {len(unsure):,} unsure" if unsure else "none unsure")
        self._tile("unsure", look, "to look at", "to look at", "in Review" if look else "nothing left in Review")
        records = self.project.records_flowers or bool(visits)
        for w in self.numbers["visits"]:
            w.setVisible(records)
        self.provisional.setVisible(records)
        self.unsure_button.setVisible(look > 0)

        clear(self.kinds)
        by_kind = defaultdict(lambda: [0, 0])
        for i in counted:
            by_kind[i.species][0 if i.confirmed else 1] += 1
        most = max((sum(v) for v in by_kind.values()), default=1)
        for species, (a, b) in sorted(by_kind.items(), key=lambda kv: -sum(kv[1])):
            bar = KindRow(species, a, b, most)
            bar.chosen.connect(self._show_kind)
            self.kinds.addWidget(bar)
        if any(b for _a, b in by_kind.values()):
            self.kinds.addWidget(Legend())
        if not by_kind:
            self.kinds.addWidget(text("No insects were found."))

        events, what = (visits, ("visit", "visits")) if visits else \
            ([i.values for i in counted], ("insect", "insects"))
        axis, names, values = time_slots(events)
        self.columns.set(names, values, what)
        self.axis.setText(f"{what[1].capitalize()}, confirmed and unsure. {axis}." if axis else "")

        self.flowers.setVisible(bool(visits))
        groups = defaultdict(list)
        for v in visits:
            groups[v["video"], v["flower"]].append(v)
        self.flower_rows = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        fill(self.flower_table, [[
            video, flower, vs[0]["flower_species"].replace("-", " "), sum(v["confirmed"] == "yes" for v in vs),
            sum(v["confirmed"] != "yes" for v in vs), _seconds(sum(v["seconds"] or 0 for v in vs)),
            _seconds(max(v["seconds"] or 0 for v in vs))] for (video, flower), vs in self.flower_rows])

    flower_rows: list = []

    def _say(self, words, tone="text_sec"):
        self.lead.setText(words)
        set_tone(self.lead, tone)

    def _tile(self, key, n, one, many, more):
        number, name, below = self.numbers[key]
        number.setText(f"{n:,}")
        name.setText(one if n == 1 else many)
        below.setText(more)

    # ---- the clips behind a number
    def _show_kind(self, species: str):
        rows = [([i.video, clock(i.start_s) if i.start_s != "" else "", "confirmed" if i.confirmed else "unsure"],
                 i, None, None) for i in self.insects if i.species == species and i.answer != answers.NOT_INSECT]
        self.open_clips(species.replace("-", " ").capitalize(), ["Video", "Seen at", "Confirmed"], rows)

    def _show_flower(self, at: int):
        if not 0 <= at < len(self.flower_rows):
            return
        (video, flower), visits = self.flower_rows[at]
        by_file = {(i.video, i.values["file"]): i for i in self.insects}
        second = 25
        rows = []
        for v in visits:
            if v["seconds"]:
                second = round((v["end_frame"] - v["start_frame"] + 1) / v["seconds"])
            rows.append(([clock(v["start_s"]) if v["start_s"] != "" else "", _seconds(v["seconds"] or 0),
                          v["species"].replace("-", " "), "confirmed" if v["confirmed"] == "yes" else "unsure"],
                         by_file[v["video"], v["file"]], v["start_frame"] - second, v["end_frame"] + second))
        self.open_clips(f"Flower {flower} in {video}", ["Starts at", "Lasts", "Insect", "Confirmed"], rows)

    def open_clips(self, title, columns, rows):
        self.clips = Clips(title, columns, rows, self.project.source, self)
        self.clips.open()

    def _export(self):
        folder = QFileDialog.getExistingDirectory(self, "Where should the spreadsheets go?", str(Path.home()))
        if not folder:
            return
        there = [n for n in ("visits.csv", "summary.csv") if (Path(folder) / n).exists()]
        if there and QMessageBox.question(
                self, "Replace the spreadsheets?", f"{folder} already has {' and '.join(there)}, perhaps from another "
                "project. Replace them?") != QMessageBox.StandardButton.Yes:
            return
        self.export_to(folder)

    def export_to(self, folder: str) -> None:
        from polytrack.tables import write_tables
        try:
            write_tables(self.project.results, folder)
        except OSError as exc:
            self._message, self._problem = "", f"The spreadsheets were not saved: {exc}"
        else:
            self._problem = ""
            self._message = f"visits.csv and summary.csv are saved in {folder}, with a short explanation."
        self._show()


def _seconds(s: float) -> str:
    return f"{s:.1f} s" if s < 60 else clock(s)
