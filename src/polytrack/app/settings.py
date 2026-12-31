"""Settings: every setting of the project. The essential ones first."""

from __future__ import annotations

import copy

from polytrack.app.parts import Page, button, heading, row, text


class SettingsPage(Page):
    title = "Settings"

    def __init__(self, window):
        super().__init__(window, scroll=False)
        self.box.setContentsMargins(26, 24, 26, 20)
        self.box.setSpacing(12)
        self.lead = text("")
        self.undo_button = button("Undo my changes", self._undo, small=True)
        head = row(heading("Settings"), None, self.undo_button)
        self.box.addLayout(head)
        self.box.addWidget(self.lead)
        from polytrack.polytrack_ui import SetupScreen
        self.editor = SetupScreen()
        self.box.addWidget(self.editor, 1)
        self._opened: dict | None = None

    def load(self, project):
        super().load(project)
        self._opened = None

    def enter(self):
        busy = self.window_.busy
        self.editor.setEnabled(not busy)
        self.undo_button.setEnabled(not busy)
        self.lead.setText("The project is being tracked. Its settings can be changed when that is finished." if busy else
                          "Most projects need no changes here. Changes are saved when you leave this page.")
        self._opened = copy.deepcopy(self.project.config)
        self.editor.set_config(self.project.config)

    def leave(self):
        if self.project is None or self.window_.busy or self._opened is None:
            return True
        config = self.editor.current_config()
        if config is None:                       # a field holds something that is not a number
            return False
        if config == self._opened:
            return True
        return self.window_.save_project(copy.deepcopy(config), leaving=True)

    def _undo(self):
        self.editor.set_config(self._opened)
