"""The insects of a project's results, and the answers given to them. No widgets here."""

from __future__ import annotations

from pathlib import Path

from polytrack import tables
from polytrack.validation.discovery import (
    append_label, default_labels_path, discover_verification_rows, write_human_label_to_info,
)

INSECT, NOT_INSECT, UNSURE = "insect", "not_insect", "unsure"


class Insect:
    """One track, as the tables count it."""

    def __init__(self, root: Path, values: dict):
        self.root, self.values = root, values
        self.video, self.species = values["video"], (values["species"] or "insect")
        self.path = root / values["video"] / values["file"]
        self.answer = values["answer"]
        self.start_s = values.get("start_s", "")
        self._row: dict | None = None

    @property
    def confirmed(self) -> bool:
        """By the detector or by the user."""
        return self.values["confirmed"] == "yes" and self.answer != NOT_INSECT

    @property
    def needs_a_look(self) -> bool:
        return self.values["confirmed"] != "yes" and not self.answer

    @property
    def row(self) -> dict:
        """Its line in the verification file."""
        if self._row is None:
            folder = self.path.parent.parent if self.path.parent.name == "unverified" else self.path.parent
            wanted = str(self.path.resolve())
            self._row = next((r for r in discover_verification_rows(folder) if r["file"] == wanted), {})
        return self._row

    def why_unsure(self) -> str:
        r = self.row
        hits, frames = r.get("dl_detection_count"), r.get("detected_frames") or r.get("track_length") or 0
        if hits:
            words = f"It moved like an insect, but the recognition file matched it in only {hits} of {int(frames)} frames."
            if hits >= 0.25 * (frames or 1):
                words = "The recognition file saw something here, but it hardly moved or was never quite clear."
        else:
            words = "It was found by its movement only. The recognition file never matched it, or none was used."
        if r.get("track_length") and r["track_length"] < 15:
            words += " It was visible only for a moment."
        return words

    def give(self, answer: str) -> None:
        """Save the user's answer. Raises OSError if it cannot be written."""
        from polytrack.validation.tracks import compute_track_key
        base = self.root.parent if self.root.name == "Polytrack" else self.root
        r = self.row
        append_label(default_labels_path(base), str(self.path.resolve()), answer,
                     compute_track_key(self.path, r.get("station", "")))
        if r:
            write_human_label_to_info(r["info_path"], r["filename"], answer)
        self.answer = answer


def read(root: Path) -> tuple[list[Insect], dict]:
    """(every track, everything the tables hold)"""
    found = tables.collect(root)
    return [Insect(Path(root), t) for t in found["insects"]], found
