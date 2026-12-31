"""visits.csv and summary.csv, and stitching one video at a time."""
import ast
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from polytrack import cli, tables
from polytrack.tables import GUIDE_NAME, write_tables
from polytrack.track_stitching import StitchConfig, is_stitched, load_tracklets_from_dir, stitch_results
from polytrack.validation.discovery import discover_verification_rows

HEADER = "nframe, x, y, flower, insect_area, detection_method, confidence"


def _video(root, name, tracks, frames=300, finished=True, read=None):
    """tracks: {track name: (confirmed, [(first frame, last frame, x, flower)])}"""
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "config_copy.yaml").write_text("flower_tracking: {labels: [rose, daisy], classes: [0, 3]}", encoding="utf-8")
    lines = ["filename,verification"]
    for track, (confirmed, pieces) in tracks.items():
        file = f"{folder.name}_{track}.csv"
        where = folder if confirmed else folder / "unverified"
        where.mkdir(exist_ok=True)
        rows = [f"{f},{x + f - a},100,{flower},50,dl,0.9" for a, b, x, flower in pieces for f in range(a, b + 1)]
        (where / file).write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
        lines.append(f"{'' if confirmed else 'unverified/'}{file},{confirmed}")
    (folder / f"{folder.name}_verification_Info.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / f"{folder.name}_flower_positions.csv").write_text("flower_num, species, cx, cy, radius\n1,3.0,1,1,5\n", encoding="utf-8")
    (folder / f"{folder.name}_flower_tracks.csv").write_text("flower_num, species, recorded_positions\n1,d,[[1, 2, 3]]\n", encoding="utf-8")
    if finished:
        (folder / "run_summary.json").write_text(json.dumps({"stats": {
            "frames_read": read or frames, "video_check": {"fps": 10, "frames": frames}}}), encoding="utf-8")
    return folder


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_tables_cover_every_video_and_keep_confirmed_apart(tmp_path):
    _video(tmp_path, "N1/clip_20260512_091530", {
        "blue_bee_1": (True, [(1, 20, 10, None), (21, 50, 30, 1), (51, 60, 70, None)]),
        "fly_2": (False, [(100, 119, 10, 1)])})
    _video(tmp_path, "N2/empty", {})
    _video(tmp_path, "N2/cut", {}, read=100)
    _video(tmp_path, "N2/stopped", {"bee_1": (True, [(1, 50, 1, 1)])}, finished=False)
    done = write_tables(tmp_path)
    assert (done["videos"], done["visits"]) == (4, 2) and (tmp_path / GUIDE_NAME).exists()

    first, second = _read(tmp_path / "visits.csv")
    assert first == {"video": "N1/clip_20260512_091530", "insect": "blue_bee_1", "species": "blue_bee",
                     "confirmed": "yes", "flower": "1", "flower_species": "daisy", "start_s": "2.0", "end_s": "5.0",
                     "seconds": "3.0", "start_time": "2026-05-12T09:15:32", "start_frame": "21", "end_frame": "50"}
    assert (second["insect"], second["confirmed"], second["seconds"]) == ("fly_2", "no", "2.0")

    summary = {(r["video"], r["species"]): r for r in _read(tmp_path / "summary.csv")}
    assert len(summary) == 5
    bee = summary["N1/clip_20260512_091530", "blue_bee"]
    assert (bee["insects"], bee["visits"], bee["visit_seconds"], bee["video_minutes"]) == ("1", "1", "3.0", "0.5")
    fly = summary["N1/clip_20260512_091530", "fly"]
    assert (fly["insects"], fly["insects_unconfirmed"], fly["visits_unconfirmed"]) == ("0", "1", "1")
    empty = summary["N2/empty", ""]
    assert (empty["status"], empty["insects"], empty["visits"]) == ("finished", "0", "0")
    assert summary["N2/cut", ""]["status"] == "incomplete"
    assert (summary["N2/stopped", ""]["status"], summary["N2/stopped", ""]["insects"]) == ("not finished", "")


def test_making_the_tables_twice_gives_the_same(tmp_path):
    _video(tmp_path, "a", {"bee_1": (True, [(1, 30, 1, 1)])})
    write_tables(tmp_path)
    before = (tmp_path / "visits.csv").read_text(encoding="utf-8"), (tmp_path / "summary.csv").read_text(encoding="utf-8")
    for rebuild in (False, True):
        write_tables(tmp_path, rebuild=rebuild)
        assert ((tmp_path / "visits.csv").read_text(encoding="utf-8"), (tmp_path / "summary.csv").read_text(encoding="utf-8")) == before


def test_tracks_of_different_videos_are_never_joined(tmp_path):
    # b's bee starts just where and when a's left off, but in another video.
    _video(tmp_path, "a", {"bee_1": (True, [(10, 39, 100, None)])})
    _video(tmp_path, "b", {"bee_1": (True, [(45, 74, 135, None)])})
    with pytest.raises(ValueError, match="several videos"):
        load_tracklets_from_dir(tmp_path)
    results = stitch_results(tmp_path, StitchConfig())
    assert [(r.folder.name, r.tracks) for r in results] == [("a", 1), ("b", 1)]


def test_a_stitched_insect_is_counted_once_and_restitching_changes_nothing(tmp_path):
    folder = _video(tmp_path, "a", {"bee_1": (True, [(10, 39, 100, 1)]), "bee_2": (True, [(55, 84, 145, 1)])})
    assert write_tables(tmp_path)["visits"] == 2
    for _ in range(3):
        result, = stitch_results(tmp_path, StitchConfig())
        assert (result.tracklets, result.tracks) == (2, 1)
    assert is_stitched(folder, StitchConfig(), {}) and not is_stitched(folder, StitchConfig(jump_distance=1), {})
    write_tables(tmp_path)
    visit, = _read(tmp_path / "visits.csv")                       # one stay across the bridged gap
    assert (visit["insect"], visit["flower"], visit["start_frame"], visit["end_frame"]) == ("bee_1", "1", "10", "84")
    assert _read(tmp_path / "summary.csv")[0]["insects"] == "1"
    assert len(discover_verification_rows(tmp_path)) == 2         # review sees the originals only
    assert len(discover_verification_rows(folder / "stitched")) == 1

    # Settings that no longer join them leave no stale track, and labels stay.
    (folder / "stitched" / "stitched-annotations.csv").write_text("file,label\n", encoding="utf-8")
    result, = stitch_results(tmp_path, StitchConfig(max_gap_frames=2))
    assert result.tracks == 2
    assert {p.name for p in (folder / "stitched").glob("a_bee_*.csv")} == {"a_bee_1.csv", "a_bee_2.csv"}
    assert (folder / "stitched" / "stitched-annotations.csv").exists()


def test_the_stitched_verification_file_is_named_after_the_video(tmp_path):
    folder = _video(tmp_path, "a", {"bee_1": (False, [(10, 39, 100, 1)])})
    stitch_results(tmp_path, StitchConfig())
    assert [p.name for p in (folder / "stitched").glob("*_Info.csv")] == ["a_verification_Info.csv"]


def test_stitching_cannot_overwrite_the_originals(tmp_path):
    _video(tmp_path, "a", {"bee_1": (True, [(10, 39, 100, 1)])})
    with pytest.raises(ValueError, match="folder of their own"):
        stitch_results(tmp_path, StitchConfig(), out=".")


def _joined(tmp_path):
    return _video(tmp_path, "a", {"bee_1": (True, [(10, 39, 100, 1)]), "bee_2": (True, [(55, 84, 145, 1)])})


def test_stitched_tracks_count_only_if_made_from_all_the_tracks_there_are(tmp_path):
    folder = _joined(tmp_path)
    stitch_results(tmp_path, StitchConfig())
    assert write_tables(tmp_path)["visits"] == 1
    third = (folder / "a_bee_1.csv").read_text(encoding="utf-8")                  # as if stitched while still tracking
    (folder / "a_bee_3.csv").write_text(third, encoding="utf-8")
    with open(folder / "a_verification_Info.csv", "a", encoding="utf-8") as f:
        f.write("a_bee_3.csv,True\n")
    write_tables(tmp_path)
    assert _read(tmp_path / "summary.csv")[0]["insects"] == "3"
    assert not is_stitched(folder, StitchConfig(), {})


def test_an_interrupted_stitching_is_ignored_and_can_be_repeated(tmp_path):
    folder = _joined(tmp_path)
    stitch_results(tmp_path, StitchConfig())
    (folder / "stitched" / "a_verification_Info.csv").unlink()    # written last
    write_tables(tmp_path)
    assert _read(tmp_path / "summary.csv")[0]["insects"] == "2"
    assert [r.tracks for r in stitch_results(tmp_path, StitchConfig())] == [1]
    assert not (folder / "stitched" / "stitched").exists()


def test_unfinished_videos_are_not_stitched(tmp_path, capsys):
    _joined(tmp_path)
    folder = _video(tmp_path, "b", {"bee_1": (True, [(10, 39, 100, 1)])}, finished=False)
    assert cli.stitch([str(tmp_path)]) == 0
    assert "1 unfinished video(s) left out" in capsys.readouterr().out and not (folder / "stitched").exists()


def test_tables_follow_changes_in_a_video(tmp_path):
    folder = _joined(tmp_path)
    stitch_results(tmp_path, StitchConfig())
    assert write_tables(tmp_path)["visits"] == 1
    shutil.rmtree(folder / "stitched")
    assert write_tables(tmp_path)["visits"] == 2
    assert not (folder / "visits.csv").exists()                   # nothing in there to edit by mistake


def test_files_polytrack_did_not_make_are_never_replaced(tmp_path):
    (tmp_path / "summary.csv").write_text("mine,1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no Polytrack results"):
        cli.export([str(tmp_path)])
    _joined(tmp_path)
    with pytest.raises(SystemExit, match="not made by Polytrack"):
        cli.export([str(tmp_path)])
    assert (tmp_path / "summary.csv").read_text(encoding="utf-8") == "mine,1\n" and not (tmp_path / "visits.csv").exists()
    assert cli.export([str(tmp_path), "--to", str(tmp_path / "new")]) == 0


def test_a_video_finished_meanwhile_by_another_job_is_not_lost(tmp_path, monkeypatch):
    _joined(tmp_path)
    write, late = tables._write, []

    def slow_write(path, *args):
        if not late:
            late.append(_video(tmp_path, "b", {"bee_1": (True, [(10, 39, 100, 1)])}))
        write(path, *args)

    monkeypatch.setattr(tables, "_write", slow_write)
    write_tables(tmp_path)
    assert [r["video"] for r in _read(tmp_path / "summary.csv")] == ["a", "b"]


def test_one_recording_is_counted_once(tmp_path):
    for name in ("d1", "siteA/d1"):
        folder = _video(tmp_path, name, {"bee_1": (True, [(10, 39, 100, 1)])})
        summary = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))
        summary["video"] = {"size_bytes": 5, "sha256_first_16MB": "x"}
        (folder / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        os.utime(folder / "run_summary.json", (100, 200 if name == "d1" else 100))
    done = write_tables(tmp_path)
    assert done["visits"] == 1 and done["duplicates"] == [("siteA/d1", "d1")]
    assert [r["status"] for r in _read(tmp_path / "summary.csv")] == ["finished", "same video as d1"]
    # The better result counts, whatever its name: here d1 is only a short trial.
    (tmp_path / "d1" / "config_copy.yaml").write_text("source: {start_frame: 200}", encoding="utf-8")
    assert write_tables(tmp_path)["duplicates"] == [("d1", "siteA/d1")]


def test_minutes_start_at_the_start_frame_and_unknown_frame_rates_stay_empty(tmp_path):
    folder = _video(tmp_path, "a", {"bee_1": (True, [(250, 290, 1, 1)])})
    (folder / "config_copy.yaml").write_text("source: {start_frame: 241}", encoding="utf-8")
    other = _video(tmp_path, "b", {"bee_1": (True, [(1, 30, 1, 1)])})
    (other / "run_summary.json").write_text('{"stats": {"frames_read": 300}}', encoding="utf-8")
    write_tables(tmp_path)
    assert [r["video_minutes"] for r in _read(tmp_path / "summary.csv")] == ["0.1", ""]
    visit = _read(tmp_path / "visits.csv")[1]
    assert (visit["seconds"], visit["start_s"], visit["end_frame"]) == ("", "", "30")


def test_exported_tables_beside_the_tracks_are_not_insects(tmp_path):
    folder = _joined(tmp_path)
    (folder / "tracks_units.csv").write_text("track,nframe,x,y\nq,1,2,3\n", encoding="utf-8")
    assert stitch_results(tmp_path, StitchConfig())[0].tracklets == 2


def test_accents_are_marked_for_excel_only_when_there_are_any(tmp_path):
    _joined(tmp_path)
    write_tables(tmp_path)
    assert not (tmp_path / "visits.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    _video(tmp_path, "forêt", {"bee_1": (True, [(10, 39, 100, 1)])})
    write_tables(tmp_path)
    assert (tmp_path / "visits.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    write_tables(tmp_path)                                        # and it still knows its own file


@pytest.mark.parametrize("out", ["unverified", "/tmp/one_place"])
def test_stitched_tracks_cannot_go_where_they_would_replace_others(tmp_path, out):
    for name in "ab":
        _video(tmp_path, name, {"bee_1": (False, [(10, 39, 100, 1)])})
    with pytest.raises(ValueError):
        stitch_results(tmp_path, StitchConfig(), out=out)


def test_stitching_again_after_a_rerun_keeps_the_carried_labels(tmp_path):
    folder = _joined(tmp_path)
    (folder / "stitched").mkdir()
    labels = folder / "stitched" / "stitched-annotations.csv"
    labels.write_text("file,label\n", encoding="utf-8")
    assert cli.stitch([str(tmp_path)]) == 0 and labels.exists() and is_stitched(folder, StitchConfig(), {})


def test_one_video_that_cannot_be_stitched_does_not_stop_the_others(tmp_path, capsys):
    folder = _joined(tmp_path)
    (folder / "stitched").mkdir()
    (folder / "stitched" / "mine.csv").write_text("x\n", encoding="utf-8")
    _video(tmp_path, "b", {"bee_1": (True, [(10, 39, 100, 1)])})
    assert cli.stitch([str(tmp_path)]) == 1
    out = capsys.readouterr()
    assert "a was not stitched" in out.err and "1 video(s): 1 tracks became 1" in out.out


def test_a_confirmation_made_later_counts_and_survives_stitching(tmp_path):
    folder = _video(tmp_path, "a", {"bee_1": (True, [(10, 39, 100, 1)]), "fly_2": (True, [(100, 139, 10, 1)])})
    info = folder / "a_verification_Info.csv"
    info.write_text(info.read_text(encoding="utf-8").replace("a_fly_2.csv,True", "a_fly_2.csv,False"), encoding="utf-8")
    stitch_results(tmp_path, StitchConfig())
    write_tables(tmp_path)
    assert [(r["species"], r["insects"]) for r in _read(tmp_path / "summary.csv")] == [("bee", "1"), ("fly", "0")]
    info.write_text(info.read_text(encoding="utf-8").replace("a_fly_2.csv,False", "a_fly_2.csv,True"), encoding="utf-8")
    for again in (False, True):
        if again:
            stitch_results(tmp_path, StitchConfig())
            assert is_stitched(folder, StitchConfig(), {})
        write_tables(tmp_path)
        assert [r["insects"] for r in _read(tmp_path / "summary.csv")] == ["1", "1"]


def test_each_video_is_worked_out_once(tmp_path, monkeypatch):
    folder = _joined(tmp_path)
    calls, real = [], tables._tracks
    monkeypatch.setattr(tables, "_tracks", lambda f: calls.append(f) or real(f))
    write_tables(folder, rebuild=True)                            # tables written into the video's own folder
    assert len(calls) == 1
    running = _video(tmp_path, "b", {}, finished=False)
    write = tables._write
    monkeypatch.setattr(tables, "_write", lambda *a: ((running / "b_bee_9.csv").write_text(str(len(calls)), encoding="utf-8"), write(*a)))
    write_tables(tmp_path, rebuild=True)
    assert len(calls) == 2


def test_names_with_accents_survive_where_utf8_is_not_the_default(tmp_path):
    """As on Windows: a stitched video named with an accent lost all its visits."""
    _video(tmp_path, "forêt", {"bee_1": (True, [(10, 39, 100, 1)]), "bee_2": (True, [(45, 80, 102, 1)])})
    code = ("import sys; from pathlib import Path; from polytrack import cli; from polytrack.tables import write_tables;"
            "assert cli.stitch(sys.argv[1:]) == 0; print(write_tables(Path(sys.argv[1]))['visits'])")
    env = {**os.environ, "PYTHONUTF8": "0", "LC_ALL": "en_US.ISO8859-1"}
    probe = "import codecs, locale; print(codecs.lookup(locale.getpreferredencoding(False)).name)"
    if subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env).stdout.strip() in (
            "utf-8", "ascii"):
        pytest.skip("this computer has no other encoding to try (Windows always does)")
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, timeout=120, env=env)
    assert r.returncode == 0, r.stderr[-1500:]
    assert r.stdout.split()[-1] == b"2"


def test_every_text_file_is_opened_with_its_encoding_named():
    """Without one, Windows uses another encoding than a Mac or Linux."""
    missing = []
    for path in Path(cli.__file__).parent.rglob("*.py"):
        for call in ast.walk(ast.parse(path.read_bytes())):
            if not isinstance(call, ast.Call) or any(k.arg == "encoding" for k in call.keywords):
                continue
            name = getattr(call.func, "id", None) or getattr(call.func, "attr", None)
            mode = call.args[1].value if len(call.args) > 1 and isinstance(call.args[1], ast.Constant) else ""
            plain_open = isinstance(call.func, ast.Name) and name == "open" and "b" not in str(mode)
            if plain_open or name in ("read_text", "write_text"):
                missing.append(f"{path.name}:{call.lineno}")
    assert not missing
