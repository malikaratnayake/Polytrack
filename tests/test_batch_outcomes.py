"""A batch says truthfully how every video ended, in words and in its exit code."""
import pytest
from batch_helpers import make_clip, make_config, run


def test_one_bad_video_is_reported_and_the_others_are_done(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    make_clip(src / "a.MP4")
    (src / "b.mp4").write_bytes(b"not a video")
    make_clip(src / "c.avi")
    make_clip(src / "c.mp4")
    old = out / "Polytrack" / "b"
    old.mkdir(parents=True)
    (old / "precious.csv").write_text("x", encoding="utf-8")
    cfg = make_config(tmp_path, src, out)

    r = run(cfg, "--override-output")
    assert r.returncode == 1, r.stderr[-2000:]
    assert "3 done, 1 failed" in r.stdout and "FAILED: b.mp4" in r.stdout
    assert (old / "precious.csv").exists()                       # checked before anything is replaced
    root = out / "Polytrack"
    assert {p.name for p in root.iterdir() if p.is_dir()} == {"a", "b", "c_avi", "c_mp4"}
    assert all((root / n / "run_summary.json").exists() for n in ("a", "c_avi", "c_mp4"))

    # Resuming skips what is finished, says so, and notices changed settings.
    (src / "b.mp4").unlink()
    r = run(make_config(tmp_path, src, out, iou_threshold=0.123), "--skip-existing")
    assert r.returncode == 0 and "3 skipped" in r.stdout and "different settings" in r.stdout


def test_a_video_that_cannot_be_read_to_its_end_is_incomplete(tmp_path):
    video = make_clip(tmp_path / "in" / "a.avi", frames=200)
    data = video.read_bytes()
    video.write_bytes(data[:len(data) * 6 // 10])
    r = run(make_config(tmp_path, video, tmp_path / "out"))
    assert r.returncode in (0, 1)
    assert "INCOMPLETE: a.avi" in r.stdout or "FAILED: a.avi" in r.stdout, r.stdout


def test_existing_results_without_a_terminal_to_ask(tmp_path):
    video = make_clip(tmp_path / "in" / "a.mp4")
    keep = tmp_path / "out" / "Polytrack" / "a" / "keep.csv"
    keep.parent.mkdir(parents=True)
    keep.write_text("x", encoding="utf-8")
    r = run(make_config(tmp_path, video, tmp_path / "out"))
    assert r.returncode == 1 and "--skip-existing" in r.stdout and keep.exists()
    assert "Traceback" not in r.stderr


def test_start_frame_past_the_end(tmp_path):
    video = make_clip(tmp_path / "in" / "a.mp4")
    r = run(make_config(tmp_path, video, tmp_path / "out"), "--start-frame", 5000)
    assert r.returncode == 1 and "past the end of the video" in r.stdout


@pytest.mark.parametrize("break_it, message", [
    (lambda t, c: (c, "--input-dir", t / "empty"), "No videos found"),
    (lambda t, c: (t / "missing.yaml",), "Cannot open the config file"),
    (lambda t, c: (t / "half.yaml",), "not a complete Polytrack config"),
    (lambda t, c: (c, "--output-dir", "REPLACE_WITH_OUTPUT_DIRECTORY"), "Choose where to save"),
])
def test_a_setup_mistake_gives_a_plain_message_and_exit_code_2(tmp_path, break_it, message):
    (tmp_path / "empty").mkdir()
    (tmp_path / "half.yaml").write_text("output: {}\n", encoding="utf-8")
    cfg = make_config(tmp_path, make_clip(tmp_path / "in" / "a.mp4", frames=5), tmp_path / "out")
    r = run(*break_it(tmp_path, cfg))
    assert r.returncode == 2 and message in r.stderr and "Traceback" not in r.stderr
