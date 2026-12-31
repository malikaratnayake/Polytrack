from polytrack.run_summary import health_flags


def test_flags_cover_the_obvious_failures():
    assert "no tracks were saved" in health_flags({"frames_processed": 100, "tracks_saved": 0})
    # DL runs on nearly every frame in a normal run, so that alone is not flagged.
    assert health_flags({"frames_processed": 100, "tracks_saved": 1, "dl_calls": 99, "dl_enabled": True}) == []
    assert any("wind" in f for f in health_flags(
        {"frames_processed": 100, "tracks_saved": 1, "wind_mode_frames": 40}))
    assert health_flags({"frames_processed": 100, "tracks_saved": 2, "dl_calls": 10, "dl_enabled": True}) == []


# --- provenance: which code and which settings produced a run ---

import shutil
import subprocess
from pathlib import Path

import pytest

import polytrack
from polytrack import run_summary
from polytrack.run_summary import (build_run_summary, code_fingerprint, code_flags,
                                   config_settings_sha256, git_info)

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(repo), *args],
                   check=True, capture_output=True)


def _make_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    pkg = repo / "src" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "symbolic-ref", "HEAD", "refs/heads/testbranch")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")
    return repo, pkg


@needs_git
def test_git_info_reports_commit_branch_and_a_clean_tree(tmp_path):
    repo, pkg = _make_repo(tmp_path)
    info = git_info(repo, pkg)
    assert info["git_branch"] == "testbranch"
    assert len(info["git_commit"]) == run_summary.COMMIT_CHARS
    assert info["git_dirty"] is False


@needs_git
def test_git_info_flags_edits_and_new_files_under_the_package(tmp_path):
    repo, pkg = _make_repo(tmp_path)
    (pkg / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert git_info(repo, pkg)["git_dirty"] is True
    _git(repo, "checkout", "--", ".")
    assert git_info(repo, pkg)["git_dirty"] is False
    (pkg / "new_module.py").write_text("y = 1\n", encoding="utf-8")     # an untracked source file changes the code too
    assert git_info(repo, pkg)["git_dirty"] is True


@needs_git
def test_git_info_ignores_changes_outside_the_package(tmp_path):
    repo, pkg = _make_repo(tmp_path)
    (repo / "notes.txt").write_text("not code\n", encoding="utf-8")
    assert git_info(repo, pkg)["git_dirty"] is False


@needs_git
def test_commit_is_still_found_when_the_git_command_does_not_work(tmp_path, monkeypatch):
    """The cluster summaries all had git_commit null. Reading .git directly
    needs no git binary and no ownership check."""
    repo, pkg = _make_repo(tmp_path)
    expected = git_info(repo, pkg)
    monkeypatch.setattr(run_summary, "_run_git", lambda *a, **k: None)
    info = git_info(repo, pkg)
    assert info["git_commit"] == expected["git_commit"]
    assert info["git_branch"] == "testbranch"
    assert info["git_dirty"] is None            # cannot be told without git


@needs_git
def test_commit_is_found_from_packed_refs_and_detached_heads(tmp_path, monkeypatch):
    repo, pkg = _make_repo(tmp_path)
    expected = git_info(repo, pkg)["git_commit"]
    _git(repo, "pack-refs", "--all")
    assert not (repo / ".git" / "refs" / "heads" / "testbranch").exists()
    monkeypatch.setattr(run_summary, "_run_git", lambda *a, **k: None)
    assert git_info(repo, pkg)["git_commit"] == expected
    (repo / ".git" / "HEAD").write_text(expected + "\n", encoding="utf-8")   # detached
    detached = git_info(repo, pkg)
    assert detached["git_commit"] == expected and detached["git_branch"] is None


def test_git_info_is_all_none_without_a_repository(tmp_path):
    assert git_info(None) == {"git_commit": None, "git_branch": None, "git_dirty": None}
    assert git_info(tmp_path / "nowhere") == {"git_commit": None, "git_branch": None, "git_dirty": None}


def test_code_flags_name_the_two_provenance_problems():
    assert code_flags({"git_commit": "abc", "git_dirty": False}) == []
    assert any("unknown" in f for f in code_flags({"git_commit": None, "git_dirty": None}))
    assert any("uncommitted" in f for f in code_flags({"git_commit": "abc", "git_dirty": True}))


def test_code_fingerprint_follows_the_source_and_nothing_else(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text("y = 2\n", encoding="utf-8")
    first, count = code_fingerprint(tmp_path)
    assert count == 2 and len(first) == 16
    assert code_fingerprint(tmp_path)[0] == first

    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.cpython-311.py").write_text("junk\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("docs\n", encoding="utf-8")
    assert code_fingerprint(tmp_path)[0] == first

    (tmp_path / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert code_fingerprint(tmp_path)[0] != first
    assert code_fingerprint(tmp_path / "nothing") == (None, 0)


def test_the_two_version_strings_agree():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    declared = next(line.split("=", 1)[1].strip().strip('"') for line in text.splitlines()
                    if line.startswith("version"))
    assert polytrack.__version__ == declared


def test_settings_hash_ignores_the_paths_that_differ_per_video():
    base = {"directories": {"source": "/v/one.mp4"}, "insect_tracking": {"min_track_length": 10}}
    other_video = {"directories": {"source": "/v/two.mp4"}, "insect_tracking": {"min_track_length": 10}}
    other_setting = {"directories": {"source": "/v/one.mp4"}, "insect_tracking": {"min_track_length": 12}}
    assert config_settings_sha256(base) == config_settings_sha256(other_video)
    assert config_settings_sha256(base) != config_settings_sha256(other_setting)


def test_build_run_summary_records_code_and_the_per_video_config(tmp_path):
    out = tmp_path / "Polytrack" / "clip"
    out.mkdir(parents=True)
    (out / "config_copy.yaml").write_text("insect_tracking: {}\n", encoding="utf-8")
    (tmp_path / "Polytrack" / "config_copy.yaml").write_text("someone else's config\n", encoding="utf-8")   # the old shared file
    summary = build_run_summary(video_source=str(tmp_path / "clip.mp4"), output_directory=str(out),
                                stats={"frames_processed": 10, "tracks_saved": 1},
                                config_settings_hash="abcd1234abcd1234")
    assert summary["polytrack_version"] == polytrack.__version__
    assert summary["code_sha256"] and summary["code_files"] > 20
    assert Path(summary["code_dir"]).name == "polytrack"
    assert {"git_commit", "git_branch", "git_dirty"} <= set(summary)
    assert summary["config_settings_sha256"] == "abcd1234abcd1234"
    assert summary["config_copy_sha256"] == run_summary._sha256(out / "config_copy.yaml")
    assert summary["flags"] == []          # provenance warnings are logged, not run-health flags


# --- the end of the video, and the pre-run check's off-by-one ---

CUT = "frame 26549 of 26550 cannot be read: the file may be cut short"


def _stats(**kw):
    base = {"frames_processed": 26550, "tracks_saved": 5,
            "video_check": {"issues": [CUT], "frames": 26550}}
    base.update(kw)
    return base


def test_a_cut_short_warning_is_dropped_when_the_run_reached_the_end():
    assert health_flags(_stats(frames_read=26550, frames_expected=26550)) == []
    assert health_flags(_stats(frames_read=26549, frames_expected=26550)) == []


def test_a_cut_short_warning_stays_when_the_run_did_not_reach_the_end():
    flags = health_flags(_stats(frames_read=12000, frames_expected=26550))
    assert any("cut short" in f for f in flags)
    assert any("reading stopped at frame 12000 of 26550" in f for f in flags)


def test_the_warning_stays_when_the_run_did_not_record_where_it_stopped():
    """Older summaries and interrupted runs have no frames_read."""
    assert any("cut short" in f for f in health_flags(_stats()))


def test_a_read_failure_is_flagged_even_without_a_preflight_issue():
    flags = health_flags({"frames_processed": 100, "tracks_saved": 1, "frames_read": 100,
                          "frames_expected": 2000, "video_check": {"issues": [], "frames": 2000}})
    assert any("reading stopped at frame 100 of 2000" in f for f in flags)


def test_a_frame_count_that_is_a_few_frames_off_is_not_flagged():
    assert health_flags({"frames_processed": 1998, "tracks_saved": 1, "frames_read": 1998,
                         "frames_expected": 2000, "video_check": {"issues": [], "frames": 2000}}) == []


# --- commit from the environment when the code has no .git ---

def test_git_info_uses_the_environment_when_git_cannot_tell(tmp_path, monkeypatch):
    monkeypatch.setenv("POLYTRACK_GIT_COMMIT", "0123456789abcdef0123")
    monkeypatch.setenv("POLYTRACK_GIT_BRANCH", "v6.1")
    monkeypatch.setenv("POLYTRACK_GIT_DIRTY", "1")
    info = git_info(tmp_path / "no_repo_here")
    assert info["git_commit"] == "0123456789abcdef0123"[:run_summary.COMMIT_CHARS]
    assert info["git_branch"] == "v6.1" and info["git_dirty"] is True
    assert code_flags(info | {}) == ["code has uncommitted changes under src/polytrack, so git_commit alone "
                                     "does not reproduce this run (code_sha256 identifies the code that ran)"]


def test_the_environment_never_replaces_what_git_found(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repo, pkg = _make_repo(tmp_path)
    real = git_info(repo, pkg)["git_commit"]
    monkeypatch.setenv("POLYTRACK_GIT_COMMIT", "ffffffffffffffffffff")
    assert git_info(repo, pkg)["git_commit"] == real


def test_without_the_variables_the_info_stays_empty(monkeypatch, tmp_path):
    for name in ("POLYTRACK_GIT_COMMIT", "POLYTRACK_GIT_BRANCH", "POLYTRACK_GIT_DIRTY"):
        monkeypatch.delenv(name, raising=False)
    assert git_info(None) == {"git_commit": None, "git_branch": None, "git_dirty": None}


# --- when is a video's output folder finished? ---

from polytrack.run_summary import (INTERRUPTED_FILENAME, SUMMARY_FILENAME, mark_interrupted,
                                   output_is_finished)


def test_a_folder_with_a_run_summary_is_finished(tmp_path):
    (tmp_path / SUMMARY_FILENAME).write_text("{}", encoding="utf-8")
    assert output_is_finished(tmp_path)


def test_a_folder_without_a_summary_or_plot_is_not_finished(tmp_path):
    (tmp_path / "clip_bee_1.csv").write_text("nframe,x,y\n", encoding="utf-8")
    assert not output_is_finished(tmp_path)
    assert not output_is_finished(tmp_path / "missing")


def test_a_folder_from_before_run_summary_existed_counts_by_its_track_plot(tmp_path):
    (tmp_path / "clip-track_plot.jpg").write_bytes(b"x")
    assert output_is_finished(tmp_path)


def test_an_interrupted_run_is_never_finished(tmp_path):
    (tmp_path / "clip-track_plot.jpg").write_bytes(b"x")       # an interrupt still draws the plot
    (tmp_path / SUMMARY_FILENAME).write_text("{}", encoding="utf-8")
    mark_interrupted(tmp_path, "stopped at frame 10 of 100")
    assert (tmp_path / INTERRUPTED_FILENAME).read_text(encoding="utf-8").strip().endswith("stopped at frame 10 of 100")
    assert not output_is_finished(tmp_path)


def test_mark_interrupted_never_raises(tmp_path):
    mark_interrupted(tmp_path / "does" / "not" / "exist", "x")
