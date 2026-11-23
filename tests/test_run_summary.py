from polytrack.run_summary import health_flags


def test_flags_cover_the_obvious_failures():
    assert "no tracks were saved" in health_flags({"frames_processed": 100, "tracks_saved": 0})
    assert any("90%" in f for f in health_flags(
        {"frames_processed": 100, "tracks_saved": 1, "dl_calls": 95, "dl_enabled": True}))
    assert any("wind" in f for f in health_flags(
        {"frames_processed": 100, "tracks_saved": 1, "wind_mode_frames": 40}))
    assert health_flags({"frames_processed": 100, "tracks_saved": 2, "dl_calls": 10, "dl_enabled": True}) == []


# --- provenance: which code and which settings produced a run (audit A2, A17) ---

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
    (pkg / "a.py").write_text("x = 1\n")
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
    (pkg / "a.py").write_text("x = 2\n")
    assert git_info(repo, pkg)["git_dirty"] is True
    _git(repo, "checkout", "--", ".")
    assert git_info(repo, pkg)["git_dirty"] is False
    (pkg / "new_module.py").write_text("y = 1\n")     # an untracked source file changes the code too
    assert git_info(repo, pkg)["git_dirty"] is True


@needs_git
def test_git_info_ignores_changes_outside_the_package(tmp_path):
    repo, pkg = _make_repo(tmp_path)
    (repo / "notes.txt").write_text("not code\n")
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
    (repo / ".git" / "HEAD").write_text(expected + "\n")   # detached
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
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text("y = 2\n")
    first, count = code_fingerprint(tmp_path)
    assert count == 2 and len(first) == 16
    assert code_fingerprint(tmp_path)[0] == first

    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.cpython-311.py").write_text("junk\n")
    (tmp_path / "notes.md").write_text("docs\n")
    assert code_fingerprint(tmp_path)[0] == first

    (tmp_path / "a.py").write_text("x = 2\n")
    assert code_fingerprint(tmp_path)[0] != first
    assert code_fingerprint(tmp_path / "nothing") == (None, 0)


def test_the_two_version_strings_agree():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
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
    (out / "config_copy.yaml").write_text("insect_tracking: {}\n")
    (tmp_path / "Polytrack" / "config_copy.yaml").write_text("someone else's config\n")   # the old shared file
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
