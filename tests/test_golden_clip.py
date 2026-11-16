"""
End-to-end regression test (report item 7): a synthetic clip with one dark
insect-sized disc crossing a textured static background is run through the
real CLI with FGBG only, and the saved path is compared with the known
ground truth. Needs no model weights and runs in a couple of seconds.
"""
import json
import subprocess
import sys

import cv2
import numpy as np
import pytest
import yaml
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIRST_MOVING_FRAME = 30   # 0-based; the CSV is 1-indexed
N_FRAMES = 150


def _truth(i):
    return 60 + 3 * (i - FIRST_MOVING_FRAME), 135 + int(30 * np.sin((i - FIRST_MOVING_FRAME) / 15))


def _make_clip(path: Path) -> None:
    rng = np.random.default_rng(0)
    bg = cv2.GaussianBlur(rng.normal(120, 6, (270, 480)).clip(0, 255).astype(np.uint8), (0, 0), 2)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (480, 270), True)
    for i in range(N_FRAMES):
        frame = bg.copy()
        if i >= FIRST_MOVING_FRAME:
            cv2.circle(frame, _truth(i), 9, 30, -1)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()


@pytest.fixture(scope="module")
def golden_run(tmp_path_factory):
    work = tmp_path_factory.mktemp("golden")
    clip = work / "clip.mp4"
    _make_clip(clip)
    cfg = yaml.safe_load((REPO_ROOT / "config" / "default.yaml").read_text())
    cfg["directories"] = {"source": str(clip), "output": str(work / "out")}
    cfg["insect_tracking"]["detectors"] = ["fgbg_detection"]
    cfg["output"].update(save=False, save_insect_snapshots=False, resolution=[480, 270])
    cfg_path = work / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    result = subprocess.run([sys.executable, "-m", "polytrack.main", "--config", str(cfg_path)],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    return work / "out" / "Polytrack" / "clip"


def _track_rows(run_dir: Path) -> np.ndarray:
    files = [p for p in run_dir.rglob("clip_insect_*.csv") if "post_processed" not in p.name]
    assert len(files) == 1, f"expected exactly one track, got {len(files)}"
    import pandas as pd
    df = pd.read_csv(files[0], skipinitialspace=True)
    return df


def test_golden_path_matches_truth(golden_run):
    df = _track_rows(golden_run)
    assert len(df) >= 110                       # truth is 120 moving frames
    errors = []
    for _, row in df.iterrows():
        tx, ty = _truth(int(row["nframe"]) - 1)
        errors.append(np.hypot(row["x"] - tx, row["y"] - ty))
    assert np.mean(errors) < 4.0
    assert max(errors) < 12.0


def test_fgbg_only_run_reports_no_dl_hits(golden_run):
    df = _track_rows(golden_run)
    assert set(df["detection_method"]) == {"fgbg"}   # B16


def test_run_summary_is_written_and_healthy(golden_run):
    summary = json.loads((golden_run / "run_summary.json").read_text())
    assert summary["stats"]["frames_processed"] == N_FRAMES
    assert summary["stats"]["tracks_saved"] == 1
    assert summary["stats"]["dl_calls"] == 0
    assert summary["video"]["sha256_first_16MB"]
    assert summary["flags"] == []


def test_replayed_detections_reproduce_the_live_run(golden_run, tmp_path):
    """Report item 9: a run replayed from recorded detections must write the
    same track as the live run, with no detection work."""
    work = golden_run.parents[2]
    cache_dir = tmp_path / "cache"
    cfg = work / "cfg.yaml"
    base = yaml.safe_load(cfg.read_text())

    def run(flag, out_name):
        conf = dict(base)
        conf["directories"] = {"source": base["directories"]["source"], "output": str(tmp_path / out_name)}
        path = tmp_path / f"{out_name}.yaml"
        path.write_text(yaml.safe_dump(conf))
        result = subprocess.run([sys.executable, "-m", "polytrack.main", "--config", str(path),
                                 flag, str(cache_dir)], capture_output=True, text=True, timeout=300)
        assert result.returncode == 0, result.stderr[-2000:]
        return tmp_path / out_name / "Polytrack" / "clip"

    recorded = run("--record-detections", "rec")
    assert (cache_dir / "clip.detcache.npz").exists()
    replayed = run("--replay-detections", "rep")

    live, again = _track_rows(golden_run), _track_rows(replayed)
    assert list(live[["nframe", "x", "y"]].itertuples(index=False)) == \
           list(again[["nframe", "x", "y"]].itertuples(index=False))
    summary = json.loads((replayed / "run_summary.json").read_text())
    assert summary["stats"]["cache_mode"] == "replay" and summary["stats"]["cache_misses"] == 0


def _make_half_clip(path: Path) -> None:
    """The golden clip rendered at half size (240x135) with a smaller insect
    (a radius-4 disc, 8 px across): small enough that the unscaled
    21 px majority window erases it, as it would a real insect in a
    low-resolution video."""
    rng = np.random.default_rng(0)
    bg = cv2.GaussianBlur(rng.normal(120, 6, (270, 480)).clip(0, 255).astype(np.uint8), (0, 0), 2)
    bg = cv2.resize(bg, (240, 135), interpolation=cv2.INTER_AREA)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (240, 135), True)
    for i in range(N_FRAMES):
        frame = bg.copy()
        if i >= FIRST_MOVING_FRAME:
            x, y = _truth(i)
            cv2.circle(frame, (x // 2, y // 2), 4, 30, -1)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()


def _run_half(tmp_path, name, reference_width):
    clip = tmp_path / name / "clip.mp4"
    clip.parent.mkdir()
    _make_half_clip(clip)
    base = yaml.safe_load((tmp_path.parent / "cfg_base.yaml").read_text())
    base["directories"] = {"source": str(clip), "output": str(tmp_path / name / "out")}
    if reference_width:
        base["insect_tracking"]["reference_width"] = reference_width
    base["output"]["resolution"] = [240, 135]
    cfg = tmp_path / name / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(base))
    result = subprocess.run([sys.executable, "-m", "polytrack.main", "--config", str(cfg)],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    return tmp_path / name / "out" / "Polytrack" / "clip"


def test_half_resolution_clip_tracks_agree_when_reference_width_is_set(golden_run, tmp_path):
    """Phase 3 gate: same config, half the resolution, small insect -> the
    same path (in full-resolution pixels) once reference_width tells
    Polytrack the scale; without it the insect is lost."""
    (tmp_path.parent / "cfg_base.yaml").write_text((golden_run.parents[2] / "cfg.yaml").read_text())

    unscaled = _run_half(tmp_path, "unscaled", None)
    assert not list(unscaled.rglob("clip_insect_*.csv")), "premise: the unscaled run loses this insect"

    scaled = _run_half(tmp_path, "scaled", 480)
    assert (tmp_path / "scaled" / "out" / "Polytrack" / "config_scaled.yaml").exists()
    df = _track_rows(scaled)
    assert len(df) >= 100
    errors = [np.hypot(2 * r.x - _truth(int(r.nframe) - 1)[0], 2 * r.y - _truth(int(r.nframe) - 1)[1])
              for r in df.itertuples()]
    assert np.mean(errors) < 8.0     # half-res pixels are 2 full-res pixels wide
