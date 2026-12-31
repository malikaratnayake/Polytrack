import math

import pytest

from polytrack.phenology import build_phenology, summarise_positions


def _write(folder, radii):
    folder.mkdir(parents=True)
    path = folder / f"{folder.name}_flower_positions.csv"
    path.write_text("flower_num, species, cx, cy, radius\n"
                    + "".join(f"{i},flower,10,10,{r}\n" for i, r in enumerate(radii)), encoding="utf-8")
    return path


def test_summary_counts_flowers_and_sums_area(tmp_path):
    p = _write(tmp_path / "a", [10, 20])
    s = summarise_positions(p)
    assert s["flowers"] == 2 and s["mean_radius_px"] == 15.0
    assert s["total_area_px2"] == pytest.approx(math.pi * 500, abs=0.1)


def test_videos_are_ordered_by_start_time_and_untimed_ones_go_last(tmp_path):
    _write(tmp_path / "cam_20260512_140000", [12] * 3)
    _write(tmp_path / "cam_20260512_090000", [12] * 5)
    _write(tmp_path / "mystery", [12])
    rows = build_phenology(tmp_path)
    assert [r["flowers"] for r in rows] == [5, 3, 1]
    assert rows[0]["start_time"].startswith("2026-05-12T09:00")


def test_empty_file_is_zero_not_a_crash(tmp_path):
    p = _write(tmp_path / "e", [])
    assert summarise_positions(p) == {"flowers": 0, "mean_radius_px": None, "total_area_px2": 0.0}
