import json

from polytrack.validation.compare import compare_runs, format_report, summarise_run


def _run(folder, tracks, summary=None):
    """tracks: {name: [(frame, x, y), ...]}"""
    folder.mkdir(parents=True)
    info = ["filename,verification,confidence,track_length,detected_frames,distance,displacement,dl_confirmed_ratio,"
            "trait_score,trait_label,confidence_mean,confidence_median,dl_detection_count,dl_attempts,dl_hits"]
    for name, pts in tracks.items():
        (folder / f"{name}.csv").write_text("nframe,x,y,flower,insect_area,detection_method,confidence\n"
                                            + "".join(f"{f},{x},{y},,50,fgbg,\n" for f, x, y in pts), encoding="utf-8")
        info.append(f"{name}.csv,True,0.9,{len(pts)},{len(pts)},10,10,0.5,,,0.9,0.9,3,10,4")
    (folder / f"{folder.name}_verification_Info.csv").write_text("\n".join(info) + "\n", encoding="utf-8")
    if summary:
        (folder / "run_summary.json").write_text(json.dumps({"stats": summary}), encoding="utf-8")
    return folder


def test_summary_reads_tracks_and_run_stats(tmp_path):
    a = _run(tmp_path / "a", {"t1": [(i, 10 + i, 5) for i in range(20)]},
             {"frames_processed": 2000, "dl_calls": 500, "duration_seconds": 12.0})
    s = summarise_run(a)
    assert s["tracks"] == 1 and s["verified"] == 1 and s["median_track_length"] == 20
    assert s["dl_attempts"] == 10 and s["dl_calls_per_1000_frames"] == 250.0


def test_comparison_reports_deltas_and_path_agreement(tmp_path):
    line = lambda n, y=5: [(i, 10 + 3 * i, y) for i in range(n)]
    a = _run(tmp_path / "a", {"t1": line(30)}, {"frames_processed": 1000, "dl_calls": 800})
    b = _run(tmp_path / "b", {"t1": line(30), "ghost": line(10, y=200)}, {"frames_processed": 1000, "dl_calls": 200})
    r = compare_runs(a, b)
    assert r["delta_b_minus_a"]["tracks"] == 1
    assert r["delta_b_minus_a"]["dl_calls_per_1000_frames"] == -600.0
    assert r["agreement"]["recall"] == 1.0 and 0.7 < r["agreement"]["precision"] < 0.8
    text = format_report(r, "v5.2", "v6.0")
    assert "dl_calls_per_1000_frames" in text and "v6.0 covers 100%" in text
