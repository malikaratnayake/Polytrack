from polytrack.flower_registry import FlowerRegistry, build_registry


def _f(num, x, y, r=15.0):
    return {"flower_num": num, "cx": x, "cy": y, "radius": r}


def test_same_flowers_keep_their_site_id_even_when_renumbered():
    reg = FlowerRegistry(match_distance=30)
    first = reg.add_video("v1", [_f(1, 100, 100), _f(2, 300, 200)])
    second = reg.add_video("v2", [_f(1, 303, 198), _f(2, 102, 99), _f(3, 500, 50)])    # swapped numbers, one new
    assert first == {"1": 1, "2": 2}
    assert second == {"1": 2, "2": 1, "3": 3}
    assert len(reg.flowers) == 3


def test_matching_is_one_to_one_and_positions_average():
    reg = FlowerRegistry(match_distance=40)
    reg.add_video("v1", [_f(1, 100, 100)])
    out = reg.add_video("v2", [_f(1, 110, 100), _f(2, 112, 100)])     # two detections near one known flower
    assert sorted(out.values()) == [1, 2]                              # only one can claim flower 1
    assert reg.flowers[0]["n"] == 2 and 100 < reg.flowers[0]["cx"] < 112


def test_registry_from_run_folders_writes_both_tables(tmp_path):
    for name, rows in (("cam_20260512_090000", "1,flower,100,100,15\n2,flower,300,200,15\n"),
                       ("cam_20260512_100000", "1,flower,101,100,15\n")):
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        (d / f"{name}_flower_positions.csv").write_text("flower_num, species, cx, cy, radius\n" + rows, encoding="utf-8")
    reg = build_registry(tmp_path / "runs")
    reg.write(tmp_path / "out")
    sites = (tmp_path / "out" / "site_flowers.csv").read_text(encoding="utf-8").splitlines()
    assert len(sites) == 3 and sites[1].endswith(",2")                 # flower 1 seen in 2 videos
    assert len((tmp_path / "out" / "flower_map.csv").read_text(encoding="utf-8").splitlines()) == 4
