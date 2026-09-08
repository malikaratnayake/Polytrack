from polytrack.main import map_annotations_to_videos


def _videos(prefix, start, end):
    return [f"{prefix}{i:03d}.mp4" for i in range(start, end + 1)]


def test_spec_example_three_annotations():
    videos = _videos("FILENAME", 1, 100)
    annotations = ["FILENAME010.txt", "FILENAME030.txt", "FILENAME070.txt"]

    mapping = map_annotations_to_videos(videos, annotations)

    for i in range(1, 30):
        assert mapping[f"FILENAME{i:03d}.mp4"] == "FILENAME010.txt"
    for i in range(30, 70):
        assert mapping[f"FILENAME{i:03d}.mp4"] == "FILENAME030.txt"
    for i in range(70, 101):
        assert mapping[f"FILENAME{i:03d}.mp4"] == "FILENAME070.txt"


def test_videos_before_first_annotation_use_first_annotation():
    videos = ["FILENAME001.mp4", "FILENAME005.mp4", "FILENAME009.mp4"]
    annotations = ["FILENAME010.txt", "FILENAME050.txt"]

    mapping = map_annotations_to_videos(videos, annotations)

    assert all(v == "FILENAME010.txt" for v in mapping.values())


def test_single_annotation_covers_all_videos():
    videos = _videos("FILENAME", 1, 20)
    annotations = ["FILENAME005.txt"]

    mapping = map_annotations_to_videos(videos, annotations)

    assert all(v == "FILENAME005.txt" for v in mapping.values())


def test_exact_boundary_video_uses_its_own_annotation():
    videos = ["FILENAME029.mp4", "FILENAME030.mp4", "FILENAME031.mp4"]
    annotations = ["FILENAME010.txt", "FILENAME030.txt"]

    mapping = map_annotations_to_videos(videos, annotations)

    assert mapping["FILENAME029.mp4"] == "FILENAME010.txt"
    assert mapping["FILENAME030.mp4"] == "FILENAME030.txt"
    assert mapping["FILENAME031.mp4"] == "FILENAME030.txt"


def test_mapping_is_order_independent_on_input_lists():
    videos = ["FILENAME070.mp4", "FILENAME001.mp4", "FILENAME050.mp4"]
    annotations = ["FILENAME070.txt", "FILENAME010.txt"]

    mapping = map_annotations_to_videos(videos, annotations)

    assert mapping["FILENAME001.mp4"] == "FILENAME010.txt"
    assert mapping["FILENAME050.mp4"] == "FILENAME010.txt"
    assert mapping["FILENAME070.mp4"] == "FILENAME070.txt"
