"""
Verifies TracknRecord's start_frame option: seeking the capture to the right
position, and driving nframe/mapped_frame_num from that position onward
instead of from 1.
"""

import cv2
import numpy as np
import pytest

from polytrack.main import TracknRecord

FRAME_SIZE = (8, 8)  # (h, w)
TOTAL_FRAMES = 5


def _make_video(path) -> None:
    # Widely-spaced fill values (0, 50, 100, ...) so each frame's identity
    # survives mp4v's lossy compression of solid-colour blocks - checked
    # back out with _frame_index(), not an exact pixel match.
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (FRAME_SIZE[1], FRAME_SIZE[0])
    )
    for i in range(TOTAL_FRAMES):
        frame = np.full((*FRAME_SIZE, 3), i * 50, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _frame_index(pixel_value: int) -> int:
    return round(pixel_value / 50)


class _StubTrackInsects:
    def map_frame_number(self, nframe, compressed_video):
        return nframe

    def run_tracker(self, frame, nframe, predicted_position, unverified_track_ids):
        return [], [], [], [], [], [], 0

    def predict_next(self, for_predictions, dt=1.0):
        return []


class _StubRecordTracks:
    show_video_output = False
    frame_pipe = None

    def __init__(self):
        self.calls = []

    def get_tracking_stats(self):
        return 0, 0, 0, 0

    def get_unverified_track_ids(self):
        return []

    def record_track(self, frame, nframe, mapped_frame_num, *args, **kwargs):
        self.calls.append((nframe, mapped_frame_num, int(frame[0, 0, 0])))
        return [], []

    def save_inprogress_tracks(self, predicted_position):
        pass

    def plot_track_summary(self):
        pass

    def close_video_output(self):
        pass


@pytest.fixture
def video_path(tmp_path):
    path = tmp_path / "synthetic.mp4"
    _make_video(path)
    return path


def _run(video_path, start_frame):
    record_tracks = _StubRecordTracks()
    tracker = TracknRecord(
        video_source=str(video_path),
        RecordTracks=record_tracks,
        TrackInsects=_StubTrackInsects(),
        TrackFlowers=None,
        RecordFlowers=None,
        compressed_video=False,
        info_filename="",
        skip_frames=False,
        flower_detection_interval=1,
        start_frame=start_frame,
        live_progress=False,
    )
    tracker.run()
    return record_tracks.calls


def test_start_frame_seeks_and_renumbers_from_there(video_path):
    calls = _run(video_path, start_frame=3)
    numbering = [(nframe, mapped) for nframe, mapped, _ in calls]
    frame_indices = [_frame_index(pixel) for _, _, pixel in calls]

    # Starting at frame 3 should skip frames 1-2 and continue counting
    # 3, 4, 5 - not restart counting from 1 - and the frames actually read
    # should be the source's frames 3, 4, 5 (0-indexed 2, 3, 4).
    assert numbering == [(3, 3), (4, 4), (5, 5)]
    assert frame_indices == [2, 3, 4]


def test_start_frame_zero_processes_whole_video(video_path):
    calls = _run(video_path, start_frame=0)
    numbering = [(nframe, mapped) for nframe, mapped, _ in calls]
    frame_indices = [_frame_index(pixel) for _, _, pixel in calls]

    assert numbering == [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]
    assert frame_indices == [0, 1, 2, 3, 4]


def test_start_frame_past_end_of_video_processes_nothing(video_path):
    calls = _run(video_path, start_frame=TOTAL_FRAMES + 10)

    assert calls == []
