import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tracker import IoUTracker, iou, centroid


def test_iou_identical():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_disjoint():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_half_overlap():
    # overlap 5x10=50, union 100+100-50=150
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 50 / 150) < 1e-9


def test_centroid():
    assert centroid((0, 0, 10, 20)) == (5.0, 10.0)


def test_same_player_keeps_id_when_moving():
    tr = IoUTracker()
    ids = []
    for f in range(10):
        box = (100 + f * 5, 100, 140 + f * 5, 220)
        res = tr.update(f, [(box, 0.9)])
        ids.append(res[0][0].track_id)
    assert len(set(ids)) == 1
    track = tr.all_tracks()[0]
    assert track.frames_seen == 10
    assert track.distance_px() == 45.0  # 9 steps of 5px


def test_two_players_get_distinct_ids():
    tr = IoUTracker()
    res = tr.update(0, [((0, 0, 40, 120), 0.9), ((300, 0, 340, 120), 0.8)])
    assert len({t.track_id for t, _, _ in res}) == 2


def test_track_retires_after_max_missed():
    tr = IoUTracker(max_missed=3)
    tr.update(0, [((0, 0, 40, 120), 0.9)])
    for f in range(1, 6):
        tr.update(f, [])
    assert len(tr.tracks) == 0
    assert len(tr.finished) == 1


def test_speed_calculation():
    tr = IoUTracker()
    for f in range(26):  # 1 second at 25fps, moving 4px/frame = 100px
        tr.update(f, [((f * 4, 0, f * 4 + 40, 120), 0.9)])
    track = tr.all_tracks()[0]
    assert abs(track.mean_speed_px_s(25.0) - 100.0) < 1e-6
    assert abs(track.max_speed_px_s(25.0) - 100.0) < 1e-6
