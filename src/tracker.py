"""Simple multi-object tracker: greedy IoU + centroid matching.

No learned re-identification: a track keeps its ID while detections keep
overlapping it (IoU) or staying near its last centroid. Tracks that go
unseen for more than `max_missed` frames are retired.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def centroid(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass
class Track:
    track_id: int
    box: tuple
    first_frame: int
    last_frame: int
    missed: int = 0
    history: list = field(default_factory=list)  # (frame_idx, cx, cy)
    confidences: list = field(default_factory=list)

    @property
    def frames_seen(self) -> int:
        return len(self.history)

    def distance_px(self) -> float:
        total = 0.0
        for (_, x1, y1), (_, x2, y2) in zip(self.history, self.history[1:]):
            total += math.hypot(x2 - x1, y2 - y1)
        return total

    def mean_speed_px_s(self, fps: float) -> float:
        if len(self.history) < 2 or fps <= 0:
            return 0.0
        span_frames = self.history[-1][0] - self.history[0][0]
        if span_frames <= 0:
            return 0.0
        return self.distance_px() / (span_frames / fps)

    def max_speed_px_s(self, fps: float, window: int = 5) -> float:
        """Fastest speed over a short window (default 5 frames).

        Frame-to-frame centroid jitter inflates single-frame speeds, so
        speed is measured across a window instead.
        """
        best = 0.0
        n = len(self.history)
        for i in range(n):
            j = min(i + window, n - 1)
            if j <= i:
                continue
            f1, x1, y1 = self.history[i]
            f2, x2, y2 = self.history[j]
            dt = (f2 - f1) / fps if fps > 0 else 0
            if dt > 0:
                best = max(best, math.hypot(x2 - x1, y2 - y1) / dt)
        return best


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.2, max_centroid_dist: float = 80.0,
                 max_missed: int = 15):
        self.iou_threshold = iou_threshold
        self.max_centroid_dist = max_centroid_dist
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self.finished: list[Track] = []
        self._next_id = 1

    def update(self, frame_idx: int, detections: list) -> list:
        """detections: list of (box, confidence). Returns active (track, box, conf)."""
        # Candidate matches scored by IoU, falling back to centroid distance.
        candidates = []
        for tid, track in self.tracks.items():
            tc = centroid(track.box)
            for di, (box, _conf) in enumerate(detections):
                score = iou(track.box, box)
                dc = centroid(box)
                dist = math.hypot(dc[0] - tc[0], dc[1] - tc[1])
                if score >= self.iou_threshold:
                    candidates.append((1.0 + score, tid, di))
                elif dist <= self.max_centroid_dist:
                    candidates.append((1.0 - dist / (self.max_centroid_dist + 1.0), tid, di))
        candidates.sort(reverse=True)

        matched_tracks, matched_dets, results = set(), set(), []
        for _score, tid, di in candidates:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)
            box, conf = detections[di]
            track = self.tracks[tid]
            track.box = box
            track.last_frame = frame_idx
            track.missed = 0
            cx, cy = centroid(box)
            track.history.append((frame_idx, cx, cy))
            track.confidences.append(conf)
            results.append((track, box, conf))

        for di, (box, conf) in enumerate(detections):
            if di in matched_dets:
                continue
            track = Track(track_id=self._next_id, box=box,
                          first_frame=frame_idx, last_frame=frame_idx)
            self._next_id += 1
            cx, cy = centroid(box)
            track.history.append((frame_idx, cx, cy))
            track.confidences.append(conf)
            self.tracks[track.track_id] = track
            results.append((track, box, conf))

        for tid in list(self.tracks):
            if tid not in matched_tracks and self.tracks[tid].last_frame != frame_idx:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    self.finished.append(self.tracks.pop(tid))
        return results

    def all_tracks(self) -> list:
        return sorted(self.finished + list(self.tracks.values()),
                      key=lambda t: t.track_id)
