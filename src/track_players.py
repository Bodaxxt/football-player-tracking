"""Football player detection + tracking.

Detects people per frame with YOLOv8n exported to ONNX (COCO class 0 = person),
tracks them with a greedy IoU/centroid tracker, writes an annotated video
plus per-track CSV/JSON stats (frames seen, distance, speed in px/s).

Usage:
    python src/track_players.py --input data/sample_football.mp4 \
        --output-dir output --model models/yolov8n.onnx --conf 0.35
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from detector import YoloPersonDetector
from tracker import IoUTracker


def colour_for(track_id: int):
    palette = [(255, 80, 80), (80, 200, 80), (80, 120, 255), (255, 200, 60),
               (220, 80, 220), (60, 220, 220), (255, 140, 0), (160, 255, 120)]
    return palette[track_id % len(palette)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--model", default="models/yolov8n.onnx")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    annotated_path = out / "annotated.mp4"
    writer = cv2.VideoWriter(str(annotated_path),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    model = YoloPersonDetector(args.model, conf=args.conf)
    tracker = IoUTracker()

    frame_idx = 0
    detections_per_frame = []
    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and frame_idx >= args.max_frames):
            break
        detections = model.detect(frame)
        detections_per_frame.append(len(detections))
        for track, box, conf in tracker.update(frame_idx, detections):
            x1, y1, x2, y2 = (int(v) for v in box)
            colour = colour_for(track.track_id)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            label = f"#{track.track_id} {conf:.2f}"
            cv2.putText(frame, label, (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
            pts = [(int(x), int(y)) for _, x, y in track.history[-30:]]
            for p1, p2 in zip(pts, pts[1:]):
                cv2.line(frame, p1, p2, colour, 1)
        cv2.putText(frame, f"players: {len(detections)}", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)
        frame_idx += 1
    cap.release()
    writer.release()
    elapsed = time.time() - start

    tracks = tracker.all_tracks()
    rows = []
    for t in tracks:
        rows.append({
            "track_id": t.track_id,
            "first_frame": t.first_frame,
            "last_frame": t.last_frame,
            "frames_seen": t.frames_seen,
            "mean_confidence": round(sum(t.confidences) / len(t.confidences), 3),
            "distance_px": round(t.distance_px(), 1),
            "mean_speed_px_s": round(t.mean_speed_px_s(fps), 1),
            "max_speed_px_s": round(t.max_speed_px_s(fps), 1),
        })
    with open(out / "tracks.csv", "w", newline="") as f:
        writer_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                                    ["track_id"])
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    long_tracks = [r for r in rows if r["frames_seen"] >= int(fps)]  # >= 1 second
    summary = {
        "input": args.input,
        "model": args.model,
        "confidence_threshold": args.conf,
        "frames_processed": frame_idx,
        "fps_source": fps,
        "resolution": [width, height],
        "processing_seconds": round(elapsed, 1),
        "processing_fps": round(frame_idx / elapsed, 2) if elapsed else None,
        "mean_players_per_frame": round(
            sum(detections_per_frame) / len(detections_per_frame), 2)
        if detections_per_frame else 0,
        "max_players_in_frame": max(detections_per_frame) if detections_per_frame else 0,
        "total_tracks_created": len(rows),
        "tracks_lasting_at_least_1s": len(long_tracks),
        "annotated_video": str(annotated_path),
        "note": "Speeds are image-plane pixels/second, not calibrated metres/second.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
