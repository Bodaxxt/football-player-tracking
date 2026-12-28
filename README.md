# Football Player Detection & Tracking

Detect football players in video, keep a stable ID per player across frames,
and measure how much each player moves.

![Annotated frames](output/preview_frames.jpg)

## What it does

1. **Detection** — YOLOv8n exported to ONNX (`models/yolov8n.onnx`), run on
   CPU with ONNX Runtime. No PyTorch needed. Only COCO class 0 (person) is
   kept, and a box must have person as its best class, so the ball does not
   become a "player".
2. **Tracking** — a greedy IoU + centroid tracker (`src/tracker.py`) matches
   detections to existing tracks frame by frame. Tracks unseen for more than
   15 frames are retired. No learned re-identification, so IDs can switch
   when players cross and occlude each other for a long time.
3. **Stats** — per track: frames seen, mean confidence, distance travelled
   (pixels), mean and max speed (pixels/second, max measured over a 5-frame
   window to suppress centroid jitter). Speeds are image-plane values, not
   calibrated metres/second — that would need a pitch homography, which is
   the natural next step.

## Results on the sample clip

Sample: `data/sample_football.mp4` — 1280×720, 25 fps, 469 frames (18.8 s),
indoor youth training session. Confidence threshold 0.35, CPU only.

| Metric | Measured value |
|---|---|
| Frames processed | 469 |
| Mean players detected per frame | 20.57 |
| Max players in one frame | 22 |
| Tracks created | 31 |
| Tracks lasting at least 1 second | 26 |
| Tracks visible for all 469 frames | 11 |
| Processing speed | 4.1 fps on this CPU (114 s total) |

Example tracks (full table in `output/tracks.csv`, summary in
`output/summary.json`):

| Track | Frames seen | Mean conf. | Distance (px) | Mean speed (px/s) |
|---|---|---|---|---|
| #1 | 469 | 0.79 | 1007.6 | 53.8 |
| #2 | 469 | 0.81 | 1055.8 | 56.4 |
| #3 | 452 | 0.71 | 1249.2 | 66.7 |
| #25 | 237 | 0.60 | 939.6 | 97.5 |

Honest limitations: a few players are occasionally missed when occluded
(visible in the middle preview frame), short spurious tracks appear
(31 tracks for roughly 21 players), and 4.1 fps on CPU is offline
processing, not real time.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir -p models
curl -L -o models/yolov8n.onnx \
  https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx
python src/track_players.py --input data/sample_football.mp4 \
    --output-dir output --model models/yolov8n.onnx --conf 0.35
python -m pytest tests -q   # 8 tracker tests
```

Outputs: `output/annotated.mp4` (boxes, IDs, trails, player count),
`output/tracks.csv`, `output/summary.json`.

## My role

I directed and commissioned this project, defined what it should measure
(player count, stable IDs, movement/speed), and reviewed and tested the
output. The implementation was written with AI assistance under my
direction; I did not hand-write every line. The detector is a pretrained
YOLOv8n — I did not train it. The tracking, stats, evaluation on the sample
clip, and the limitations above are the project's own work.

## Credits and licenses

- Sample video: "Football Players Training on the Field" by
  Tima Miroshnichenko on Pexels
  (https://www.pexels.com/video/football-players-training-on-the-field-6079624/),
  Pexels License (free to use). Downloaded at 1280×720.
- YOLOv8n weights: Ultralytics, AGPL-3.0. ONNX export via
  https://huggingface.co/Kalray/yolov8 — downloaded at setup time, not
  committed to this repo.
