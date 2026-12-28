"""YOLOv8 person detector running on ONNX Runtime (CPU, no PyTorch needed).

Letterboxes each frame to 640x640, runs the exported YOLOv8n ONNX model,
keeps COCO class 0 (person), and applies OpenCV NMS.
"""
from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort

PERSON_CLASS = 0
INPUT_SIZE = 640


class YoloPersonDetector:
    def __init__(self, model_path: str, conf: float = 0.35, nms_iou: float = 0.45):
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.conf = conf
        self.nms_iou = nms_iou

    def _letterbox(self, frame):
        h, w = frame.shape[:2]
        scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
        pad_x, pad_y = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        return blob[None], scale, pad_x, pad_y

    def detect(self, frame):
        """Returns list of ((x1, y1, x2, y2), confidence) in frame pixels."""
        blob, scale, pad_x, pad_y = self._letterbox(frame)
        output = self.session.run(None, {self.input_name: blob})[0][0]  # 84 x 8400
        preds = output.T  # 8400 x 84: cx, cy, w, h, then 80 class scores
        person_scores = preds[:, 4 + PERSON_CLASS]
        mask = person_scores >= self.conf
        if not mask.any():
            return []
        preds, scores = preds[mask], person_scores[mask]
        # Only keep boxes whose best class is person, to avoid e.g. a
        # sports-ball box also passing the person threshold.
        best_class = preds[:, 4:].argmax(axis=1)
        keep = best_class == PERSON_CLASS
        preds, scores = preds[keep], scores[keep]
        if len(preds) == 0:
            return []

        boxes = []
        h, w = frame.shape[:2]
        for cx, cy, bw, bh in preds[:, :4]:
            x1 = (cx - bw / 2 - pad_x) / scale
            y1 = (cy - bh / 2 - pad_y) / scale
            x2 = (cx + bw / 2 - pad_x) / scale
            y2 = (cy + bh / 2 - pad_y) / scale
            boxes.append([float(np.clip(x1, 0, w)), float(np.clip(y1, 0, h)),
                          float(np.clip(x2, 0, w)), float(np.clip(y2, 0, h))])
        indices = cv2.dnn.NMSBoxes(
            [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes],
            scores.tolist(), self.conf, self.nms_iou)
        if len(indices) == 0:
            return []
        return [(tuple(boxes[i]), float(scores[i]))
                for i in np.array(indices).flatten()]
