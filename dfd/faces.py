"""Reading frames from a video and cutting out the face."""

import cv2
import numpy as np
from PIL import Image

from . import config


def read_frames(path, num_frames):
    """Return num_frames evenly spaced RGB frames from a video.

    grab() only moves to the next frame without decoding it, which is much
    faster than seeking on long 1080p videos.
    """
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = list(np.linspace(0, max(total - 1, 0), num_frames).astype(int))
    frames, i = [], 0
    while cap.grab() and len(frames) < num_frames:
        while wanted and i == wanted[0]:      # a short video can want the same frame twice
            ok, frame = cap.retrieve()
            if ok:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            wanted.pop(0)
        i += 1
    cap.release()
    return frames


class FaceCropper:
    """Finds the largest confident face with MTCNN and returns a square crop."""

    def __init__(self, device="cpu"):
        from facenet_pytorch import MTCNN
        self.mtcnn = MTCNN(keep_all=True, device=device)

    def find_boxes(self, frames):
        """Detect faces on all frames at once (one batch). Returns one box or None per frame."""
        if not frames:
            return []
        scale = min(1, config.DETECT_SIZE / max(frames[0].shape[:2]))
        small = [Image.fromarray(cv2.resize(f, None, fx=scale, fy=scale)) for f in frames]
        try:
            boxes, probs = self.mtcnn.detect(small)
        except Exception:
            # frames of different sizes cannot be batched, so do them one by one
            results = [self.mtcnn.detect(img) for img in small]
            boxes, probs = [r[0] for r in results], [r[1] for r in results]

        chosen = []
        for frame_boxes, frame_probs in zip(boxes, probs):
            best = None
            if frame_boxes is not None:
                good = [b / scale for b, p in zip(frame_boxes, frame_probs) if p is not None and p >= config.MIN_CONFIDENCE]
                if good:
                    best = max(good, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))   # largest face
            chosen.append(best)
        return chosen

    def crops(self, frames):
        """Return (crop, face_height) for every frame that has a face."""
        out = []
        for frame, box in zip(frames, self.find_boxes(frames)):
            if box is not None:
                out.append((crop_face(frame, box), float(box[3] - box[1])))
            else:
                out.append((None, 0.0))
        return out


def crop_face(frame, box):
    """Square crop around the box with a 20% margin, resized to 224x224."""
    x1, y1, x2, y2 = box
    size = max(x2 - x1, y2 - y1) * (1 + config.MARGIN)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h, w = frame.shape[:2]
    left, top = int(max(cx - size / 2, 0)), int(max(cy - size / 2, 0))
    right, bottom = int(min(cx + size / 2, w)), int(min(cy + size / 2, h))
    face = frame[top:bottom, left:right]
    return cv2.resize(face, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_AREA)
