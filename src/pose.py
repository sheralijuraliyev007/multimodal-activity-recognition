import cv2
import numpy as np
from ultralytics import YOLO

_model = None


def get_model(weights="yolo11n-pose.pt"):
    global _model
    if _model is None:
        _model = YOLO(weights)
    return _model


def extract_pose(video_path, stride=6, device="cpu"):
    """Return array (T, 17, 3): x, y (normalized) and confidence per sampled frame.
    Uses the largest detected person. NaN rows where nobody is detected."""
    model = get_model()
    cap = cv2.VideoCapture(video_path)
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            res = model.predict(frame, verbose=False, device=device)[0]
            if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
                wh = res.boxes.xywh
                k = int((wh[:, 2] * wh[:, 3]).argmax())
                xy = res.keypoints.xyn[k].cpu().numpy()
                cf = res.keypoints.conf[k].cpu().numpy()
                out.append(np.concatenate([xy, cf[:, None]], axis=1))
            else:
                out.append(np.full((17, 3), np.nan))
        i += 1
    cap.release()
    return np.array(out, dtype=np.float32)
