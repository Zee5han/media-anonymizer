"""Detection backends: general person detector, face detector, plate detector."""
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

Box = Tuple[int, int, int, int]  # x1, y1, x2, y2

COCO_PERSON_CLASS = 0

PERSON_CONF = 0.15  # low: favor recall, false positives just cost harmless extra blur
FACE_CONF = 0.5
PLATE_CONF = 0.25

HEAD_TOP_FRAC = 0.32       # fraction of person-box height treated as "head region"
HEAD_UPWARD_MARGIN = 0.12  # extend above the box top by this fraction of box height
HEAD_SIDE_MARGIN = 0.08    # extend past left/right edges by this fraction of box width


def load_face_net(prototxt: Path, model: Path) -> cv2.dnn_Net:
    return cv2.dnn.readNetFromCaffe(str(prototxt), str(model))


def load_plate_model(weights: Path) -> YOLO:
    return YOLO(str(weights))


def load_person_model(weights: Path) -> YOLO:
    return YOLO(str(weights))


def detect_faces(frame: np.ndarray, face_net: cv2.dnn_Net, conf: float = FACE_CONF) -> List[Box]:
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()
    boxes = []
    for i in range(detections.shape[2]):
        score = float(detections[0, 0, i, 2])
        if score < conf:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        boxes.append((x1, y1, x2, y2))
    return boxes


def detect_plates(frame: np.ndarray, plate_model: YOLO, conf: float = PLATE_CONF) -> List[Box]:
    results = plate_model.predict(frame, conf=conf, verbose=False, device="cpu")
    boxes = []
    for xyxy in results[0].boxes.xyxy.cpu().tolist():
        x1, y1, x2, y2 = (int(v) for v in xyxy)
        boxes.append((x1, y1, x2, y2))
    return boxes


def detect_person_head_regions(frame: np.ndarray, person_model: YOLO, conf: float = PERSON_CONF) -> List[Box]:
    """Runs a general-purpose (COCO) person detector and returns a head-region
    box - the top portion of each person box, expanded upward and sideways -
    for each detection.

    This is the *primary* redaction signal, not the face detector. Testing on
    real-world hazy/overexposed dashcam footage found dedicated face detectors
    (both a classic SSD and a modern WIDER-FACE-trained YOLOv8) fail badly -
    confidence near noise level even on faces filling most of the frame - while
    a general person detector, which only needs a person-shaped silhouette and
    not visible facial features, remains reliable. See README for measurements.
    """
    h, w = frame.shape[:2]
    results = person_model.predict(frame, conf=conf, verbose=False, device="cpu", classes=[COCO_PERSON_CLASS])
    boxes = []
    for xyxy in results[0].boxes.xyxy.cpu().tolist():
        x1, y1, x2, y2 = xyxy
        box_h = y2 - y1
        box_w = x2 - x1
        head_bottom = y1 + box_h * HEAD_TOP_FRAC
        head_top = y1 - box_h * HEAD_UPWARD_MARGIN
        side_margin = box_w * HEAD_SIDE_MARGIN
        boxes.append((
            max(0, int(x1 - side_margin)),
            max(0, int(head_top)),
            min(w, int(x2 + side_margin)),
            min(h, int(head_bottom)),
        ))
    return boxes
