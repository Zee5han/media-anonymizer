"""End-to-end anonymization: load models once, run over an image or video."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .blur import expand_box, pixelate_region
from .detect import (
    FACE_CONF,
    PERSON_CONF,
    PLATE_CONF,
    detect_faces,
    detect_person_head_regions,
    detect_plates,
    load_face_net,
    load_person_model,
    load_plate_model,
)

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"


@dataclass
class Detectors:
    face_net: cv2.dnn_Net
    plate_model: YOLO
    person_model: YOLO


@dataclass
class Settings:
    person_conf: float = PERSON_CONF
    face_conf: float = FACE_CONF
    plate_conf: float = PLATE_CONF
    # Height in px of a strip at the top of every frame to paint solid black,
    # for camera-burned-in overlays like timestamps or GPS coordinates that
    # sit at a fixed position and can't be caught by any detector. 0 = off.
    black_band_top: int = 0


def load_detectors(weights_dir: Path = WEIGHTS_DIR) -> Detectors:
    return Detectors(
        face_net=load_face_net(weights_dir / "deploy.prototxt", weights_dir / "res10_300x300_ssd_iter_140000.caffemodel"),
        plate_model=load_plate_model(weights_dir / "license-plate-finetune-v1n.pt"),
        person_model=load_person_model(weights_dir / "yolo11n.pt"),
    )


def anonymize_frame(frame: np.ndarray, detectors: Detectors, settings: Settings = Settings()) -> np.ndarray:
    out = frame.copy()
    boxes = detect_person_head_regions(out, detectors.person_model, conf=settings.person_conf)
    boxes += [expand_box(b, out.shape) for b in detect_faces(out, detectors.face_net, conf=settings.face_conf)]
    boxes += [expand_box(b, out.shape) for b in detect_plates(out, detectors.plate_model, conf=settings.plate_conf)]
    for box in boxes:
        pixelate_region(out, box)
    if settings.black_band_top > 0:
        out[0:settings.black_band_top, :] = 0
    return out


def anonymize_image(image_path: Path, output_path: Path, detectors: Detectors, settings: Settings = Settings()) -> Path:
    image_path, output_path = Path(image_path), Path(output_path)
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"could not read image: {image_path}")
    out = anonymize_frame(frame, detectors, settings)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), out)
    return output_path


def anonymize_video(video_path: Path, output_path: Path, detectors: Detectors, settings: Settings = Settings()) -> Path:
    video_path, output_path = Path(video_path), Path(output_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        writer.write(anonymize_frame(frame, detectors, settings))

    cap.release()
    writer.release()
    tmp_path.rename(output_path)
    return output_path
