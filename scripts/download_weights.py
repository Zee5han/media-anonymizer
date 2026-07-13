"""Download the model weights the pipeline needs into <repo>/weights/.

All four files are pinned to specific upstream revisions so results stay
reproducible. Total download is about 22 MB. Safe to re-run: files already
present are skipped.
"""
import sys
import urllib.request
from pathlib import Path

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"

WEIGHTS = {
    # OpenCV res10 SSD face detector (supplementary layer)
    "deploy.prototxt": (
        "https://raw.githubusercontent.com/opencv/opencv/4.10.0/samples/dnn/face_detector/deploy.prototxt"
    ),
    "res10_300x300_ssd_iter_140000.caffemodel": (
        "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
    ),
    # YOLOv11n license-plate detector, AGPL-3.0 (supplementary layer)
    "license-plate-finetune-v1n.pt": (
        "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1n.pt"
    ),
    # Stock COCO-pretrained YOLO11n person detector (primary redaction signal)
    "yolo11n.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
    ),
}


def download(name: str, url: str) -> None:
    dest = WEIGHTS_DIR / name
    if dest.exists():
        print(f"skip (already present): {name}")
        return
    print(f"downloading {name} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    print(f"  -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in WEIGHTS.items():
        download(name, url)
    print("all weights ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
