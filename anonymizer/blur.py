"""Region redaction: expand detected boxes with margin and pixelate them."""
from typing import Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]

MARGIN_FRAC = 0.15  # expand a detected box by this fraction per side before blurring
PIXELATE_BLOCKS = 10  # target blocks across the shorter side of a blurred region


def expand_box(box: Box, frame_shape, margin_frac: float = MARGIN_FRAC) -> Box:
    x1, y1, x2, y2 = box
    h, w = frame_shape[:2]
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin_frac), int(bh * margin_frac)
    return (
        max(0, x1 - mx),
        max(0, y1 - my),
        min(w, x2 + mx),
        min(h, y2 + my),
    )


def pixelate_region(frame: np.ndarray, box: Box) -> None:
    """Pixelates the region in place. Skips degenerate (zero-area) boxes.

    Pixelation, not Gaussian blur: blur can be partially reversible with
    deconvolution techniques, pixelation is a simpler, more defensible
    redaction for identity protection.
    """
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    blocks = max(1, min(PIXELATE_BLOCKS, w, h))
    small = cv2.resize(roi, (blocks, max(1, int(blocks * h / w))), interpolation=cv2.INTER_LINEAR)
    frame[y1:y2, x1:x2] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
