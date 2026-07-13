# media-anonymizer

Pixelate faces, heads, and license plates in images and videos before publishing them. Built for the kind of footage where off-the-shelf face blurring quietly fails.

| Riders' heads pixelated | License plate pixelated |
|---|---|
| ![Heads of motorcyclists pixelated in hazy dashcam footage](examples/example_head_pixelation.jpg) | ![License plate pixelated on a nearby car](examples/example_plate_pixelation.jpg) |

*Output frames from real dashcam footage (Lahore, Pakistan) processed by this tool. Only anonymized frames are shown here: publishing a raw "before" photo of a real bystander to demo a privacy tool would defeat its purpose. These frames are samples from an upcoming public dataset of Pakistani mixed-traffic dashcam footage, anonymized with this tool and releasing soon.*

## Why not just run a face detector?

That was the first attempt, and measuring it is the reason this tool exists.

On clean photos, face detectors work fine. On real-world degraded footage (haze, glare, motion blur, heavy compression, like typical dashcam or CCTV video) they fail badly, and they fail *silently*: no error, just faces left unblurred. Measured on the dashcam footage this tool was built against:

| Detector | Clean reference photo | Dashcam frame, face filling most of the frame |
|---|---|---|
| OpenCV res10 SSD (Caffe) | 0.998 confidence | **0.09 to 0.18** confidence |
| YOLOv8-face (WIDER-FACE-trained) | detects reliably | **~noise level** (misses it) |

Same models, same code: the failure is the image-quality distribution, not a bug. CLAHE contrast enhancement barely moved it (0.09 to 0.18, still far below any usable threshold).

**The fix: detect people, not faces.** A stock COCO-pretrained YOLO person detector only needs a person-shaped silhouette, not visible facial features, so it stays reliable on footage where face detectors are blind. This tool uses it as the *primary* redaction signal: the top portion of every detected person box (where a head is, regardless of pose or viewing angle) gets pixelated, expanded upward and sideways with a safety margin. In testing this caught every worst-case frame the face detectors missed.

## How it works

Three detectors run on every frame, and the **union** of all their regions is redacted:

1. **Person detector** (`yolo11n.pt`, COCO-pretrained) - primary signal. Head region = top 32% of each person box, +12% upward and +8% sideways margin. Threshold is deliberately low (0.15): a false positive costs only harmless extra blur, a false negative costs someone's identity.
2. **Face detector** (OpenCV res10 SSD) - supplementary. Catches e.g. a face poking into frame with no full body visible.
3. **License-plate detector** ([YOLOv11n plate model](https://huggingface.co/morsetechlab/yolov11-license-plate-detection)) - supplementary.

Regions are **pixelated, not Gaussian-blurred**: blur can be partially reversible with deconvolution, while pixelation to a coarse block grid is a simpler, more defensible redaction.

Optionally, a fixed strip at the top of every frame can be painted solid black (`--black-band-top`) for camera-burned-in overlays like timestamps or GPS coordinates, which sit at a fixed position and can't be caught by any detector.

## Install

```bash
pip install -r requirements.txt
python3 scripts/download_weights.py   # ~22 MB of model weights into weights/
```

## Usage

```bash
# single image or video -> written alongside the input with an _anon suffix
python3 -m anonymizer path/to/clip.mp4
python3 -m anonymizer photo.jpg -o blurred.jpg

# whole directory (recursive, resumable - already-processed files are skipped)
python3 -m anonymizer footage/ -o footage_anonymized/

# dashcam footage with a burned-in timestamp in the top 50 px
python3 -m anonymizer clip.mp4 --black-band-top 50

# low-quality footage where plates score very low confidence (see Tuning)
python3 -m anonymizer clip.mp4 --plate-conf 0.05
```

Or from Python:

```python
from anonymizer import load_detectors, anonymize_video
from anonymizer.pipeline import Settings

detectors = load_detectors()
anonymize_video("clip.mp4", "clip_anon.mp4", detectors, Settings(black_band_top=50))
```

Supported inputs: `.jpg .jpeg .png .bmp .webp` images and `.mp4 .avi .mov .mkv` videos (video output is always `.mp4`).

## Tuning

| Flag | Default | Notes |
|---|---|---|
| `--person-conf` | 0.15 | Primary safeguard. Keep low, false positives are cheap. |
| `--face-conf` | 0.5 | Supplementary layer. |
| `--plate-conf` | 0.25 | On hazy/compressed footage, genuinely legible plates were measured scoring as low as 0.028 to 0.37. Lower this to ~0.05 there and expect (harmless) extra blur. |
| `--black-band-top` | 0 (off) | Pixel height of a solid-black strip at the top of every frame. |

## Limitations

This is **best-effort redaction, not a guarantee**. Always spot-check output before treating it as safe to publish. Known residual gaps from testing: on very degraded footage, a legible plate can score below any workable threshold (one real case measured at 0.028 confidence, below which thresholds stop separating plates from noise), and pedestrians who don't present a person-like silhouette (heavy occlusion, extreme crops) can be missed by all three layers.

## License

[AGPL-3.0](LICENSE). This tool depends on [ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) at runtime, and the plate model is AGPL-3.0-licensed too, so the repo carries the matching license rather than claiming a permissive one it can't honor.
