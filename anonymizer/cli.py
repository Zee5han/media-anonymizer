"""Command-line interface: anonymize a single image/video or a whole directory."""
import argparse
import sys
from pathlib import Path

from .detect import FACE_CONF, PERSON_CONF, PLATE_CONF
from .pipeline import WEIGHTS_DIR, Settings, anonymize_image, anonymize_video, load_detectors

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anonymizer",
        description="Pixelate faces, heads, and license plates in images and videos.",
    )
    parser.add_argument("input", type=Path, help="image, video, or directory to anonymize")
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="output file (or directory when input is a directory); "
             "default: alongside the input with an _anon suffix",
    )
    parser.add_argument(
        "--person-conf", type=float, default=PERSON_CONF,
        help=f"person-detector confidence threshold (default {PERSON_CONF}); "
             "kept low on purpose - a false positive only costs harmless extra blur",
    )
    parser.add_argument(
        "--face-conf", type=float, default=FACE_CONF,
        help=f"face-detector confidence threshold (default {FACE_CONF})",
    )
    parser.add_argument(
        "--plate-conf", type=float, default=PLATE_CONF,
        help=f"plate-detector confidence threshold (default {PLATE_CONF}); "
             "consider lowering to ~0.05 for hazy/compressed footage - see README",
    )
    parser.add_argument(
        "--black-band-top", type=int, default=0, metavar="PX",
        help="paint the top PX pixel rows of every frame solid black, for "
             "camera-burned-in overlays (timestamps, GPS) at a fixed position",
    )
    parser.add_argument(
        "--weights-dir", type=Path, default=WEIGHTS_DIR,
        help="directory holding the model weights (default: <repo>/weights; "
             "populate it with scripts/download_weights.py)",
    )
    return parser


def default_output(input_path: Path) -> Path:
    suffix = ".mp4" if input_path.suffix.lower() in VIDEO_EXTS else input_path.suffix
    return input_path.with_name(f"{input_path.stem}_anon{suffix}")


def anonymize_path(input_path: Path, output_path: Path, detectors, settings: Settings) -> Path:
    ext = input_path.suffix.lower()
    if ext in IMAGE_EXTS:
        return anonymize_image(input_path, output_path, detectors, settings)
    if ext in VIDEO_EXTS:
        return anonymize_video(input_path, output_path, detectors, settings)
    raise ValueError(f"unsupported file type: {input_path.name}")


def run_directory(input_dir: Path, output_dir: Path, detectors, settings: Settings) -> None:
    sources = sorted(
        p for p in input_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS and output_dir not in p.parents
    )
    if not sources:
        print(f"no supported media found under {input_dir}")
        return
    print(f"found {len(sources)} media files")
    for i, source in enumerate(sources, 1):
        rel = source.relative_to(input_dir)
        out_path = output_dir / rel
        if source.suffix.lower() in VIDEO_EXTS:
            out_path = out_path.with_suffix(".mp4")
        if out_path.exists():
            print(f"[{i}/{len(sources)}] skip (already done): {rel}")
            continue
        print(f"[{i}/{len(sources)}] processing: {rel}")
        anonymize_path(source, out_path, detectors, settings)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.exists():
        print(f"error: input not found: {args.input}", file=sys.stderr)
        return 1

    settings = Settings(
        person_conf=args.person_conf,
        face_conf=args.face_conf,
        plate_conf=args.plate_conf,
        black_band_top=args.black_band_top,
    )

    missing = [
        name for name in (
            "deploy.prototxt",
            "res10_300x300_ssd_iter_140000.caffemodel",
            "license-plate-finetune-v1n.pt",
            "yolo11n.pt",
        ) if not (args.weights_dir / name).exists()
    ]
    if missing:
        print(f"error: missing weights in {args.weights_dir}: {', '.join(missing)}", file=sys.stderr)
        print("run: python3 scripts/download_weights.py", file=sys.stderr)
        return 1

    detectors = load_detectors(args.weights_dir)

    if args.input.is_dir():
        output_dir = args.output or args.input.with_name(f"{args.input.name}_anon")
        run_directory(args.input, output_dir, detectors, settings)
        print(f"done: {output_dir}")
    else:
        output_path = args.output or default_output(args.input)
        anonymize_path(args.input, output_path, detectors, settings)
        print(f"done: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
