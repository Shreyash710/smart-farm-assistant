"""Verify the bundled detectors and optionally run one on a local image."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "banana": ("models/multi_crop_pest/banana/best.pt",
               "c08eb291bb097f8c69d9d2293af1b24d09304b5e13bc9b2b2c211ae2a34c65f4"),
    "ip102": ("models/pest_detector_v0_2/yolo11n_ip102_v2/weights/best.pt",
              "f53a247e7a80469e90bc9c56da3c6f96f374921843d8d6a72eeb3c6c7fe3a5ba"),
}


def verified_path(name):
    relative, expected = MODELS[name]
    path = ROOT / relative
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected weights for {relative}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="banana")
    parser.add_argument("image", nargs="?", type=Path)
    args = parser.parse_args()
    if args.image is None:
        for name in MODELS:
            print(name, verified_path(name).relative_to(ROOT), "OK")
        return

    path = verified_path(args.model)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from PIL import Image
    from ultralytics import YOLO

    with Image.open(args.image) as image:
        if image.width * image.height > 25_000_000:
            parser.error("Image exceeds 25 megapixels")
        result = YOLO(str(path)).predict(
            image.convert("RGB"), imgsz=640, conf=0.7, device="cpu",
            save=False, verbose=False,
        )[0]
    print(json.dumps({"model": args.model, "detections": result.summary()}, indent=2))


if __name__ == "__main__":
    main()
