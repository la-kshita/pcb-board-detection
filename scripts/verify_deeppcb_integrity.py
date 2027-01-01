"""Sanity-check the arranged DeepPCB YOLO data before trusting it for training.

Run after fetch_deeppcb_corrected.py:

    python scripts/verify_deeppcb_integrity.py

Checks (see Step 2 of the implementation plan and docs/datasets.md for why each matters):
  - Expected native class order 0-5 (open, short, mousebite, spur, copper, pin-hole).
  - Train/test counts match the corrected split (1000 / 499).
  - Every image has a matching label file and vice versa.
  - A handful of box overlays are rendered for a manual visual spot-check.
"""

import argparse
import random
from pathlib import Path

import cv2

DEFAULT_ROOT = Path(__file__).resolve().parents[1]  # repo root
EXPECTED_CLASSES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
EXPECTED_COUNTS = {"train": 1000, "test": 499}
N_SAMPLE_OVERLAYS = 5


def check_counts_and_pairing(out_dir: Path) -> None:
    for split, expected in EXPECTED_COUNTS.items():
        images = sorted((out_dir / "images" / split).glob("*.jpg"))
        labels = sorted((out_dir / "labels" / split).glob("*.txt"))
        if len(images) != expected:
            raise ValueError(f"{split}: expected {expected} images, found {len(images)}")
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}
        if image_stems != label_stems:
            raise ValueError(
                f"{split}: image/label stem mismatch — "
                f"images without labels: {image_stems - label_stems}, "
                f"labels without images: {label_stems - image_stems}"
            )
        print(f"{split}: {len(images)} images, all paired with labels — OK")


def draw_overlays(out_dir: Path, results_dir: Path, n: int) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    test_images = list((out_dir / "images" / "test").glob("*.jpg"))
    sample = random.sample(test_images, min(n, len(test_images)))

    for image_path in sample:
        label_path = out_dir / "labels" / "test" / f"{image_path.stem}.txt"
        img = cv2.imread(str(image_path))
        h, w = img.shape[:2]

        for line in label_path.read_text().splitlines():
            cls_id, cx, cy, bw, bh = (float(x) for x in line.split())
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, EXPECTED_CLASSES[int(cls_id)], (x1, max(y1 - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        out_path = results_dir / f"overlay_{image_path.stem}.jpg"
        cv2.imwrite(str(out_path), img)
        print(f"Wrote {out_path}")


def main(root_dir: str) -> None:
    root = Path(root_dir)
    raw_dir = root / "data" / "deeppcb_raw"
    out_dir = root / "data" / "deeppcb_yolo"
    results_dir = root / "data" / "deeppcb_sanity"  # gitignored: dataset images are research-only

    classes = (raw_dir / "classes.txt").read_text().split()
    if classes != EXPECTED_CLASSES:
        raise ValueError(f"classes.txt order {classes} does not match expected native order {EXPECTED_CLASSES}")
    print("Class order:", classes, "— OK")

    check_counts_and_pairing(out_dir)
    draw_overlays(out_dir, results_dir, N_SAMPLE_OVERLAYS)
    print(f"\nAll checks passed. Inspect the {N_SAMPLE_OVERLAYS} overlay images in {results_dir} by eye before proceeding.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT, help="folder that contains data/")
    args = parser.parse_args()
    main(args.root)
