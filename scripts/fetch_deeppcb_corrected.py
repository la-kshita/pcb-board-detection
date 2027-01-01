"""Download DeepPCB from the corrected Hugging Face mirror and arrange it into YOLO layout.

Run from the .venv environment (see notebooks/00_setup.ipynb). Writes to data/ in this repo:

    python scripts/fetch_deeppcb_corrected.py

Source: https://huggingface.co/datasets/KeenForgeAI/DeepPCB-corrected
Why this source and not the originally-planned Roboflow re-export: see Step 2 of the
implementation plan and docs/datasets.md — Roboflow alphabetizes class indices on YOLO
export, which would silently scramble DeepPCB's native class order; this mirror also
fixes 5 documented upstream bugs (contaminated image, broken split lists, etc.).

Source repo layout (confirmed from the dataset card, not guessed):
    images/            1499 tested images, named <stem>_test.jpg
    templates/         1499 defect-free templates, named <stem>_temp.jpg (not pulled —
                        this project only uses the tested image, see docs/decisions-and-open-questions.md)
    labels/            YOLO txt, cls cx cy w h, class ids 0-5 in native order
                        (open, short, mousebite, spur, copper, pin-hole)
    ImageSets/trainval.txt   1000 stems
    ImageSets/test.txt        499 stems (the corrected split, after excluding the
                               contaminated image 44000020_test)
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "KeenForgeAI/DeepPCB-corrected"
DEFAULT_ROOT = Path(__file__).resolve().parents[1]  # repo root
EXPECTED_CLASSES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
CONTAMINATED_STEM = "44000020"


def find_label_file(labels_dir: Path, stem: str, suffix: str) -> Path:
    """Label filenames may or may not carry the image's _test/_temp suffix."""
    for candidate in (labels_dir / f"{stem}{suffix}.txt", labels_dir / f"{stem}.txt"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No label file found for stem {stem} (tried with and without '{suffix}' suffix)")


def _bare_stem(line: str) -> str:
    """ImageSets lines may be a bare numeric stem ('00041000') or the full filename
    ('00041000_test.jpg') — normalize to the bare numeric ID either way."""
    name = Path(line).stem  # drops a trailing .jpg if present, no-op otherwise
    return name[: -len("_test")] if name.endswith("_test") else name


def arrange_split(raw_dir: Path, out_dir: Path, split_file: str, split_name: str) -> int:
    lines = (raw_dir / "ImageSets" / split_file).read_text().split()
    stems = [_bare_stem(line) for line in lines]
    images_out = out_dir / "images" / split_name
    labels_out = out_dir / "labels" / split_name
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    for stem in stems:
        src_image = raw_dir / "images" / f"{stem}_test.jpg"
        src_label = find_label_file(raw_dir / "labels", stem, "_test")
        shutil.copy2(src_image, images_out / f"{stem}.jpg")
        shutil.copy2(src_label, labels_out / f"{stem}.txt")

    return len(stems)


def main(root_dir: str) -> None:
    root = Path(root_dir)
    raw_dir = root / "data" / "deeppcb_raw"
    out_dir = root / "data" / "deeppcb_yolo"

    print(f"Downloading {REPO_ID} into {raw_dir} ...")
    # Only pull what's actually used (images/, labels/, split lists, classes.txt) —
    # skip templates/, annotations/ (VOC XML), and annotations_raw/, which roughly
    # quadruples the download if left in, since each is a near-full-size duplicate.
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=["images/*", "labels/*", "ImageSets/*", "classes.txt", "data.yaml"],
    )

    classes = (raw_dir / "classes.txt").read_text().split()
    if classes != EXPECTED_CLASSES:
        raise ValueError(f"classes.txt order {classes} does not match expected native order {EXPECTED_CLASSES}")

    test_stems = [_bare_stem(line) for line in (raw_dir / "ImageSets" / "test.txt").read_text().split()]
    if CONTAMINATED_STEM in test_stems:
        raise ValueError(f"Contaminated image stem {CONTAMINATED_STEM} is still present in test.txt")

    n_train = arrange_split(raw_dir, out_dir, "trainval.txt", "train")
    n_test = arrange_split(raw_dir, out_dir, "test.txt", "test")

    print(f"Arranged {n_train} train and {n_test} test images/labels into {out_dir}")
    print("Class order verified:", classes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT, help="folder that contains data/")
    args = parser.parse_args()
    main(args.root)
