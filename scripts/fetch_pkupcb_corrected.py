"""Download PKU-PCB/HRIPCB from the corrected Hugging Face mirror, keeping the board-disjoint split.

Run from the .venv environment (see notebooks/00_setup.ipynb). Writes to data/ in this repo:

    python scripts/fetch_pkupcb_corrected.py

Source: https://huggingface.co/datasets/KeenForgeAI/PKU-Market-PCB-corrected
See Step 2 of the implementation plan and docs/datasets.md for why this mirror was
chosen over the official Baidu Pan release (same data, easier to automate) and why
the board-disjoint split matters: all 693 images come from only 10 template boards,
and the dataset's own default train/val split leaks every board into both halves.

Source repo layout (confirmed from the dataset card, not guessed):
    images/            693 jpg (flat, no template/test distinction — unlike DeepPCB)
    labels/            YOLO txt, cls cx cy w h, class ids 0-5
                       (missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper)
    ImageSets/train_board.txt   541 stems, boards 01,04-09 — recommended, board-disjoint
    ImageSets/val_board.txt     152 stems, boards 10,11,12 — recommended, board-disjoint
    ImageSets/train.txt, val.txt — upstream split, leaks all 10 boards into both halves;
                                    NOT used by this project

This project does not train on PKU-PCB at all (docs/decisions-and-open-questions.md) —
it is held out entirely as the Phase 4 cross-dataset test. The board-disjoint split is
kept only so that, if few-shot support examples are ever drawn from PKU-PCB (Step 6/7
optional extension), they come from different boards than the evaluation images.
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "KeenForgeAI/PKU-Market-PCB-corrected"
DEFAULT_ROOT = Path(__file__).resolve().parents[1]  # repo root
EXPECTED_CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
EXPECTED_COUNTS = {"train_board.txt": 541, "val_board.txt": 152}


def main(root_dir: str) -> None:
    root = Path(root_dir)
    raw_dir = root / "data" / "pkupcb_raw"
    out_dir = root / "data" / "pkupcb_yolo"

    print(f"Downloading {REPO_ID} into {raw_dir} ...")
    # Only pull what's actually used — skip annotations/ (VOC XML) and annotations_raw/
    # (upstream COCO JSON), which we never read.
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=["images/*", "labels/*", "ImageSets/*", "classes.txt", "data.yaml"],
    )

    classes = (raw_dir / "classes.txt").read_text().split()
    if classes != EXPECTED_CLASSES:
        raise ValueError(f"classes.txt order {classes} does not match expected order {EXPECTED_CLASSES}")

    images_out = out_dir / "images"
    labels_out = out_dir / "labels"
    splits_out = out_dir / "splits"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    splits_out.mkdir(parents=True, exist_ok=True)

    all_images = list((raw_dir / "images").glob("*.jpg"))
    for image_path in all_images:
        shutil.copy2(image_path, images_out / image_path.name)
        label_path = raw_dir / "labels" / f"{image_path.stem}.txt"
        shutil.copy2(label_path, labels_out / label_path.name)

    for split_file, expected_count in EXPECTED_COUNTS.items():
        lines = (raw_dir / "ImageSets" / split_file).read_text().split()
        if len(lines) != expected_count:
            raise ValueError(f"{split_file}: expected {expected_count} stems, found {len(lines)}")
        shutil.copy2(raw_dir / "ImageSets" / split_file, splits_out / split_file)

        # Lines may be a bare stem ('01_missing_hole_01') or the full filename
        # ('01_missing_hole_01.jpg') — normalize before building image paths, since
        # DeepPCB's equivalent split files turned out to use the full-filename form.
        stems = [Path(line).stem for line in lines]
        paths_file = splits_out / split_file.replace(".txt", "_paths.txt")
        paths_file.write_text("\n".join(f"images/{stem}.jpg" for stem in stems) + "\n")

    print(f"Arranged {len(all_images)} images/labels into {out_dir}")
    print("Board-disjoint split files copied to", splits_out, "— use these, not train.txt/val.txt (board leakage)")
    print("Class order verified:", classes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT, help="folder that contains data/")
    args = parser.parse_args()
    main(args.root)
