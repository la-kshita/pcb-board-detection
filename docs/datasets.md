# Datasets

"Checked" means confirmed against the linked source on 30 Dec 2026. Other facts come from L's documents.

## Class lists differ between the two main datasets

| Class | DeepPCB | PKU-PCB / HRIPCB |
|---|---|---|
| Open | yes | yes |
| Short | yes | yes |
| Mouse bite | yes | yes |
| Spur | yes | yes |
| Spurious copper | yes | yes |
| **Pin hole** | **yes** | no |
| **Missing hole** | no | **yes** |

Five classes are shared. A merged set therefore has **7** classes, not 6. Pin hole and missing hole are different defects and must not share a label.

## DeepPCB (checked: [README](https://github.com/tangsanli5201/DeepPCB); sourcing re-checked 30 Dec 2026, see `reports/PCB defect dataset options.md`)

- 1,500 pairs of aligned template and test images, 640 x 640; 1,000 train, 500 test
- Linear-scan CCD, about 48 px/mm, **binarised**, so not like a phone photo
- About 3-12 defects per image, many added artificially
- Labels are `x1,y1,x2,y2,type`: 1 open, 2 short, 3 mousebite, 4 spur, 5 copper, 6 pin-hole. YOLO needs normalised centre/size boxes and 0-based ids
- Its published 98.6% mAP counts a match at **IoU above 0.33**, so it is not comparable with mAP@0.5
- **License: research use only.** The repo's `LICENSE` file is MIT (covers the code), but the README separately states "You can only use this dataset for research purpose" — that sentence governs the data.
- **Do not use the Roboflow re-export the earlier plan named** (`deeppcb-4dhir-m90vt` doesn't exist, and Roboflow alphabetizes class indices on YOLO export anyway, which would silently scramble the native class order above). **Use `KeenForgeAI/DeepPCB-corrected` on Hugging Face instead** (`scripts/fetch_deeppcb_corrected.py`) — same native class order, plus it fixes 5 documented upstream bugs including one contaminated test image, shrinking the corrected test split to 499.

## PKU-PCB / HRIPCB / PCB_DATASET (checked: [paper](https://ar5iv.labs.arxiv.org/html/1901.08204); sourcing resolved 30 Dec 2026, see `reports/PCB defect dataset options.md`)

- L's documents use all three names for the Peking University dataset
- 1,386 images (693 originals + 693 rotated copies) from only **10** template boards, defects added in Photoshop. Split by board, not at random, or boards leak between train and test
- **Download confirmed:** official source is the PKU lab's page (`robotics.pkusz.edu.cn/resources/dataset/`), which distributes via Baidu Pan. A working, inspectable mirror exists at `KeenForgeAI/PKU-Market-PCB-corrected` on Hugging Face (`scripts/fetch_pkupcb_corrected.py`) — it also ships a ready-made **board-disjoint** split (`train_board.txt`/`val_board.txt`, boards 01/04-09 vs 10-12), unlike the dataset's own default split, which leaks all 10 boards into both halves.
- **License: academic research only, no commercial use** — stated verbatim on the official PKU page. Satisfied by this project either way.

## Optional — novel-class expansion beyond "missing hole" (see `reports/PCB defect dataset options.md`)

- **PCB-IND** (CC BY 4.0, Zenodo, *Scientific Data* 2026): 4,789 images, 8 classes. Four — missing_copper, scratch, copper_burr, stain — have no equivalent in DeepPCB or PKU-PCB. The better-targeted of the two for adding genuinely new novel classes.
- **DsPCBSD+** (CC BY 4.0, figshare, *Scientific Data* 2024): 10,259 images, 9 classes. Four novel classes (hole breakout, conductor scratch, conductor foreign object, base material foreign object); better suited as a larger/harder validation set than as a novel-class source.
- **Own photos**: 20-50+ bare boards in realistic conditions (from the 26 Dec product plan).

## Assembled boards (only for the missing-component design, not checked)

- **PCB-DSLR**: 748 images, IC boxes
- **pcb_wacv_2019**: 53 images, 31 component types, every component annotated

## Still to do

Licences for DeepPCB and PKU-PCB are now checked (above). Still to do: class balance and image quality for PCB-IND/DsPCBSD+ if either is adopted; licences for those were already checked and are CC BY 4.0.
