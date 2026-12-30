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

## DeepPCB (checked: [README](https://github.com/tangsanli5201/DeepPCB))

- 1,500 pairs of aligned template and test images, 640 x 640; 1,000 train, 500 test
- Linear-scan CCD, about 48 px/mm, **binarised**, so not like a phone photo
- About 3-12 defects per image, many added artificially
- Labels are `x1,y1,x2,y2,type`: 1 open, 2 short, 3 mousebite, 4 spur, 5 copper, 6 pin-hole. YOLO needs normalised centre/size boxes and 0-based ids
- Its published 98.6% mAP counts a match at **IoU above 0.33**, so it is not comparable with mAP@0.5

## PKU-PCB / HRIPCB / PCB_DATASET (checked: [paper](https://ar5iv.labs.arxiv.org/html/1901.08204))

- L's documents use all three names for the Peking University dataset
- 1,386 images from only **10** template boards, defects added in Photoshop. Split by board, not at random, or boards leak between train and test
- No verified download link yet

## Optional

- **DsPCBSD+**: larger and harder; for later validation. Link not verified.
- **Own photos**: 20-50+ bare boards in realistic conditions (from the 26 Dec product plan).

## Assembled boards (only for the missing-component design, not checked)

- **PCB-DSLR**: 748 images, IC boxes
- **pcb_wacv_2019**: 53 images, 31 component types, every component annotated

## Still to do

Check licences, and look at class balance and image quality.
