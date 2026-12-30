# Earlier designs (reference, not the current plan)

## A. Bare-board inspection tool (26 Dec 2026)

**Goal:** one photo of a bare PCB in; located, classified defects and a PASS/FLAG verdict out.
**Users:** small fabrication shops, prototyping labs, hobbyists, students, incoming inspection.
**Out of scope:** assembled boards, electrical continuity, solder or component checks, replacing industrial AOI.

Phases:
0. Data audit: links, licences, formats, class names
1. Convert to YOLO format, merge datasets, board-level split
2. Fine-tune YOLOv8 with mild augmentation (no heavy hue jitter)
3. Evaluate mAP@0.5 and mAP@0.5:0.95, per class and per board
4. Image-quality gate before the detector: blur (Laplacian variance), exposure, glare, framing
5. Classical verification: contour hierarchy (`cv2.RETR_TREE`) for missing holes; dilation-based trace-intersection counts to separate mouse bite, open, spur and short
6. Test on 20-50+ own photos; fine-tune if the gap is large
7. Optional: SIFT alignment and XOR diff against a clean reference
8. Overlays, verdict and a "what wasn't checked" note
9. `DATASET.md` and `MODEL_CARD.md`, with false-positive examples
10. Demo with a simple upload page

**Reusable now:** phase 5 is the classical baseline in Phase 2 of the research plan; the conversion work in phase 1 feeds its Phase 0.

## B. Missing-component detection (23 Dec 2026)

**Core idea:** absence cannot be seen in one image. It needs an expectation to compare against, so the system is a detector plus deterministic matching.

**Inputs:** a photo of the assembled board, and one golden photo of the same design under the same conditions.
**Output:** MISSING (expected, not found) and EXTRA (found, not expected), with locations. Matched parts are not listed in the report.

Pipeline:
1. Image-quality gate
2. Registration: ORB or SIFT keypoints, RANSAC homography, warp. Flagged as the biggest source of failure
3. YOLOv8/v11 on both images, package-level classes (resistor, capacitor, IC, diode, connector, LED, inductor)
4. Match by class and position, greedy or Hungarian
5. Overlay (green present, red missing, yellow extra) and text report

**Left out of the MVP:** centroid files (planned for v2), polarity, values, solder quality, more than one board design.
**Main risk:** registration errors and detector misses compound. Measure each separately.
