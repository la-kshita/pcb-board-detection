# Research plan (current direction)

Source: Research Project Plan, 28 Dec 2026. Items marked **[Note]** were added while compiling.

## Question

Can a PCB defect detector trained on a fixed set of known classes:
- (a) recognise a defect type outside that set, instead of misclassifying or missing it, and
- (b) learn that new type from only a handful of labelled examples?

The plan avoids the 6-class detection benchmark on purpose. It is saturated at about 97-99% mAP.

## Setup

- YOLOv8, in Google Colab, with Google Drive for persistent storage
- DeepPCB as the main dataset, PKU-PCB (also called HRIPCB) for the cross-dataset test

## Phases

| Phase | Build | Output |
|---|---|---|
| 0. Setup and baseline | Convert DeepPCB and PKU-PCB to YOLO format; train one YOLOv8 on all 6 DeepPCB classes, 1000/500 split | Sanity check only: about 97-99% mAP expected. Debug here if far off |
| 1. Leave one class out | Six 5-class models. Remove the held-out class's annotations but keep images that have other defects | Mean and variance over 6 folds; whether each held-out class is missed, misclassified or low-confidence |
| 2. Novelty scoring (core contribution, highest risk) | A score on top of each 5-class model: distance to class centroids, or energy on the logits | AUROC and AUPR per fold |
| 3. Few-shot adaptation | Fine-tune the head, or a small added output unit, with 1, 5, 10 and 20 examples; one fixed recipe | New-class accuracy by shot count, and forgetting on the original 5 |
| 4. Cross-dataset novel class | Repeat phases 2 and 3 with PKU-PCB "missing hole" | Result under real domain shift, expected to be harder |
| 5. Analysis and writing | Tables, ablations, figures, paper | The paper |

## Rules that must hold

- Calibrate the novelty threshold on known-class validation data only. Never use the held-out class.
- Report forgetting alongside new-class gain.
- Treat the cross-dataset drop as a finding, not a failure.

## Comparisons

- **Phase 2:** learned score vs. naive confidence threshold vs. classical CV (contour hierarchy and dilation-based trace analysis) vs. an ensemble of learned and classical.
- **Phase 3:** incremental fine-tuning vs. retraining a 6-class model from scratch on the same few examples plus all 5-class data.
- **Ablation:** sensitivity to YOLOv8 model size.

## Paper outline

Motivation (the open problem attributed to DE-SSD), related work (He et al., DE-SSD, Pham et al., SLLIP), method, experiments, limitations (domain gap, forgetting), conclusion.

## [Note] Design risks to settle before Phase 1

1. **Unlabelled held-out defects become background.** DeepPCB images hold about 3-12 defects each. Keeping an image while deleting one class's boxes trains YOLO to ignore that class, and a score computed on detected boxes cannot flag a defect that was never boxed. Options: mask those regions, drop those images, or add class-agnostic proposals. Report recall of held-out defects as well as AUROC.
2. **Domain shift can pass for novelty in Phase 4.** Every PKU-PCB image looks unlike DeepPCB. Score PKU-PCB's known classes too, as a control.
