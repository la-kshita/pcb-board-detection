# PCB Defect Detection — Open-Set & Few-Shot Research

Research project on bare-board PCB defect detection. The goal is not to improve on the already-saturated 6-class DeepPCB benchmark (~97–99% mAP across published methods), but to address a gap in that literature: can a detector trained on a fixed set of known defect classes **flag** a defect type outside that set as unusual and worth review, and — optionally — learn to classify that new type from a handful of labeled examples.

## Status

Planning and literature verification are complete; implementation has not started. The ordered, per-phase implementation workflow (exact files, deliverables, and tech stack for each phase) is tracked as an active Claude Code plan rather than duplicated here.

## Repository structure

| Path | Contents |
|---|---|
| `docs/` | Planning and background documents (see table below) |
| `research_notes/` | Raw notes from the literature-verification research pass |
| `reports/` | Finished research report synthesized from `research_notes/` |
| `scripts/` | Data conversion, scoring methods, eval utilities — empty until Phase 0 |
| `notebooks/` | One Colab notebook per phase — empty until Phase 0 |
| `configs/` | YOLO dataset configs, threshold configs — empty until Phase 0 |
| `results/` | Small, committed metrics/figures/tables — empty until Phase 0 |
| `paper/` | Paper draft and its figures — empty until Phase 5 |

## Research question

Can a PCB defect detector trained on a fixed set of known defect classes:
1. **Flag** a defect type outside that set as unusual and needing review, instead of silently misclassifying or missing it — the primary goal; and
2. Optionally **learn** to correctly classify that new type from a handful of labeled examples — a secondary, optional capability.

Approach: YOLOv8 on DeepPCB (primary dataset) with PKU-PCB held out entirely as a cross-dataset test, using a leave-one-class-out protocol across six folds. Full detail in `docs/research-plan.md`.

## Documentation

| File | Contents |
|---|---|
| [docs/research-plan.md](docs/research-plan.md) | Research question, phases, metrics, comparisons |
| [docs/datasets.md](docs/datasets.md) | Dataset details, class-list mismatches, known traps |
| [docs/decisions-and-open-questions.md](docs/decisions-and-open-questions.md) | How the scope moved, conflicts between source documents, open questions |
| [docs/earlier-designs.md](docs/earlier-designs.md) | Two earlier, superseded product designs, kept because specific phases are reused |
| [docs/references.md](docs/references.md) | Core paper and repository references |
| [docs/pcb_defect_detection_knowledge_base.md](docs/pcb_defect_detection_knowledge_base.md) | Full literature review, decision log, phase-by-phase design, infrastructure notes, glossary |

## Research report

[`reports/PCB open set defect detection gap.md`](reports/PCB%20open%20set%20defect%20detection%20gap.md) verifies the project's motivating literature claims and checks novelty against 2025–2026 prior art. Two corrections it produced:
- The DE-SSD "unsolved gap" motivation doesn't hold up — verified against the paper's actual text, which only calls for collecting more labeled data on new defect types, not open-set recognition.
- Open-IndDet (IEEE TCSVT 2026), the closest-looking competing paper, turned out not to use PCB data or include a few-shot adaptation step, so it isn't a conflict.

Supporting notes, including the full list of sources checked, are in `research_notes/PCB open set defect detection gap/`.

## References

**Datasets**
- [DeepPCB](https://github.com/tangsanli5201/DeepPCB) — primary dataset, 1,500 image pairs, 6 defect classes, official annotations and evaluation script
- [A PCB Dataset for Defects Detection and Classification](https://www.arxiv.org/abs/1901.08204) — PKU-PCB / HRIPCB, held out as the cross-dataset test set

**Core papers**
- Wan et al., ["Semi-Supervised Defect Detection Method with Data-Expanding Strategy for PCB Quality Inspection" (DE-SSD)](https://www.mdpi.com/1424-8220/22/20/7971), *Sensors* 2022 — current closed-set SOTA on DeepPCB; motivation source, claim verified in the research report
- Tang et al., ["Online PCB Defect Detector on a New PCB Defect Dataset"](https://arxiv.org/pdf/1902.06197), 2019 — introduces DeepPCB
- Zolfi et al., ["YolOOD: Utilizing Object Detection Concepts for Multi-Label Out-of-Distribution Detection"](https://arxiv.org/abs/2212.02081), CVPR 2024 — nearest open-set precedent built on a YOLO backbone (YOLOv5s)
- Joseph et al., ["Towards Open World Object Detection" (ORE)](https://arxiv.org/abs/2103.02603), CVPR 2021
- Du et al., ["VOS: Learning What You Don't Know by Virtual Outlier Synthesis"](https://arxiv.org/pdf/2202.01197), ICLR 2022
- Wang et al., ["Frustratingly Simple Few-Shot Object Detection" (TFA)](http://proceedings.mlr.press/v119/wang20j/wang20j.pdf), ICML 2020
- ["Incremental Few-Shot Object Detection" (iTFA)](https://arxiv.org/pdf/2302.09779)
- ["Retentive R-CNN"](https://arxiv.org/html/2105.09491)
- ["A Class-Incremental Learning Method for PCB Defect Detection" (PCB-YOLOX + ERD)](https://ieeexplore.ieee.org/abstract/document/10898042/) — closest PCB-specific precedent for the optional few-shot phase

**Closest related work, checked for novelty conflicts** (full comparison in the research report)
- Yang et al., ["Open-IndDet"](https://ieeexplore.ieee.org/document/11176814/), *IEEE TCSVT* 2026 — ruled out: no PCB data, no few-shot step
- M-GDCD / RaGCD, UniSpector, IC-DefectNCD (2025–2026) — adjacent, cited as related work, not fully overlapping

**Reference implementations** (patterns, not research contributions)
- [Yeo8023/PCB-Defect-Detection](https://github.com/Yeo8023/PCB-Defect-Detection) — standard YOLOv8 fine-tuning
- [cepdnaclk/e23-co543-PCB-Bare-Board-Defect-Detection](https://github.com/cepdnaclk/e23-co543-PCB-Bare-Board-Defect-Detection) — classical contour/trace checks
- [guidy2k6/pcb-defect-detection](https://github.com/guidy2k6/pcb-defect-detection) — SIFT and XOR reference diffing
- [Hisham-Walid/pcb-defect-detection](https://github.com/Hisham-Walid/pcb-defect-detection) — `DATASET.md`/`MODEL_CARD.md` conventions, seeded splits

Full reference list, including repositories not directly used, in [docs/references.md](docs/references.md).
