# PCB Defect Detection — Open-Set & Few-Shot Research

## 1. What PCB boards are

A printed circuit board (PCB) is the flat board inside almost every electronic device — phones, laptops, cars, appliances — that holds thin copper traces connecting electronic components together. Before any components are soldered on, the bare board itself (just the substrate and copper traces) has to be checked for manufacturing defects. This project works with **bare boards**, not assembled ones: no soldering, no components, just the board and its copper pattern.

The defects that occur at this stage have standard names: **open** (a trace that should connect two points but doesn't), **short** (two traces touching that shouldn't), **mouse bite** (a small bite-shaped notch out of a trace), **spur** (an unwanted stray bit of copper sticking off a trace), **spurious copper** (unwanted copper where there should be none), and a hole-related defect that differs by dataset — **pin hole** in one dataset, **missing hole** in another (see §4 — this difference turns out to matter a lot).

## 2. Why the problem exists

Bare-board defects are small, fine-pitch, and easy to miss by eye, especially at the volume modern PCB manufacturing runs at. That's why automated optical inspection (AOI) using computer vision has replaced manual inspection in most fabrication lines. Modern AOI systems are built on object detectors (YOLO, Faster R-CNN, etc.) trained to recognize a fixed list of known defect types from labeled examples.

The problem: a detector trained on a fixed list of defect types has no way to handle a defect type it has never seen. It will either miss it outright or — more dangerously — confidently mislabel it as one of the defect types it does know, which is worse than an obvious miss because nobody reviews a confident wrong answer.

```mermaid
flowchart LR
    A[Bare PCB image] --> B["Closed-set detector<br/>(6 known classes)"]
    B --> C{Matches a<br/>known class?}
    C -->|Yes| D[Classified correctly]
    C -->|No — unseen type| E[Missed, or confidently<br/>mislabeled as a known class]
```

## 3. What has already been done — and where it's already solved

Closed-set detection — given a fixed list of known defect types, find and classify them — is a **solved problem** on the standard benchmark. The field has pushed this to near-saturation:

- Tang et al., ["Online PCB Defect Detector on a New PCB Defect Dataset"](https://arxiv.org/pdf/1902.06197) (2019) introduced **DeepPCB**, the standard 6-class benchmark (1,500 image pairs: open, short, mouse bite, spur, spurious copper, pin hole), with a reported 98.6% mAP baseline (note: at a non-standard IoU>0.33 threshold).
- Wan et al., ["Semi-Supervised Defect Detection Method with Data-Expanding Strategy for PCB Quality Inspection" (DE-SSD)](https://www.mdpi.com/1424-8220/22/20/7971), *Sensors* (2022) — the current closed-set state of the art on DeepPCB, reaching 98.4–98.7% mAP with as few as 50 labeled training samples per class by expanding the training set semi-supervised.
- Multiple other published methods (YOLO-family fine-tunes, Faster R-CNN variants, lightweight re-architectures) independently land in the same 97–99% mAP band. There is essentially nothing left to gain by trying to out-score this benchmark directly.

Everything above assumes the defect being detected is one of the 6 types the model was trained on.

## 4. Where the gap remains

Nobody has published a system that handles a defect type **outside** that fixed list — on PCB data, evaluated properly. Specifically:

- **The literature doesn't test for this.** No paper evaluates a PCB detector with a leave-one-class-out protocol (train on 5 of 6 classes, see what happens to the 6th). This project verified that directly rather than assuming it.
- **An early motivating claim for this project didn't hold up.** DE-SSD was initially thought to name this exact gap as unsolved future work. Reading the actual paper's text (verified against two independent mirrors) shows it only asks for *collecting more labeled examples of new defect types* — a closed-set data-coverage ask, not a call for open-set recognition. The real gap still exists; DE-SSD just isn't the citation for it.
- **The closest competing paper doesn't actually compete.** Open-IndDet (*IEEE TCSVT*, 2026) looked, from its title, like it might already solve exactly this on PCB data. Direct verification of its abstract showed it uses no PCB data at all (only its own synthetic dataset and MVTec) and has no mechanism for learning a flagged defect from a few examples — it only flags/rejects. A few other 2025–2026 papers (M-GDCD/RaGCD, UniSpector, IC-DefectNCD) are adjacent but don't fully overlap either — none combine PCB data, a leave-one-class-out evaluation, and a flag-then-optionally-learn pipeline in one system.
- **One confirmed general weakness to design around:** across the broader (non-PCB) open-set detection literature, a new object type that's visually *similar* to a known class ("near-OOD") tends to get confidently misclassified into that known class rather than flagged — exactly the risk here, since a new PCB defect is usually visually close to an existing one.

Full sourcing and verification trail for all of the above: [`reports/PCB open set defect detection gap.md`](reports/PCB%20open%20set%20defect%20detection%20gap.md).

## 5. How I'm solving the gap

The system being built has two parts, built on a YOLOv8 detector trained on DeepPCB:

1. **Flagging (primary goal).** Rather than trying to name an unseen defect, score every detection for "does this look like any known class, or not" using an energy score computed directly from the detector's own output logits — the same mechanism used in [YolOOD](https://arxiv.org/abs/2212.02081), the closest existing precedent on a YOLO backbone. Evaluated with a leave-one-class-out protocol: train on 5 of DeepPCB's 6 classes, see whether the 6th gets flagged as unusual rather than missed or silently mislabeled. Reported **per class**, not as one aggregate number, specifically to catch the near-OOD failure mode above.
2. **Learning the new type from a few examples (optional, secondary).** Once a defect type has been flagged and a human has labeled a handful of examples (1/5/10/20 shots), adapt the model to actually classify it — freezing/protecting the parts of the network responsible for the defects it already knows, so it doesn't forget them while learning the new one.

```mermaid
flowchart TD
    A[Bare PCB image] --> B["YOLOv8 detector<br/>(5 known classes)"]
    B --> C[Energy score on<br/>detection logits]
    C --> D{Looks like a<br/>known class?}
    D -->|Yes| E[Classify normally]
    D -->|No| F[Flag as unusual —<br/>needs review]
    F -.->|optional: after a human<br/>labels 1–20 examples| G["Few-shot adaptation<br/>(classifier branch protected)"]
    G --> H[New class learned,<br/>without forgetting the old ones]
```

A second, completely separate dataset (PKU-PCB, which has a defect type — "missing hole" — that DeepPCB doesn't) is held out entirely and used only as a final cross-dataset test, with a control to check that a flag is catching real novelty and not just the visual difference between datasets.

```mermaid
flowchart LR
    subgraph D1["DeepPCB (6 classes)"]
        K["5 classes — train normally"]
        U["1 class — hidden,<br/>treated as unknown"]
    end
    D1 --> M[Trained + evaluated model]
    M --> T1["Does the hidden class<br/>get flagged as unusual?"]

    subgraph D2["PKU-PCB (held out entirely)"]
        N["'missing hole' —<br/>genuinely novel class"]
        CT["other 5 classes —<br/>domain-shift control"]
    end
    D2 --> T2[Cross-dataset test]
```

Dataset sourcing was verified separately — where each dataset actually comes from, real license terms, and a re-export pitfall that was caught before it caused a silent labeling bug — in [`reports/PCB defect dataset options.md`](reports/PCB%20defect%20dataset%20options.md).

The exact ordered build plan (environment setup → baseline → leave-one-class-out → flagging → optional few-shot → cross-dataset test → analysis/writing), including every file, deliverable, and tool per phase, is tracked as an active Claude Code plan rather than duplicated here. **Implementation is underway** — Steps 1-3 (environment setup, dataset fetch/verify, closed-set baseline) are in; everything after Phase 0 is still an empty scaffold.

## Repository structure

| Path | Contents |
|---|---|
| `docs/` | All planning and background documents — dataset details, decision history, prior designs, reference list (table in Documentation, below) |
| `research_notes/` | Raw notes from the literature-verification and dataset-sourcing research passes |
| `reports/` | Finished research reports synthesized from `research_notes/` |
| `scripts/` | Dataset fetch/verify (Step 2) and the custom IoU-threshold mAP evaluator (Step 3) are in; scoring/few-shot scripts for later phases are still a placeholder `README.md` |
| `notebooks/` | One notebook per phase, run locally — `00_setup.ipynb` and `01_baseline.ipynb` (Phase 0) done; the rest are still a placeholder `README.md` |
| `configs/` | YOLO dataset configs for DeepPCB and PKU-PCB are in; threshold-calibration configs for Phase 2 are still a placeholder `README.md` |
| `results/` | Small, committed metrics and training records — Phase 0 baseline is in |
| `paper/` | Will hold the final paper draft and figures — currently just a placeholder `README.md` |

Large or regenerable artifacts (raw datasets, trained-model checkpoints, experiment logs) are deliberately **not** stored in this repo — they stay on the local machine in the gitignored `data/`, `checkpoints/` and `logs/` folders. To set up, see `notebooks/00_setup.ipynb`.

## Documentation

| File | Contents |
|---|---|
| [docs/research-plan.md](docs/research-plan.md) | Research question, phases, metrics, comparisons |
| [docs/datasets.md](docs/datasets.md) | Dataset details, class-list mismatches, known traps |
| [docs/decisions-and-open-questions.md](docs/decisions-and-open-questions.md) | How the scope moved, conflicts between source documents, open questions |
| [docs/earlier-designs.md](docs/earlier-designs.md) | Two earlier, superseded product designs, kept because specific phases are reused |
| [docs/references.md](docs/references.md) | Core paper and repository references |
| [docs/pcb_defect_detection_knowledge_base.md](docs/pcb_defect_detection_knowledge_base.md) | Full literature review, decision log, phase-by-phase design, infrastructure notes, glossary |

## References

**Datasets**
- [DeepPCB](https://github.com/tangsanli5201/DeepPCB) — primary dataset, 1,500 image pairs, 6 defect classes, official annotations and evaluation script
- [A PCB Dataset for Defects Detection and Classification](https://www.arxiv.org/abs/1901.08204) — PKU-PCB / HRIPCB, held out as the cross-dataset test set

**Core papers**
- Tang et al., ["Online PCB Defect Detector on a New PCB Defect Dataset"](https://arxiv.org/pdf/1902.06197), 2019 — introduces DeepPCB
- Wan et al., ["Semi-Supervised Defect Detection Method with Data-Expanding Strategy for PCB Quality Inspection" (DE-SSD)](https://www.mdpi.com/1424-8220/22/20/7971), *Sensors* 2022 — current closed-set SOTA on DeepPCB; motivation source, claim corrected in the research report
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

## License

Code in this repository is licensed under [AGPL-3.0](LICENSE), the same license as Ultralytics YOLO, which it builds on. The datasets are not included and keep their own terms: both DeepPCB and PKU-PCB are for research use only.
