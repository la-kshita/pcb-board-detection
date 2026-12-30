# PCB Defect Detection — Open-Set Generalization Research Project
## Technical Knowledge Base & Implementation Handoff Document

**Document status:** Living document, built incrementally. This is Stage 1 — covering all material established through conversation/research phase. Later stages will append implementation artifacts (code, notebooks, experiment results) as they are produced.

**Audience:** This document is written for an AI coding agent (or a human engineer) picking up implementation work on this project with zero prior context. It assumes no memory of any prior conversation. Every claim is sourced or explicitly marked as unverified.

**Legend used throughout this document:**
- `VERIFIED` — confirmed directly from a primary source (paper full text, dataset repo, or official documentation) during research.
- `UNVERIFIED` — stated in a secondary source, or plausible but not independently confirmed.
- `UNKNOWN` — not established at all; must be determined during implementation.
- `REQUIRES INVESTIGATION` — a specific, named open question that needs to be resolved before or during the relevant phase.
- `DECISION (FINAL)` — a choice that has been made and justified; do not re-litigate without new evidence.
- `DECISION (REVERSIBLE)` — a working choice made for pragmatic reasons; revisit if it causes problems.
- `REJECTED` — an approach that was seriously considered and explicitly ruled out, with the reason recorded so it isn't re-proposed.

---

## 1. Project Overview

### 1.1 One-paragraph summary

This project targets PCB (printed circuit board) bare-board surface defect detection, using the DeepPCB dataset as the primary benchmark. The project explicitly does **not** aim to improve closed-set 6-class detection accuracy on DeepPCB — that problem is already solved to near-saturation by prior published work (see Section 3). Instead, the project's contribution is an **open-set recognition and few-shot adaptation system**: can a detector trained on a fixed set of known defect classes (a) recognize when it has encountered a defect type outside that set, rather than silently misclassifying or missing it, and (b) learn to correctly classify that new type from only a handful of labeled examples. This targets a gap explicitly named as unsolved future work by the authors of the current state-of-the-art closed-set method (Wan et al., 2022 — see Section 3.3).

### 1.2 Intended output

A research paper (not a product, not a deployed inspection tool) demonstrating this open-set + few-shot capability, evaluated via a rigorous multi-fold experimental design (Section 6), with results positioned against — not competing with — the existing closed-set SOTA numbers.

### 1.3 What this project is explicitly NOT

- **Not** a "build a 6-class PCB defect detector" engineering exercise. That has been done by multiple existing GitHub repositories and papers to ≥97% mAP. See Section 3 and Section 4.1 for why this was rejected as the research focus.
- **Not** a production AOI (automated optical inspection) deployment pipeline. A deployment-style workflow (image quality gating → detection → classical CV verification → pass/flag reporting) was proposed by the project owner via a flowchart diagram during planning (Section 8) but was evaluated and **not adopted wholesale** — only one component (classical CV structural verification) was extracted for reuse as an experimental baseline/ensemble component within the research system.
- **Not** based on a semi-supervised-learning contribution. This was the original proposed angle and was explicitly rejected after literature review — see Section 4.1.

---

## 2. Source Material Inventory

This section classifies every source material used so far, by type, per the project owner's explicit instruction not to conflate papers, repos, datasets, and pretrained checkpoints.

### 2.1 Datasets

| Name | Type | Status |
|---|---|---|
| DeepPCB | Dataset (with companion paper) | `VERIFIED` — primary dataset for this project |
| PKU-PCB | Dataset | `VERIFIED` (existence and basic stats) via secondary citation in Wan et al. 2022 — not independently inspected yet |

### 2.2 Research papers (peer-reviewed or preprint, read in full or in substantial excerpt)

| Short name | Full citation (as found) | Verification level |
|---|---|---|
| He et al. 2020 (ESANN) | F. He, S. Tang, S. Mehrkanoon, X. Huang, J. Yang, "A Real-time PCB Defect Detector Based on Supervised and Semi-supervised Learning," ESANN 2020 proceedings | `VERIFIED` — full PDF text read |
| Tang et al. 2019 (arXiv/ICIP-style) | S. Tang, F. He, X. Huang, J. Yang, "Online PCB Defect Detector On A New PCB Defect Dataset," arXiv:1902.06197 | `VERIFIED` — this is the DeepPCB dataset's originating paper; excerpts read |
| Wan et al. 2022 (Sensors / DE-SSD) | Y. Wan, L. Gao, X. Li, Y. Gao, "Semi-Supervised Defect Detection Method with Data-Expanding Strategy for PCB Quality Inspection," Sensors 22(20):7971, 2022 | `VERIFIED` — full text read |
| Pham et al. 2023 (Sensors / PCB_SS) | T.T.A. Pham, D.K.T. Thoi, H. Choi, S. Park, "Defect Detection in Printed Circuit Boards Using Semi-Supervised Learning," Sensors 23(6):3246, 2023 | `VERIFIED` — full text read. **Important note:** this paper does NOT use DeepPCB — it uses a private industrial AFVI (automatic final vision inspection) dataset, and performs binary defect/non-defect patch classification, not 6-class object detection. It is relevant only as a pointer to He et al.'s work and as general SSL methodology context. |
| Yao et al. 2023 (Measurement / SLLIP) | N. Yao, Y. Zhao, S.G. Kong, Y. Guo, "PCB defect detection with self-supervised learning of local image patches," Measurement 222:113611, 2023 | `VERIFIED` (abstract-level, via multiple secondary listings) — full text not yet retrieved. Uses self-supervised patch-consistency learning for anomaly *localization* (normal vs. defect), not classification into DeepPCB's named 6-class taxonomy. |
| Liu et al. 2025/2026 (arXiv / HiSIR-Net) | W. Liu, L. Jin, et al., "Towards Pixel-Wise Anomaly Location for High-Resolution PCBA via Self-Supervised Image Reconstruction," arXiv:2512.17296 | `VERIFIED` (abstract + excerpts). Targets **PCBA** (assembled board, component-level) anomaly localization at 4K resolution with normal-only training — a different data domain from DeepPCB's bare-board images. Not a competing work for this project's experiment. |
| ESANN2020-33 proceedings cross-reference | Confirms He et al. 2020 content independently | `VERIFIED` — this is the same paper as the He et al. ESANN entry above, retrieved via a separate PDF route; not a distinct source |

### 2.3 GitHub repositories (implementation references — NOT research papers)

| Repo | Role | Verification level |
|---|---|---|
| `tangsanli5201/DeepPCB` | Official DeepPCB dataset repository | `VERIFIED` — this is the dataset source, companion to Tang et al. 2019 paper |
| `miwaliu/DeepPCB` | A fork/mirror of the DeepPCB dataset | `UNVERIFIED` — found in search, not inspected for differences from the official repo |
| `Neelraj-Reddy/MC-4` | A third-party student/research project applying YOLOv8 to DeepPCB | `VERIFIED` as existing (read its README), reporting ~97% accuracy at 50% confidence threshold with a 1050/300/150 train/val/test split. This is **a GitHub implementation project, not a peer-reviewed paper** — treat its reported numbers as informal/unverified by peer review. |
| Roboflow Universe `deeppcb-4dhir-m90vt` | A YOLO-format re-export of DeepPCB, with class mapping `{1:'open', 2:'short', 3:'mousebite', 4:'spur', 5:'copper', 6:'pin-hole'}` | `VERIFIED` as existing; licensed CC BY 4.0 per its listing. Useful as a ready-made YOLO-format conversion of DeepPCB, avoiding a manual annotation-format conversion step. |

### 2.4 Diagrams / project-owner-authored materials (NOT research papers, NOT verified methodology)

| Item | Nature | Status |
|---|---|---|
| AOI deployment flowchart (uploaded image) | A flowchart authored by the project owner (not from any paper or repo) describing a proposed end-to-end inspection pipeline: image quality gating → YOLOv8 6-class detection → classical CV verification (contour hierarchy analysis, dilation-based trace analysis) → optional golden-template SIFT alignment + XOR differencing → report generation → pass/flag decision | `UNVERIFIED as a methodology` — this is a design proposal, not a validated technique. It was evaluated against the research plan and **partially adopted**: see Section 8 for the full evaluation and what was kept vs. discarded. |

### 2.5 Code / notebooks / experiment artifacts

**Status: `NOT STARTED`.** As of this document's writing, no code, notebooks, trained models, or experiment results exist. This document precedes all implementation work. Phase 0 (Section 6.1) is the first implementation step.

---

## 3. Literature Review — Detailed

### 3.1 DeepPCB dataset (Tang et al., 2019 / `tangsanli5201/DeepPCB`)

`VERIFIED` facts about the dataset:
- Contains 1,500 image pairs; each pair consists of a defect-free template image and an aligned, defective tested image.
- Images are 640×640 pixels, obtained from a linear-scan CCD at approximately 48 pixels per millimetre resolution.
- Six defect classes are annotated: **open, short, mousebite, spur, spurious copper (also written "copper" in some class-mapping files), and pin hole**. (Note the exact string used varies slightly by source: the official repo's inference format uses `open,short,mousebite,spur,copper,pin-hole`; the papers write "pin hole" and "spurious copper" as two words.)
- Standard split used across the literature: 1,000 image pairs for training, 500 for test.
- Each tested image contains roughly 3 to 12 defects; a mix of real and manually-augmented artificial defects (the manual augmentation is confirmed in Tang et al. 2019 — "we manually augment some artificial defects on each tested image according to the PCB defect patterns").
- Evaluation protocol: mean Average Precision (mAP), with a detection counted correct only if IoU with a ground-truth box of the same class exceeds 0.33 (this threshold is lower than the common COCO 0.5 default — important for anyone reproducing baseline numbers).
- License: dataset usage is restricted to **research purposes only**, per the repo's own statement.

### 3.2 He et al. 2020 (ESANN) — the dataset's own semi-supervised follow-up

This is the single most important paper for this project's planning, because it directly anticipated — and already executed — the project's originally-proposed angle.

`VERIFIED` architecture and method details:
- Proposes a "Group Pyramid Pooling" (GPP) module, built on a VGG16-tiny backbone, operating on **pairs** of template and tested images.
- Mechanism: convolutional backbone extracts features from both template and tested image independently; a **feature subtraction** step computes the difference between the two feature maps; GPP module then pools this difference at multiple resolutions to predict defects at different scales.
- **Semi-supervised extension:** uses a Mean-Teacher-style framework (teacher model shares architecture with the detector; teacher parameters are an exponential moving average of the student/detector's parameters). For labeled image pairs, standard supervised detection loss is used. For unlabeled image pairs, a consistency loss between the teacher's and the student/detector's predictions is used.
- `VERIFIED` results: Table 1 in the paper reports **98.6% mAP at 62 FPS** on the full 1,000-sample training set (their best "ours-MP" configuration), beating SSD (95.9%), YOLO (92.6%), and roughly matching Faster R-CNN (97.6%) while being far faster.
- `VERIFIED` semi-supervised results (Table 2): with only 50 labeled samples, their semi-supervised model (SSDsemi) reaches 89.3% mAP vs. 86.5% for the fully-supervised-only version (SSDfull) on the same 50 samples; at 100 labeled samples, 92.4% vs. 90.7%; at 1000 labeled samples, both converge to 98.6%.

**Why this matters for this project's decisions:** this paper combines (a) template-pair differencing and (b) semi-supervised learning, on DeepPCB's own 6-class taxonomy — which is exactly what was originally proposed as this project's novel contribution before literature review. This is `REJECTED` as a research direction for this project; see Section 4.1.

### 3.3 Wan et al. 2022 (Sensors) — DE-SSD — current closed-set SOTA

`VERIFIED` details:
- Uses YOLOv5 (specifically YOLOv5x, 87.7M parameters, 284 layers) as the base detector, not a custom architecture.
- Two main contributions: (1) **BA-SSL** — a semi-supervised learning framework with a *batch-adding strategy* for introducing unlabeled data gradually (to avoid the destabilization that happens when all unlabeled data is added at once) and a *dynamic threshold strategy* for pseudo-label confidence selection; (2) **DE (Data-Expanding) strategy** — uses negative (defect-free) samples derived from an auxiliary dataset (PKU-PCB) to expand the effective training set, after processing those auxiliary images (clip → grayscale → mean-blur denoise → unsharp-mask sharpen → threshold binarize → erosion/dilation smoothing) to visually resemble DeepPCB's binarized image style.
- `VERIFIED` results: DE-SSD achieves **98.4% mAP with only 50 labeled samples**, 98.6% at 100, 98.7% at 200, and 98.7% at the full 1000 — i.e., accuracy at 50 labels is already within 0.3 points of accuracy at full data. This beats their own YOLOv5 baseline (93.7% at 50 labels) by a wide margin, and slightly beats or matches He et al.'s SSD-based approach (98.6% at full data; DE-SSD reports only a 0.1% improvement over SSD at full data, but notes SSD requires template-pair inputs while DE-SSD does not).
- Ablation results confirm both components (BA-SSL and DE) are individually helpful and jointly necessary — removing either degrades performance, especially at low label counts.
- **`VERIFIED` — the paper's own explicitly stated limitation and future work** (this is the direct textual justification for this project's pivot): *"the selected PCB datasets only contain seven [sic — likely means six, or counts PKU-PCB's union] types of defects but do not consider many other types of defects, such as dotted defects, line defects, and so on... the researchers should collect more kinds of samples and develop the method further aiming at new kinds of defects."*

### 3.4 Pham et al. 2023 (Sensors / PCB_SS) — relevant but not directly comparable

`VERIFIED`: this paper is **not on DeepPCB**. It uses a private dataset collected from an AFVI (automatic final vision inspection) system at a named company (Pixel Inc., South Korea), performs **binary** classification (defect vs. non-defect) on 100×100 pixel cropped patches — not 6-class object detection. It uses FixMatch-style semi-supervised learning (two augmentation views, pseudo-labeling with a confidence threshold, WideResNet-28-2 backbone). Its relevance to this project is limited to: (a) it cites He et al. 2020 directly, confirming He et al.'s role as the original template-pair SSL work on DeepPCB, and (b) it demonstrates SSL robustness to noisy/incorrect labels, which is a tangential but not directly reused finding here.

### 3.5 Yao et al. 2023 (Measurement / SLLIP) and Liu et al. (HiSIR-Net) — adjacent self-supervised anomaly work

Both papers were checked specifically to confirm they do not pre-empt this project's open-set/few-shot experiment.
- **SLLIP** (`VERIFIED` at abstract level): uses self-supervised learning of local image patches (relative position estimation, spatially-adjacent similarity, k-means clustering of patch features) to learn a feature-consistency model between local patches and their surrounding context, then flags anomalies via a patch-completion-network feature mismatch. This is binary anomaly localization (normal vs. defective region), not a study of generalizing across a fixed, named defect taxonomy with held-out classes. `REQUIRES INVESTIGATION`: full paper text has not yet been read — only abstract/listing-level information is confirmed. Should be read in full before final paper submission to confirm no overlap with the leave-one-class-out experiment design.
- **HiSIR-Net** (`VERIFIED` at abstract/excerpt level): targets PCBA (assembled board) anomaly localization at pixel level, 4K resolution, normal-only training split — a different data domain (component-level assembly defects, not bare-board surface defects) from DeepPCB. Low risk of direct overlap.

### 3.6 Summary table — mAP benchmarks on DeepPCB (closed-set, all known)

| Method | Labeled samples | mAP | Source |
|---|---|---|---|
| Image Processing baseline (I.P.) | 1000 (full) | 89.3% | Tang et al. 2019 / He et al. 2020 |
| YOLO (original, v1-era) | 1000 (full) | 92.6% | He et al. 2020 |
| SSD | 1000 (full) | 95.9% | He et al. 2020 |
| Faster R-CNN | 1000 (full) | 97.6% | He et al. 2020 |
| He et al. (GPP, "ours-MP") | 1000 (full) | **98.6%** at 62 FPS | He et al. 2020 |
| He et al. semi-supervised (SSDsemi) | 50 | 89.3% | He et al. 2020 |
| He et al. semi-supervised (SSDsemi) | 100 | 92.4% | He et al. 2020 |
| YOLOv5 baseline (Wan et al.'s own baseline) | 50 | 93.7% | Wan et al. 2022 |
| DE-SSD | 50 | **98.4%** | Wan et al. 2022 |
| DE-SSD | 1000 (full) | 98.7% | Wan et al. 2022 |
| `UNVERIFIED` — MC-4 repo (YOLOv8, informal, non-peer-reviewed) | 1050 (their split) | ~97% @ 50% confidence | `Neelraj-Reddy/MC-4` GitHub README |

**Conclusion drawn from this table, `DECISION (FINAL)`:** closed-set 6-class detection on DeepPCB is saturated at ~97-99% mAP even with as few as 50 labeled samples when any reasonable semi-supervised technique is used. Any new paper proposing to improve this number, or to apply semi-supervised learning or template-pair differencing to this closed-set task, will not constitute a publishable contribution. This conclusion is the direct basis for Section 4's pivot decision.

---

## 4. Decision Log

This section records the reasoning trail, including rejected paths, so the rationale is not lost.

### 4.1 `REJECTED`: Semi-supervised learning / template-pair differencing as the core contribution

**Original proposal considered:** combine template/test-pair differencing with semi-supervised learning to reduce the labeled-data requirement on DeepPCB's 6-class task.

**Why rejected:** Section 3.2 and 3.3 show this exact combination (and stronger variants of it) has already been published, by the dataset's own originating team (He et al., 2020) and then improved upon by a dedicated follow-up (Wan et al.'s DE-SSD, 2022), reaching 98.4-98.7% mAP with as few as 50 labeled samples. There is no meaningful gap left in this specific direction. This was confirmed via direct full-text reading of both papers, not abstract-level assumption.

### 4.2 `REJECTED`: Build-first, find-novelty-later approach

**Original proposal considered:** build a working YOLOv8 6-class detector first, then look for a differentiating angle afterward.

**Why rejected:** for a research-paper goal specifically (as opposed to a portfolio/engineering goal), this risks sinking implementation time into infrastructure that may not serve the eventual research question, and risks discovering saturation/overlap only after significant work is done. `DECISION (FINAL)`: literature review must precede and determine the research question before implementation begins. (Note: a quick sanity-check baseline, Phase 0, is still built early — see Section 6.1 — but this is explicitly scoped as a pipeline-validation step, not exploratory novelty-seeking.)

### 4.3 `DECISION (FINAL)`: Pivot to open-set recognition + few-shot adaptation

**Rationale:** directly grounded in Wan et al. 2022's own stated future-work gap (Section 3.3) — no existing published work on DeepPCB tests whether a detector can recognize or cheaply learn a genuinely novel defect category outside its trained taxonomy. Confirmed absent in the two adjacent self-supervised anomaly papers checked (Section 3.5), modulo the `REQUIRES INVESTIGATION` flag on SLLIP's full text.

**Precise research question:** *Can a PCB defect detector trained on a fixed set of 5 known defect classes (a) flag detections of a 6th, unseen defect type as "novel" rather than silently misclassifying or missing them, and (b) adapt to correctly classify that 6th type using only a small number (1-20) of newly labeled examples, without substantially degrading performance on the original 5 known classes?*

### 4.4 `DECISION (FINAL)`: A standard closed-set detector cannot "generalize" to an unseen class by itself

**Technical reasoning:** YOLOv8, like all standard closed-set object detectors, has a fixed-size classification output head (N classes in, N classes out, set at training time). It has no architectural capacity to predict a class absent from its training label space, regardless of training strategy. Therefore the system must be explicitly two-part:
1. A closed-set YOLOv8 detector trained on 5 known classes (localization + classification among the known 5).
2. A separate **open-set novelty-scoring module** layered on top, whose job is to look at each detection and decide "known class" vs. "novel/unknown," using signals orthogonal to the closed-set softmax output (since that output cannot represent "none of the above" reliably by default).

This two-part structure is `DECISION (FINAL)` and should not be re-simplified back into "just train YOLO and see if it generalizes" — that framing is not well-posed.

### 4.5 `DECISION (FINAL)`: Base detector = YOLOv8 (not YOLOv11 or newer)

**Reasoning:**
1. **Comparability with existing literature:** the papers forming this project's benchmark context use YOLOv5 (Wan et al.) and informal YOLOv8 usage exists in the GitHub ecosystem (MC-4 repo) and across much of the broader recent PCB-defect-detection literature. YOLOv8 keeps the project's closed-set numbers easily comparable to the field.
2. **Tooling maturity:** at the time of this decision, YOLOv8 (released 2023) has had more time to accumulate third-party open-set/anomaly-detection extensions and community tooling than YOLOv11 (released September 2024), which matters because Section 6.3's novelty-scoring module needs to hook into backbone features.
3. **Empirical evidence does not show a reliable YOLOv11 advantage on specialized/small datasets.** General benchmarks (COCO) show YOLO11 edging out YOLOv8 on mAP, but domain-specific comparative studies are mixed — one underwater-vision study found no significant version-to-version difference when trained on the same data; one tree-detection study (UAV/LiDAR-derived imagery) found YOLOv8 consistently outperforming YOLOv11 across all metrics, especially at larger model sizes. Given DeepPCB is a small, specialized, already-saturated dataset, there is no strong reason to expect YOLOv11's general-benchmark gains to transfer, and the project's research contribution does not depend on raw detector version.

**Noted caveat, `REQUIRES INVESTIGATION` as a stretch-goal ablation:** if time permits near the end of the project, re-running the novelty-scoring pipeline on a YOLOv11 backbone as a robustness/generality check would strengthen the paper, but this is explicitly secondary to the core contribution and should not block the main timeline.

**Also noted:** established open-set object detection methods in the broader (non-PCB) literature — e.g., OpenDet, ORE (Open World Object Detection), OW-DETR — are typically built on Faster R-CNN or Deformable DETR backbones in their original papers, not YOLO. This project's choice to build its own open-set scoring mechanism on a YOLOv8 backbone is a deliberate, novel combination for this specific application, not a replication of those methods' exact architecture. `UNKNOWN` / `REQUIRES INVESTIGATION`: whether to also implement a Faster R-CNN variant as a secondary backbone for stronger comparability to that literature is an open scoping decision — treated as a stretch goal, not required for a first draft.

### 4.6 `DECISION (REVERSIBLE)`: Colab as the development environment

The project will be implemented in Google Colab notebooks. This drives several practical decisions (Section 7): Google Drive as persistent storage, Weights & Biases for experiment tracking (since Colab sessions are not reliably persistent), frequent checkpointing with resume support, and splitting work across multiple notebooks (one per phase) rather than one monolithic notebook.

---

## 5. Datasets — Implementation-Relevant Details

### 5.1 DeepPCB

- Source repo: `tangsanli5201/DeepPCB` (official). A YOLO-format re-export exists at Roboflow Universe (`deeppcb-4dhir-m90vt`, CC BY 4.0) — `DECISION (REVERSIBLE)`: use this re-export to skip manual annotation-format conversion, but **verify its class index mapping and box coordinate format matches the official repo's ground truth before trusting it**, since re-exports can introduce silent errors. This verification is `REQUIRES INVESTIGATION` and should be the first concrete implementation task.
- 6 classes: open, short, mousebite, spur, spurious copper ("copper" in short form), pin hole ("pin-hole" in short form).
- 1000 train / 500 test pairs is the standard split; `DECISION (FINAL)` — use this exact split for the Phase 0 baseline to stay comparable to all cited literature.
- Images are paired (template + tested); for this project's main experiments (Phases 1-4), the **tested image alone** is the input to the closed-set and open-set detector pipeline (the project is not reusing the template-pair-differencing mechanism as a core method, per Section 4.1 — though see Section 8 for a possible classical-CV reuse of template comparison as an auxiliary baseline).

### 5.2 PKU-PCB

- `UNVERIFIED` / `REQUIRES INVESTIGATION`: all details below are sourced secondhand from Wan et al. 2022's description of it as their auxiliary dataset, not from direct inspection of PKU-PCB itself. Before Phase 4 begins, the actual PKU-PCB repository/release must be located and its format independently confirmed.
- Per Wan et al.: 1,386 PCB samples, synthetic defects manually added onto template images by the dataset creators (Peking University), each image wider than 3000 pixels, RGB color images with a green background (contrasting with DeepPCB's black-and-white, white-background binarized images).
- 6 defect classes, 5 shared in name with DeepPCB (open, short, mouse bite, spur, spurious copper) and one differing: PKU-PCB's 6th class is "**missing hole**" vs. DeepPCB's "**pin hole**" — these are different defect concepts, not just a naming variation, and this is exactly the property this project intends to exploit: PKU-PCB's "missing hole" is usable as a genuinely novel, cross-dataset defect category for Phase 4 (Section 6.5), since it does not exist in DeepPCB in any form.
- Each PKU-PCB sample has only ~2-3 defects, vs. DeepPCB's 3-12 — a distributional difference to account for when sampling few-shot examples in Phase 4.
- `REQUIRES INVESTIGATION`: exact download location/license terms for PKU-PCB. Wan et al.'s paper does not specify this in the excerpts retrieved so far.

---

## 6. Experimental Design — Phase by Phase

### 6.1 Phase 0 — Setup and baseline reproduction

**Goal:** validate the data pipeline and training setup; not part of the research contribution itself.

**Tasks:**
1. Set up Colab environment: install `ultralytics`, mount Google Drive, set up Weights & Biases logging.
2. Acquire DeepPCB (via official repo or verified Roboflow re-export) and PKU-PCB; convert both to a consistent YOLO-format label schema.
3. Train a single vanilla YOLOv8 model on all 6 DeepPCB classes, full 1000/500 split, standard hyperparameters.
4. **Acceptance criterion:** resulting mAP should land in the ~97-99% range established in Section 3.6. If significantly below this, the pipeline (likely the annotation conversion or training config) has a bug that must be fixed before proceeding — do not continue to Phase 1 with an unverified pipeline.

**Open implementation choices (`UNKNOWN`, to be decided during Phase 0):** YOLOv8 model size (n/s/m/l/x — Wan et al.'s DE-SSD used the large YOLOv5x; this project should pick a size balancing Colab's GPU/time constraints against reproducibility, and record the choice), exact hyperparameters (learning rate, epochs, augmentation settings), training/val split handling if a validation set separate from the standard test set is desired for hyperparameter tuning.

### 6.2 Phase 1 — Leave-one-class-out closed-set models

**Goal:** produce 6 independently-trained 5-class models (one fold per held-out class) and characterize baseline failure modes on the held-out class.

**Tasks:**
1. For each of the 6 classes, construct a training set with that class's annotations removed (keep images containing other visible defects; for images where the *only* annotated defect is the held-out class, exclude those images from training entirely — `DECISION (FINAL)`, reasoning: an image with its only defect's label removed would otherwise train the model that "no defect is present here," which is actively wrong supervision).
2. Train 6 YOLOv8 models (same hyperparameters as Phase 0's baseline, held constant across folds for fair comparison).
3. Confirm closed-set performance on the retained 5 classes does not meaningfully degrade vs. the 6-class Phase 0 baseline — report this as a basic validity check.
4. Run inference on test images containing the held-out class. Categorize each case into: (a) missed entirely (no box predicted), (b) detected but misclassified as one of the 5 known classes (the most concerning failure mode — confidently wrong), (c) detected with low/ambiguous confidence. Tabulate this breakdown per fold.

**This phase's output is a standalone reportable result** even before Phase 2's novelty-scoring layer is built.

### 6.3 Phase 2 — Open-set novelty scoring (core research contribution)

**Goal:** build and evaluate a mechanism that flags detections of the held-out class as "novel" rather than misclassifying them.

**Tasks:**
1. Implement a learned novelty-scoring mechanism. `DECISION (REVERSIBLE)` — start with one of:
   - **Feature-distance approach:** extract backbone feature embeddings for each detected box (from a late YOLOv8 layer); compute distance (Euclidean or Mahalanobis) to the nearest known-class centroid computed from training data; large distance from all 5 centroids → flag as novel.
   - **Energy-based OOD score:** compute an energy score (e.g., negative log-sum-exp of classification logits, or simple max-logit) on the detection head's output; low confidence across all known classes → flag as novel.
   - Recommendation: implement whichever is faster to get working first; treat the other as an ablation/comparison once the first is validated, not as parallel primary work.
2. Calibrate the novel/known decision threshold using **only known-class validation data** — `DECISION (FINAL)`, to avoid leakage: the held-out class's examples must never be used to tune the threshold, only to evaluate it, or the open-set evaluation becomes invalid.
3. Evaluate using AUROC and AUPR, treating "is this detection from the held-out class" as the binary positive label, computed per fold (per held-out class), then averaged across all 6 folds with reported standard deviation — a single-fold result is not acceptable for the final paper, per the project owner's own stated concern about cherry-picking.
4. **Classical CV baseline/ensemble component** (adopted from the flowchart evaluation, Section 8): implement a non-learned structural-irregularity score using contour hierarchy analysis and dilation-based trace-continuity analysis. Evaluate this alone as a baseline novelty detector (does a simple hand-crafted heuristic already catch novel defects reasonably well, which the learned method needs to beat), and evaluate a combination/ensemble of the classical score with the learned score (does combining them improve AUROC/AUPR over either alone). Both the "improvement" and "no improvement" outcomes are reportable results.

**This is explicitly flagged as the phase carrying the most research risk** — if the first-attempt mechanism doesn't cleanly separate known from novel classes, budget time for iteration (trying the alternative scoring mechanism, adjusting feature layer choice, etc.) rather than assuming the first implementation is final.

### 6.4 Phase 3 — Few-shot adaptation

**Goal:** measure how cheaply the system can learn to correctly classify the held-out class once a small number of labeled examples become available, and what it costs in terms of forgetting.

**Tasks:**
1. For each fold, sample 1, 5, 10, and 20 labeled examples of the held-out class.
2. Fine-tune (detection head only, or a small newly-added output unit, with backbone frozen — `UNKNOWN`, to be decided empirically which works better) on the 5 known classes plus the K new-class shots, using one fixed training recipe across all shot-counts and folds.
3. Measure: (a) accuracy/mAP on the new class as a function of shot count, (b) degradation in accuracy on the original 5 known classes after this fine-tuning step (catastrophic forgetting) — both must be reported, not just (a).
4. **Baseline for comparison:** retrain a full 6-class model from scratch using the same small number of new-class examples plus the complete original 5-class training data. This answers the practically important question of whether the incremental/few-shot approach is worth its added complexity vs. simply retraining — anticipate this as a direct reviewer question.

### 6.5 Phase 4 — Cross-dataset novel class (using PKU-PCB)

**Goal:** a harder, more realistic novelty test using a genuinely different data source rather than an artificially withheld same-dataset class.

**Tasks:**
1. Using PKU-PCB's "missing hole" class (confirmed absent from DeepPCB in any form — Section 5.2) as the novel class, repeat the Phase 2 (novelty scoring) and Phase 3 (few-shot adaptation) pipelines.
2. This test is expected, and should be reported, as harder than the within-dataset version — due to genuine domain shift (color vs. grayscale, background color, resolution, differing defect density per image). This is an informative result to report honestly, not a failure to paper over.
3. `REQUIRES INVESTIGATION` before this phase can begin: resolving PKU-PCB's actual source/format/license (Section 5.2).

### 6.6 Phase 5 — Analysis and writing

**Goal:** assemble all results into a paper.

**Tasks:**
1. Core result tables: closed-set mAP per fold (Phase 1), novelty AUROC/AUPR per fold mean±std (Phase 2), few-shot accuracy curves per fold (Phase 3), cross-dataset novelty result (Phase 4).
2. Ablations: learned novelty scorer vs. naive softmax-confidence thresholding vs. classical-CV-only vs. ensemble (Section 6.3); sensitivity to YOLOv8 model size, if time permits also to backbone architecture (Section 4.5's stretch-goal caveat).
3. Qualitative figures: held-out-class example images with novelty scores/heatmaps overlaid.
4. Paper structure: motivation (grounded in Wan et al. 2022's explicitly stated future-work gap, Section 3.3), related work (positioning against He et al. 2020, Wan et al. 2022, Pham et al. 2023, Yao et al. 2023 as addressing a different, already-saturated question — not as direct competitors on the same metric), method, experiments, discussion/limitations (domain gap results from Phase 4, forgetting costs from Phase 3), conclusion.

---

## 7. Infrastructure Notes — Google Colab Specifics

- **Persistent storage:** mount Google Drive at the start of every session; store all data, checkpoints, logs, and results under Drive, not the Colab VM's local disk (which is wiped on disconnect).
- **Package installation:** must be re-run at the start of every session (`pip install ultralytics` etc.); maintain a `requirements.txt` in Drive.
- **Session limits:** free-tier Colab disconnects after ~12 hours max, often sooner if idle; GPU availability is not guaranteed. Given the project's ~15-20+ total training runs (6 Phase-1 folds, Phase 3's shot-count variants ×6 folds, ablations), design every training script to be resumable (Ultralytics YOLO's `resume=True`), checkpoint frequently (every epoch or every few epochs, saved to Drive), and treat each fold/run as an independently restartable unit.
- `DECISION (REVERSIBLE)`: consider Colab Pro/Pro+ for longer runtimes and more reliable GPU access, given the training volume.
- **Experiment tracking:** use Weights & Biases (free tier) from the start — it logs to the cloud independent of the Colab session, so metrics survive a VM disconnect even if the notebook state doesn't.
- **Local disk for I/O speed:** copy the dataset from Drive to the Colab VM's local `/content/` disk at the start of each session for faster training I/O; don't train directly against files stored on Drive.
- **Notebook structure:** one notebook per phase (`01_baseline.ipynb` through `06_analysis.ipynb` or similar), each saving outputs to Drive so later notebooks can load prior results rather than rerun everything; this also limits the blast radius of any single crash.

---

## 8. Evaluation of the Project-Owner-Authored Flowchart (Section 2.4 item)

This flowchart was proposed by the project owner as a possible workflow and was evaluated against the research plan above. Recorded here for completeness since it directly shaped Phase 2's design (Section 6.3).

**What the flowchart describes:** a deployment-oriented AOI pipeline — image quality gating (blur/exposure/glare/framing checks) → reject-and-request-retake loop → YOLOv8 6-class detection → classical CV verification stage (contour hierarchy analysis to verify missing-hole-type defects; dilation-based trace analysis to count trace intersections and help distinguish defect types) → conditional golden-template branch (if a reference image is available: SIFT-based alignment, then XOR image differencing, then comparison/false-positive filtering; if not available: skip straight to aggregation) → aggregate verified detections → generate an inspection report (bounding box overlays, defect class/location, confidence scores, inspection limitations) → pass/flag decision → display to user.

**Evaluation outcome, `DECISION (FINAL)`:**
- **Not adopted as a whole.** The flowchart assumes a fixed, closed 6-class taxonomy throughout (it has no mechanism for "this doesn't match any known class"), which is incompatible with this project's actual research question. It is a reasonable design for a *deployment/product* system, which is explicitly out of scope (Section 1.3).
- **One labeling inconsistency noted:** the flowchart lists "Missing Hole" as a DeepPCB class, but DeepPCB's 6th class is actually "pin hole" (Section 5.1) — "missing hole" is PKU-PCB's class name (Section 5.2). If the flowchart was intended to describe a DeepPCB-only system, this is a bug; if it was intended to describe a merged-taxonomy system, that should be stated explicitly. As written, treat this as an unresolved naming inconsistency, not a deliberate design choice, unless confirmed otherwise.
- **The golden-template SIFT+XOR branch** is functionally a classical-CV re-implementation of the same template-pair-differencing idea already published by He et al. 2020 (via learned feature subtraction instead of classical image differencing). Not novel; not adopted as a core method, consistent with Section 4.1's rejection of the template-pair angle as a primary contribution.
- **What WAS adopted:** the classical CV verification block's two components — contour hierarchy analysis and dilation-based trace analysis — were extracted and repurposed as (a) a non-learned baseline for the Phase 2 novelty-scoring evaluation, and (b) a candidate component for a learned+classical ensemble novelty score. This is because these are structural/topological signals independent of what YOLO's learned features capture, making them a legitimately different and useful comparison point for the open-set detection task specifically — see Section 6.3, task 4.

---

## 9. Open Questions Requiring Investigation Before/During Implementation

Consolidated list, cross-referenced to where each arose:

1. **(Section 5.1)** Verify the Roboflow YOLO-format re-export of DeepPCB matches the official repo's ground truth exactly (class indices, box coordinates) before relying on it to skip manual conversion.
2. **(Section 5.2)** Locate and independently confirm PKU-PCB's actual source repository/release, image format, annotation format, and license terms — currently known only secondhand via Wan et al. 2022's description.
3. **(Section 6.1)** Choose YOLOv8 model size (n/s/m/l/x) and finalize baseline hyperparameters; record the choice and reasoning once made.
4. **(Section 6.3)** Choose and validate the first novelty-scoring mechanism (feature-distance vs. energy-based) — this is the core research-risk item; expect iteration.
5. **(Section 6.4)** Determine empirically whether few-shot fine-tuning should freeze the backbone and only update the detection head, or allow broader fine-tuning — likely requires a small pilot experiment rather than a decision made in advance.
6. **(Section 3.5)** Read SLLIP (Yao et al. 2023) in full (not just abstract) before final paper submission, to fully confirm no overlap with this project's leave-one-class-out experimental design.
7. **(Section 4.5)** Decide whether a secondary backbone (YOLOv11 robustness check, and/or a Faster R-CNN variant for comparability with the broader open-set-detection literature) is in scope as a stretch goal, given time constraints — not required for a first draft.

---

## 10. Glossary

- **mAP** — mean Average Precision; the standard object-detection accuracy metric used throughout the cited literature.
- **AUROC / AUPR** — Area Under the ROC Curve / Area Under the Precision-Recall Curve; standard metrics for binary (here: known-vs-novel) classification/detection quality, to be used for the open-set evaluation in Phase 2.
- **Closed-set detection** — a detector trained to recognize only a fixed, predetermined set of classes; cannot represent "none of the above" by default.
- **Open-set recognition** — the task of recognizing when an input does not belong to any of the classes seen during training, rather than forcing a (wrong) classification into one of them.
- **Few-shot adaptation** — learning to handle a new class or task using only a small number of labeled examples.
- **Catastrophic forgetting** — the degradation of a model's performance on previously-learned classes/tasks when it is fine-tuned on new data.
- **Leave-one-class-out** — an evaluation protocol in which each class is held out of training in turn, producing one fold per class, so results aren't dependent on which single class happened to be excluded.
- **AOI** — Automated Optical Inspection; the general industrial category of visual PCB inspection systems, of which the rejected flowchart (Section 8) was a proposed design.
- **GPP** — Group Pyramid Pooling; the custom multi-resolution feature-pooling module proposed by He et al. 2020.
- **BA-SSL / DE-SSD** — Batch-Adding Semi-Supervised Learning / Data-Expanding Semi-Supervised Detection; Wan et al. 2022's method name and its sub-component.
- **SLLIP** — Self-supervised Learning of Local Image Patches; Yao et al. 2023's method name.

---

*End of Stage 1. Awaiting further staged material from project owner to extend this document (e.g., implementation code, notebook contents, newly read papers, additional design diagrams).*
