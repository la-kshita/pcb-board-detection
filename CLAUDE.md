# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current state

As of 31 Dec 2026, implementation is underway. The ordered workflow (exact files, deliverables, tech stack per step) is in the Claude Code plan file at `C:\Users\laksh\.claude\plans\cryptic-fluttering-pie.md`. Read it before implementation work; it supersedes the phase summaries below if they disagree. Plan "Steps" are offset from research "Phases": Step 3 = Phase 0, Step 4 = Phase 1, and so on.

| Step | Status |
|---|---|
| 1. Environment setup | Done: local `.venv` with GPU PyTorch; `notebooks/00_setup.ipynb` has been run (RTX 5050 Laptop found) |
| 2. Data | DeepPCB downloaded to `data/deeppcb_yolo` and verified (1000 train / 499 test). PKU-PCB not downloaded: run `scripts/fetch_pkupcb_corrected.py` (about 960 MB) before Phase 4 |
| 3. Phase 0 baseline | Done, gate passed (31 Dec 2026): YOLOv8s, 100 epochs, mAP@0.5 = 0.972, mAP@IoU>0.33 = 0.978 (`results/phase0_metrics.json`). Training record in `results/phase0/`. `best.pt` was selected on the test set, but the best epoch was the last one (`best.pt` and `last.pt` weights are identical), so that didn't change the score. Single seed: a paper number needs at least 3 |
| 4-8. Phases 1-5 | Not started |

**Next:** carve a validation split out of the 1000 training images, then build Phase 1 (leave-one-class-out). A checked box in `scripts/README.md` or `notebooks/README.md` means the file is written, not that it was run; update those checklists and this table as steps land.

Folders: `docs/` (planning, see table below) · `reports/` and `research_notes/` (two research passes: novelty/literature claims, and dataset sourcing/licenses) · `scripts/`, `notebooks/`, `configs/` (code) · `results/`, `paper/` (still only placeholder READMEs).

There is no build, lint, or test tooling. The code runs locally on the Windows machine, in `.venv`.

## Start here

Read [README.md](README.md) first. Then, in `docs/`, read only the file you need:

| File | What it holds |
|---|---|
| [docs/research-plan.md](docs/research-plan.md) | Current plan: research question, phases, metrics, comparisons |
| [docs/datasets.md](docs/datasets.md) | Dataset details, class-list mismatches, known traps |
| [docs/decisions-and-open-questions.md](docs/decisions-and-open-questions.md) | How the scope moved across three earlier chats, conflicts between those documents, unresolved questions for the project owner (L) |
| [docs/earlier-designs.md](docs/earlier-designs.md) | Two earlier, now-superseded product designs, kept because specific phases are reused |
| [docs/references.md](docs/references.md) | Papers and reference GitHub repos |
| [docs/pcb_defect_detection_knowledge_base.md](docs/pcb_defect_detection_knowledge_base.md) | The most detailed source document — full literature review, decision log with reasoning, phase-by-phase experimental design, Colab infrastructure notes, glossary |

The shorter `docs/` files are a compiled digest of three Claude-chat artifacts; the knowledge base is the original, more complete handoff document written for an agent with zero prior context. When the digest and the knowledge base disagree, the knowledge base has the fuller reasoning — but `decisions-and-open-questions.md` is the one tracking unresolved conflicts, so check it either way.

## The research question

Closed-set PCB defect detectors (YOLOv8 etc.) on the DeepPCB 6-class benchmark are already saturated (~97-99% mAP) — this project deliberately does not target that. The actual question: can a detector trained on a fixed set of known defect classes (a) **flag** a defect type outside that set as unusual/needing review, instead of silently misclassifying or missing it, and (b) optionally learn that new class from a handful of labeled examples? Part (a) is the primary goal; part (b) is secondary/optional. The deliverable is a research paper, not a deployed tool.

Phases (full detail in docs/research-plan.md / knowledge base §6, exact files/tech in the Claude Code plan file above): 0) YOLOv8 baseline on all 6 DeepPCB classes · 1) six leave-one-class-out 5-class models · 2) novelty/flagging scoring on top of each 5-class model (the core, highest-risk contribution) · 3) few-shot adaptation to the held-out class (optional) · 4) repeat 2-3 cross-dataset using PKU-PCB's "missing hole" as a genuinely novel class · 5) analysis and writing.

## Things that will trip you up

- **"6 defect classes" is ambiguous** — it means different lists in different documents. DeepPCB's 6th class is **pin hole**; PKU-PCB's is **missing hole** — these are different defects, not a naming variant. A merged taxonomy has 7 classes, not 6. See docs/datasets.md's conflicts table and knowledge-base §8 for a flowchart that got this wrong.
- **Datasets must stay separate for training.** PKU-PCB is held out entirely so its "missing hole" class can serve as the cross-dataset novel class in Phase 4 — do not merge the two datasets for training, despite one earlier (superseded) design doing so.
- **Splits differ by dataset:** DeepPCB uses its standard 1000/500 split (for comparability with cited literature), which is **1000/499** in the corrected mirror used here because one contaminated test image was removed; PKU-PCB uses a board-level split (it has only 10 template boards, so a random split leaks boards between train/test) — use `train_board.txt`/`val_board.txt`, never the upstream `train.txt`/`val.txt`.
- **Dataset sources are fixed:** `KeenForgeAI/DeepPCB-corrected` and `KeenForgeAI/PKU-Market-PCB-corrected` on Hugging Face. Do not use a Roboflow re-export: Roboflow alphabetizes class indices on YOLO export, silently scrambling DeepPCB's native order. Both datasets are research-only. See `reports/PCB defect dataset options.md`.
- **Class ids don't line up across the two datasets.** DeepPCB: 0 open, 1 short, 2 mousebite, 3 spur, 4 copper, 5 pin-hole. PKU-PCB: 0 missing_hole, 1 mouse_bite, 2 open_circuit, 3 short, 4 spur, 5 spurious_copper. Map by name in Phase 4, never by index.
- **Split-list lines may be bare stems or full filenames** (DeepPCB's are `<stem>_test.jpg`). The fetch scripts normalize them; do the same in any new code that reads `ImageSets/`.
- **DeepPCB's published 98.6% mAP uses IoU > 0.33**, not the standard mAP@0.5 — not directly comparable without noting this. Verified in `reports/PCB open set defect detection gap.md`.
- **`scripts/custom_map_eval.py` uses its own AP, not scikit-learn's.** `average_precision_score` only sees detections, so never-detected defects don't lower it and AP is inflated. The script divides recall by all ground-truth boxes instead (fixed 31 Dec 2026); don't switch it back.
- **There is no separate DeepPCB validation split.** `configs/deeppcb.yaml` sets `val: images/test`, so Ultralytics picks `best.pt` on the test set. Phase 2 threshold calibration needs known-class validation data, so carve it out of the 1000 training images.
- **Leave-one-class-out mechanics:** deleting a held-out class's boxes while keeping the image trains the detector to treat that defect as background, and a score computed over detected boxes can't flag a defect that was never boxed. Report recall of held-out defects, not just novelty-score AUROC/AUPR.
- **Domain shift vs. novelty confound in Phase 4:** every PKU-PCB image looks visually unlike DeepPCB regardless of class, so score PKU-PCB's *known* classes too, as a control, or domain shift alone could be mistaken for the novelty signal.
- **Near-OOD is the real weak point.** A new defect that's visually similar to an existing known class tends to get detected but silently misclassified into that known class, rather than flagged — report per-class AUROC/AUPR, not just one aggregated number. Found in `reports/PCB open set defect detection gap.md`.
- **The DE-SSD motivation claim is resolved: do not cite it as naming open-set recognition as an unsolved gap.** Verified directly against the primary text (`reports/PCB open set defect detection gap.md`) — DE-SSD's actual limitation only asks for collecting more labeled data for additional known defect types, never mentions open-set/unknown-class detection.
- **Open-IndDet (IEEE TCSVT 2026) looked like a conflicting prior-art risk but isn't** — verified by direct abstract fetch that it uses no PCB data and has no few-shot adaptation step. Cite it as adjacent, non-overlapping related work, not a blocker.
- Calibrate any novelty threshold on known-class validation data only — never on the held-out class.
- YOLOv8 (not v11+) is a deliberate, justified choice (comparability with cited literature, tooling maturity for feature-hook-based novelty scoring) — don't "helpfully" upgrade it without reading knowledge-base §4.5.

## Environment

- **Local Windows machine**, RTX 5050 Laptop GPU (8 GB VRAM). Moved off Google Colab on 31 Dec 2026; knowledge-base §7 still describes the Colab/Drive setup, so ignore that part.
- **Python 3.12 in `.venv/`.** Install with `pip install -r requirements.txt`, which pins exact versions and gets PyTorch from its cu128 index. The default Windows PyPI package is CPU-only, and 50-series GPUs need cu128 or newer. Select `.venv` as the notebook kernel.
- **Storage:** `data/`, `checkpoints/` and `logs/` at the repo root, all gitignored. Only small metrics, tables and figures go in `results/`. Scripts default to the repo root; override with `--root`. `configs/*.yaml` use paths relative to the repo root, so run training from there.
- **Windows training settings:** `batch=16`, `workers=4`; use a smaller batch if out of memory, `workers=0` if data loading hangs.
- **No Weights & Biases** (removed 31 Dec 2026, training is local). Ultralytics writes per-epoch metrics and plots to `checkpoints/<RUN_NAME>/`; final metrics go in `results/`. Ignore W&B steps in the knowledge base.
- Make training resumable per fold/run. The baseline notebook resumes from `last.pt`; follow the same pattern in later phases.


## Working conventions

- Ask the project owner before every `git commit`, and get the exact message approved first.
- Notebooks explain each code cell in a markdown cell before it, clearly enough for the owner to retype the code with understanding. Keep that style in new notebooks.
