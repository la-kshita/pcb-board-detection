# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current state

Planning is done; implementation hasn't started. The repo is organized as:

- `docs/` — all background/planning documents (see table below)
- `research_notes/`, `reports/` — a deep-research pass verifying the project's literature claims and novelty
- `scripts/`, `notebooks/`, `configs/`, `results/`, `paper/` — scaffolded per the approved implementation plan, currently **empty**; do not assume any file exists in them until you check

There is no build, lint, or test tooling yet because no code exists. The detailed, ordered implementation workflow (exact files/deliverables/tech stack per phase) lives in the Claude Code plan file at `C:\Users\laksh\.claude\plans\cryptic-fluttering-pie.md` — read that before starting implementation work; it supersedes the phase summaries below if they ever disagree.

Not a git repository yet (GitHub repo creation is pending, to be done manually by the project owner).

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
- **Splits differ by dataset:** DeepPCB uses its standard 1000/500 split (for comparability with cited literature); PKU-PCB uses a board-level split (it has only 10 template boards, so a random split leaks boards between train/test).
- **DeepPCB's published 98.6% mAP uses IoU > 0.33**, not the standard mAP@0.5 — not directly comparable without noting this. Verified in `reports/PCB open set defect detection gap.md`.
- **Leave-one-class-out mechanics:** deleting a held-out class's boxes while keeping the image trains the detector to treat that defect as background, and a score computed over detected boxes can't flag a defect that was never boxed. Report recall of held-out defects, not just novelty-score AUROC/AUPR.
- **Domain shift vs. novelty confound in Phase 4:** every PKU-PCB image looks visually unlike DeepPCB regardless of class, so score PKU-PCB's *known* classes too, as a control, or domain shift alone could be mistaken for the novelty signal.
- **Near-OOD is the real weak point.** A new defect that's visually similar to an existing known class tends to get detected but silently misclassified into that known class, rather than flagged — report per-class AUROC/AUPR, not just one aggregated number. Found in `reports/PCB open set defect detection gap.md`.
- **The DE-SSD motivation claim is resolved: do not cite it as naming open-set recognition as an unsolved gap.** Verified directly against the primary text (`reports/PCB open set defect detection gap.md`) — DE-SSD's actual limitation only asks for collecting more labeled data for additional known defect types, never mentions open-set/unknown-class detection.
- **Open-IndDet (IEEE TCSVT 2026) looked like a conflicting prior-art risk but isn't** — verified by direct abstract fetch that it uses no PCB data and has no few-shot adaptation step. Cite it as adjacent, non-overlapping related work, not a blocker.
- Calibrate any novelty threshold on known-class validation data only — never on the held-out class.
- YOLOv8 (not v11+) is a deliberate, justified choice (comparability with cited literature, tooling maturity for feature-hook-based novelty scoring) — don't "helpfully" upgrade it without reading knowledge-base §4.5.

## Planned environment (not yet set up)

Google Colab + Google Drive for persistent storage (local Colab VM disk is wiped on disconnect — copy data to `/content/` for training I/O, but persist checkpoints/logs/results to Drive). Weights & Biases for experiment tracking across sessions. Design training scripts to be resumable per fold/run given Colab's session limits. See knowledge-base §7 for the full rationale, and the Claude Code plan file for the exact `.gitignore` and folder-by-folder tech stack.
