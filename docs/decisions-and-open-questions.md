# Decisions and open questions

## How the scope moved

Dates are when each document was last updated.

| Date | Direction | Reasoning given |
|---|---|---|
| 23 Dec | Missing-component detection on assembled boards | Bare-board detection judged not very differentiated: it repeats a published benchmark |
| 26 Dec | Bare-board inspection tool, six defects, pass/flag result | Simpler: no golden reference or registration; public data exists; no accessible tool |
| 28 Dec | Research paper: open-set and few-shot detection | Targets a gap instead of the saturated 6-class benchmark |

The documents do not say why each change was made. The 26 Dec document says the bare-board module would sit "alongside the missing-component system", so the earlier design may be paused, not dropped.

## Decisions in the current plan

- YOLOv8 as the detector (the plan says this was justified; the reasons are not recorded)
- Closed-set detectors cannot spot new classes natively, so an open-set layer is added
- Six leave-one-class-out folds, not one held-out class
- Classical CV analysis is kept as a baseline and ensemble input in Phase 2
- Colab with Google Drive

## Conflicts between documents

1. **"6 defect classes" means two different lists.** The 26 Dec document lists missing hole and says DeepPCB covers all six. DeepPCB has pin hole instead. The 28 Dec plan is right that missing hole is absent from DeepPCB. See datasets.md.
2. **Merge or keep apart.** The 26 Dec plan merges both datasets for training. The 28 Dec plan needs PKU-PCB kept out of training so that it can be the unseen domain. Follow the 28 Dec plan for the research.
3. **Splits.** DeepPCB's standard 1000/500 split (28 Dec) vs. a board-level split (26 Dec). Use the standard split for DeepPCB comparison and a board-level split for PKU-PCB.

## Claim to re-check before writing

The plan says the DE-SSD authors explicitly name this gap as unsolved. An automated summary of the [DE-SSD paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9611715/) found narrower wording: the data covers seven defect types, and future work includes extending the method to new types. It did not surface unknown-defect recognition as a named open problem. Read the passage and quote it exactly before building the motivation on it. Novelty ("nobody has published on this dataset") also needs a fresh literature search.

## Open questions for L

- Is the research paper the current goal, with the two tools parked?
- Is there a deadline, target venue, supervisor or co-author?
- Has any code been written or any training run? The plan says Phase 0 is next.
- Why YOLOv8 over newer versions?
