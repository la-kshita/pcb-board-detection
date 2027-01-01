One notebook per phase, per the implementation plan (`C:\Users\laksh\.claude\plans\cryptic-fluttering-pie.md`):

- [x] `00_setup.ipynb` — run once per machine: creates local folders, verifies GPU
- [x] `01_baseline.ipynb` — YOLOv8s on all 6 DeepPCB classes; reports mAP@0.5 and DeepPCB's own IoU>0.33 metric
- [ ] `02_leave_one_out.ipynb`
- [ ] `03_novelty_scoring.ipynb`
- [ ] `04_few_shot_adaptation.ipynb` (optional)
- [ ] `05_cross_dataset.ipynb`
- [ ] `06_analysis.ipynb`
