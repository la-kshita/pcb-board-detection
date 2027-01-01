Expected scripts, per the implementation plan (`C:\Users\laksh\.claude\plans\cryptic-fluttering-pie.md`):

- [x] `fetch_deeppcb_corrected.py`, `verify_deeppcb_integrity.py`, `fetch_pkupcb_corrected.py` — Step 2 (data)
- [x] `custom_map_eval.py` — Step 3 (Phase 0), mAP at an arbitrary IoU threshold (DeepPCB's own IoU>0.33 convention)
- [ ] `make_leave_one_out_split.py`, `eval_held_out_recall.py` — Step 4 (Phase 1)
- [ ] `energy_score.py`, `centroid_distance_score.py`, `classical_cv_baseline.py`, `ensemble_score.py` — Step 5 (Phase 2)
- [ ] `freeze_classifier_head.py` — Step 6 (Phase 3, optional)
