Empty until Phase 0. Expected scripts, per the implementation plan (`C:\Users\laksh\.claude\plans\cryptic-fluttering-pie.md`):

- `convert_deeppcb_to_yolo.py`, `verify_roboflow_mapping.py`, `convert_pkupcb_to_yolo.py` — Step 2 (data)
- `make_leave_one_out_split.py`, `eval_held_out_recall.py` — Step 4 (Phase 1)
- `energy_score.py`, `centroid_distance_score.py`, `classical_cv_baseline.py`, `ensemble_score.py` — Step 5 (Phase 2)
- `freeze_classifier_head.py` — Step 6 (Phase 3, optional)
