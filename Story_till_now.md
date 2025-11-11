Part A — MABe EDA Knowledge Pack (v0.7): Facts → Insights → Immediate Actions

Below is a single, exhaustive picture of the dataset assembled from your latest artifacts. I distinguish stable facts (appear consistently across runs/files) from unstable facts (numbers that differ across outputs—flagged for fix in Part B). Citations reference the files you produced.

A1) Stable, competition‑level facts (high confidence)

Scope & scale

Train videos: 8,789; Labs: 21; Actions: 37; Annotations: 83,620.

Frame coverage & concurrency

Mean unique labeled frame ratio ≈ 3.2%; mean concurrency (labels per labeled frame) ≈ 0.10; no >102% coverage outliers detected. This confirms extremely sparse supervision.

Action ecology (global)

37 actions total; 7 “rare” actions (<100 events): allogroom, biteobject, dominancegroom, ejaculate, genitalgroom, run, submit.

Video/meta heterogeneity

FPS range 10.0–120.02 (median 30); duration 19–19,801 s (median 60); resolution up to 2048×2056. Trackers include DeepLabCut and others.

Body parts (pose)

29 unique body parts; ~10 skeleton configs, top skeleton has 12 parts (nose, neck, tail_base present).

Fold design (current)

5 folds, all 8,789 videos assigned exactly once; fold sizes 1735–1795. Stratification groups ≈ 65 (lab/action presence based).

What this means for modeling (immediate implications):

Treat training as event detection on extremely sparse positives; loss/thresholding must handle class imbalance and vary widely by action.

Group‑aware CV is mandatory (done): prevent leakage across (lab_id, video_id) and retain lab diversity per fold.

Action masking per lab is required (see A3): do not learn or infer actions a lab never labels.

A2) Tracking quality & integrity (sampled, but consistent patterns)

Sampling: 105 videos (≈5 per lab). Outputs include tracking_quality_summary.parquet and worst‑case CSV.

Soft NA% (any missing x/y in row) averages ~0%; Strict NA% (missing frames for bodypart/mouse across frame range) has mean around ~2.8% across the sampled set. Worst labs by strict NA% include AdaptableSnail (median strict NA% ~25–27%) and ElegantMink (~9–14%); many labs show ~0%. OOB% ~0% median, speeds vary by lab.

Worst‑20 videos are listed with strict NA% (e.g., several AdaptableSnail IDs with >25% strict NA%). Use to down‑weight or filter during training.

Implications:

Add a per‑video training weight (or filter list) driven by strict NA% and OOB%. At minimum, log and exclude the top strict‑NA% tail in ablations.

A3) Lab × Action policy (target masking)

You produced a 21×37 boolean policy (lab_action_policy) for which actions are labeled per lab—e.g., AdaptableSnail: approach/attack/chase/chaseattack/rear/submit true; BoisterousParrot: largely false except shepherd; etc. Use to mask targets and suppress impossible predictions both offline and at inference.

The label_coverage.parquet confirms zero‑coverage actions per lab (very sparse & highly lab‑specific), matching the policy intent.

Implications:

Hard‑mask heads or zero‑loss for actions a lab never annotates.

During post‑processing, drop events violating the lab policy.

A4) Behavior stats & post‑processing policy

Per‑action P5/P50/P95 durations (frames & sec) and counts are in behavior_stats.parquet. A derived post‑processing policy sets

min_dur_frames = max(3, floor(P5)),

gap_merge_frames = round(0.25 * P50).
This is ready to feed the eventizer after frame‑level inference.

Implications:

Use action‑specific thresholds for binarization, RLE merge, and short‑event pruning per this table. Save final thresholds alongside the submission.

A5) Allowed frames / prevalence sanity

allowed_frames_summary shows a prevalence table across actions (e.g., shepherd global prevalence 1.0 due to a lab that only labels that action; sniff ~0.46, etc.). This is useful to calibrate class weights and to validate fold stratification so the lab/action presence distribution is steady.

A6) Facts that are currently unstable across outputs (must be reconciled)

These are the main sources of “information drift” you observed (we’ll fix them in Part B with a single source‑of‑truth and dynamic README).

Mice reconciliation (metadata vs “observed”):

Reported overall mismatch rate varies across runs/files: ~92%, ~96%, ~99%—and per‑lab match tables disagree on which labs match.

Critical body parts >20% missing:

Reported affected videos vary (e.g., 0, 10, 17, 212). The criteria and source tables differ by run.

Scale availability:

In one summary, 105/105 have valid scale; in a console print you saw 0/105. This is almost surely logic drift in how pix_per_cm is detected.

Target output count setting:

Config shows 10 outputs in multiple places but one JSON has target_output_files: 17. This must be unified to 10 (your README requires “EXACTLY 10”).

A7) Actionable decisions you can lock in now (pre‑modeling)

Use lab_action_policy as a hard mask during training and inference. Suppress loss for absent actions per lab, and drop such events post‑hoc.

Adopt the event post‑proc policy from postproc_policy.csv (per‑action min_dur_frames + gap_merge_frames). Version and save it with each run.

Down‑weight / exclude worst strict‑NA videos (head/tail ablation). Keep a CSV whitelist for training.

Keep the 5‑fold split you verified (exactly once per video; 1735–1795 per fold) and log per‑fold action prevalence; reject a split if max drift exceeds a tolerance (e.g., ±1.5% absolute for top‑10 actions).

Persist seeds, package versions, and config JSON with the outputs on every run to enable reproducibility and README autogeneration. (You’re already logging config—just enforce it as the single source‑of‑truth.)