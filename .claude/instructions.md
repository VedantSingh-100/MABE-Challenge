What’s wrong / missing (concise)

Feature schema mismatch (critical).
Your inference notebook builds features like body_length, speed, angular_velocity, centroid_x/y, and rolling stats speed_mean_16, etc. (see Solo/Pair feature builders)—but the trained LightGBM models expect the feature names that came from training, e.g. pos_x_n, vx_px_f, ori_sin, curv_ratio, plus multiscale columns named like pos_x_n__w16__mean, etc. That schema comes from compute_solo_instant_features() + add_multiscale_features() and compute_pair_instant_features() in training. With the current inference features, feat_df[FEATURE_META['solo'/'pairs']] will KeyError or misalign.

Data format mismatch (critical).
Inference assumes wide keypoint columns (e.g., nose_x, tail_base_y) and builds features from those; training operates on the long tracking format: rows with (video_frame, mouse_id, bodypart, x, y) and derives orientation/length via lookups per bodypart. So even if names looked similar, the loader + feature pipeline won’t line up with how you trained.

Hard dependency on sequences.csv (fragile).
Inference reads sequences.csv unconditionally. That file is not guaranteed in all competition mirrors; training never needed it because it discovers train_tracking/ & test_tracking/. Make the loader robust to its absence and rely on test_tracking/<video_id>.parquet.

Action name handling when loading models (bug‑prone).
Inference derives the action name from the directory name and then does action_dir.name.replace('_',' ') to “unsanitize”. If a true action name contains an underscore (e.g., nose_touch) you’ll corrupt the key used to look up thresholds and feature lists. Instead, always sanitize from the ground‑truth action list (e.g., keys of thresholds.json) and look for models/<stream>/<sanitize(action)>/fold_*.txt.

Lab policy file path mismatch (small but real).
Inference expects lab_action_policy.json at weights root. Your packaging script tries to copy it if it exists at output root, but training actually writes it under models/ when converting from parquet (so it won’t be found at root). Either copy it up to the root during packaging or let inference fall back to models/lab_action_policy.json.

Packaging completeness nit.
Your packer doesn’t list search_radius_by_action.filled.json as required (you said you have it). It’s fine if search_radius_by_action.json is present, but either add the filled file to the package or let inference fall back gracefully.

Alignment check: what must be packaged vs what inference reads
Artifact (required at inference)	Where inference looks	Your packer behavior
models/solo/<action_sanitized>/fold_k.txt & models/pairs/...	scanned under WEIGHTS_ROOT/models	✅ copies models/ as a whole.
feature_meta.json	WEIGHTS_ROOT/feature_meta.json	✅ required & copied.
thresholds.json	WEIGHTS_ROOT/thresholds.json	✅ required & copied.
action_is_social.json	WEIGHTS_ROOT/action_is_social.json	✅ required & copied.
search_radius_by_action.json (or .filled.json)	WEIGHTS_ROOT/	✅ includes .json (filled optional).
lab_action_policy.json	expects at WEIGHTS_ROOT/ (or add fallback to models/)	⚠ could be missing at root; training wrote it under models/. Fix packer or inference.
config.json, manifest.json	root	✅ required & copied.
Claude Code — implement these fixes (precise & minimal)

Goal: Make an inference‑only notebook/script that exactly matches training features, loads the packaged boosters reliably, and writes a schema‑correct submission.csv under /kaggle/working.

1) Use the exact training feature functions during inference

Copy these training functions verbatim into the inference notebook/script:

compute_solo_instant_features(...)

add_multiscale_features(...)

compute_pair_instant_features(...)

plus tiny helpers they need (interpolate_short_gaps, compute_body_length, compute_orientation, etc.)

Do not re‑implement “simplified” feature builders using nose_x/tail_base_y wide arrays. The current v2 builders in the notebook must be deleted and replaced by the training ones so that feature_meta.json columns exist in feat_df.

Acceptance check: after building solo features on a small test slice, assert:

missing = set(FEATURE_META['solo']) - set(solo_feat_df.columns)
assert not missing, f"Missing solo features: {sorted(list(missing))[:10]}"


Do the same for pair features with FEATURE_META['pairs'].

2) Load long‑format tracking and drop sequences.csv dependency

Replace your loader with:

Autodiscover COMP_ROOT by scanning /kaggle/input for train.csv + sample_submission.csv (you already do this).

For each test video_id, read test_tracking/<video_id>.parquet (long format with columns video_frame, mouse_id, bodypart, x, y).

Compute features per mouse (solo) and for each ordered pair (pairs), using the training functions.

Make sequences.csv optional (if present, use it; otherwise proceed without it). Right now the notebook reads it unconditionally.

3) Use training‑consistent sanitization when loading models

Define:

def sanitize(action: str) -> str:
    return action.replace('/', '_').replace(' ', '_').replace('\\', '_').replace(':', '_')


Load models by iterating over actions from thresholds.json (or from action_is_social.json), not by unsanitizing directory names. For each action:

stream = 'pairs' if ACTION_IS_SOCIAL[action] else 'solo'

action_dir = models_root / stream / sanitize(action)

load fold_*.txt boosters from that directory.

This avoids the fragile action_dir.name.replace('_',' ') logic.

4) Lab policy file — add robust fallback

Try WEIGHTS_ROOT/'lab_action_policy.json'.

If missing, try WEIGHTS_ROOT/'models/lab_action_policy.json'.

If still missing, allow all actions (already your fallback).

This matches what your packer and training actually produce.

5) Search radii — prefer .filled.json if present

If search_radius_by_action.filled.json exists, load it; else load search_radius_by_action.json. Already mostly handled; just add the filled‑first preference.

6) Downsampling and frame mapping

Keep the 40 FPS cap, but preserve the mapping back to native frames (you already do this by reading frame from feat_df when writing events—good).

For pairs, pre‑filter by distance_bl <= SEARCH_RADIUS[action] if available (you already do this—good).

7) Output schema & guardrails

Maintain the final schema exactly:

columns & order: row_id, video_id, agent_id, target_id, action, start_frame, stop_frame

all int where required; non‑empty; monotonic row_id.

You already enforce this at the end; keep those assertions.

Claude Code — packaging script edits (tiny)

Open package_for_kaggle.sh and:

Copy lab policy to root if it only exists under models (before zipping):

if [ -f "$OUTPUT_DIR/models/lab_action_policy.json" ] && [ ! -f "$OUTPUT_DIR/lab_action_policy.json" ]; then
  cp "$OUTPUT_DIR/models/lab_action_policy.json" "$PACKAGE_DIR/"
  echo "  ✅ lab_action_policy.json (copied from models/)"
fi


Optionally include search_radius_by_action.filled.json if present:

if [ -f "$OUTPUT_DIR/search_radius_by_action.filled.json" ]; then
  cp "$OUTPUT_DIR/search_radius_by_action.filled.json" "$PACKAGE_DIR/"
  echo "  ✅ search_radius_by_action.filled.json"
fi


Right now your script only checks the root for lab_action_policy.json and will mark it missing even though training wrote it under models/.

Runbook (Kaggle)

Upload the ZIP from the packer (private dataset). The script already prints the steps and creates mabe_weights_v01.zip.

Inference notebook (this repo’s v2 after fixes):

Autodiscovers COMP_ROOT and WEIGHTS_ROOT.

Builds training‑identical features from test_tracking/*.parquet.

Loads all fold boosters per action, averages probabilities, thresholds via thresholds.json, eventizes, and writes /kaggle/working/submission.csv.

Acceptance checks (must pass)

len(submission) > 0

exact columns/order/dtypes; row_id contiguous.

print per‑action counts and preview head/tail (already in notebook).

If you want a lighter‑weight Option B (optional)

If feature computation on Kaggle is still too slow for you, we can switch to Local→Kaggle:

A tiny local script to precompute exact solo/pair features per test video → save per‑video *.parquet (e.g., /features_store/solo/video_<id>.parquet and /features_store/pairs/video_<id>.parquet) + a schema.json.

Upload as a private dataset.

In the inference notebook, auto‑detect the features dataset; if present, skip on‑the‑fly feature building and go straight to model loading + prediction.
(You can keep an on‑Kaggle fallback if the features dataset isn’t found.)