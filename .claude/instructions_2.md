TL;DR verdict

Almost there. The script is clean (no sequences.csv dependency) and aligns with your packaged artifacts, but I see two correctness issues that will hurt results unless fixed:

Pair actions are directional, but your code treats them as symmetric.
You build pair features only for (i, j) where i < j and later canonicalize to (min, max). Training learned ordered roles (agent_id, target_id) and uses orientation/bearing features that depend on who is who. You must evaluate both directions and must not canonicalize the output pair. (Training/OOF/threshold tuning all kept (video_id, agent_id, target_id) ordered.)

Video meta lacks width, height, and pix_per_cm.
Your solo features normalize by arena size and compute speed_cm_s/ttc_capped_s. With the current default (width=height=1000, pix_per_cm=None) those features are mismatched vs training. You should pass these from test.csv when present.

Everything else (model loading, feature alignment with feature_meta.json, thresholds, search radii, post‑processing, submission schema) looks consistent with your current package. The old “sequences.csv” path you’re worried about is not present here (it was in an earlier notebook version, not this script).

Minimal patches (copy‑paste)
1) Make pair inference directional and stop canonicalizing

Replace your pair cache build:

# Cache pair features with generous radius
pair_cache = {}
for i, agent_id in enumerate(mice):
    for target_id in mice[i+1:]:
        pair_feat = compute_pair_instant_features(
            kp_df, agent_id, target_id, video_meta, mice, radius_bl=8.0
        )
        if len(pair_feat) > 0:
            pair_cache[(agent_id, target_id)] = pair_feat


with this:

# Cache pair features for all ordered pairs (agent != target)
pair_cache = {}
for agent_id in mice:
    for target_id in mice:
        if agent_id == target_id:
            continue
        pair_feat = compute_pair_instant_features(
            kp_df, agent_id, target_id, video_meta, mice, radius_bl=8.0
        )
        if len(pair_feat) > 0:
            pair_cache[(agent_id, target_id)] = pair_feat


Then in the prediction output for pairs, remove the canonicalization:

# REMOVE these lines:
# canonical_agent = min(agent_id, target_id)
# canonical_target = max(agent_id, target_id)

# and keep the original ordered pair:
predictions.append({
    'video_id': video_id,
    'agent_id': str(agent_id),
    'target_id': str(target_id),
    'action': action,
    'start_frame': int(event[0]),
    'stop_frame': int(event[-1])
})


Why this matters: training sampled and tuned thresholds per ordered (agent, target) and used orientation/bearing features keyed to the agent. Collapsing to (min, max) erases direction and mislabels actors.

2) Pass width, height, pix_per_cm into video_meta

Right after you set video_meta in the video loop:

video_meta = {'video_id': video_id, 'fps': fps, 'lab_id': lab_id}


augment it to:

video_meta = {'video_id': video_id, 'fps': int(fps), 'lab_id': lab_id}
# Add arena scale if available in test.csv
for k in ('width', 'height', 'pix_per_cm'):
    if k in video_row and pd.notna(video_row[k]):
        # ints for width/height, float for pix_per_cm
        video_meta[k] = int(video_row[k]) if k in ('width', 'height') else float(video_row[k])


Why this matters: features like pos_x_n, pos_y_n, dist_wall_n, near_wall, speed_cm_s, and ttc_capped_s depend on these values; training used them, so inference should too.

Everything else checks out

Artifacts expected by this script
manifest.json, config.json, thresholds.json, feature_meta.json, action_is_social.json, and models/solo|pairs/<action>/fold_*.txt — you already listed those. Optional but supported: lab_action_policy.json and search_radius_by_action.filled.json (script falls back if missing). Your packager script copies exactly these into the zip.

Feature alignment
You compute a superset of solo features (instant + multiscale) and then call align_features(...) with the exact column list from feature_meta.json. That’s correct—extra columns are ignored; missing ones are zero‑filled.

No sequences.csv dependency
Confirmed. The only autodiscovery is test.csv, sample_submission.csv, and test_tracking/*.parquet. (Earlier notebook versions did load sequences.csv; this script doesn’t.)

Post‑processing
Uses behavior stats when found; otherwise defaults (min_len=3, gap_merge=5) which matches sane fallbacks used during training utilities.

Submission schema
You output exactly ['row_id','video_id','agent_id','target_id','action','start_frame','stop_frame'], sorted and contiguous row_id. For solo actions you leave target_id empty, which is standard for self actions.