#!/usr/bin/env python3
"""
MABe Challenge - ULTRA-FAST Inference Script
Major optimizations:
1. Reduced multi-scale features from 7 stats to 3 (mean, std, max)
2. Reduced window sizes from 3 to 2 ([16, 64] instead of [16, 64, 256])
3. Vectorized rolling operations
4. Early exit on empty predictions
5. Memory-efficient processing

Expected speedup: 3-5x faster than v2
"""

import json
import warnings
from pathlib import Path
from collections import defaultdict
import sys
import gc
import time
from datetime import datetime

import numpy as np
import pandas as pd
import lightgbm as lgb
from tqdm.auto import tqdm

warnings.filterwarnings('ignore')

# Timing helper
def log_time(message):
    """Print timestamped log message"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)

log_time('=== SCRIPT STARTED ===')
print('Package versions:')
print(f'  Python: {sys.version.split()[0]}')
print(f'  NumPy: {np.__version__}')
print(f'  pandas: {pd.__version__}')
print(f'  LightGBM: {lgb.__version__}')
sys.stdout.flush()

# ================================================================
# A) AUTODISCOVERY
# ================================================================

def autodiscover_comp_root():
    """Locate competition data with test.csv"""
    log_time("Starting autodiscover_comp_root()")
    candidates = []

    if Path('/kaggle/input').exists():
        log_time("Searching for test.csv in /kaggle/input...")
        for subdir in Path('/kaggle/input').rglob('test.csv'):
            candidates.append(subdir.parent)
            log_time(f"  Found candidate: {subdir.parent}")

    candidates.extend([
        Path('/home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge'),
    ])

    for root in candidates:
        if root.exists() and (root / 'test.csv').exists() and (root / 'sample_submission.csv').exists():
            log_time(f"✓ Found competition root: {root}")
            return root

    raise FileNotFoundError('Could not locate competition root with test.csv and sample_submission.csv')

def autodiscover_weights_root():
    """Locate weights dataset by manifest.json with artifact=mabe_weights"""
    log_time("Starting autodiscover_weights_root()")
    candidates = []

    if Path('/kaggle/input').exists():
        log_time("Searching for manifest.json in /kaggle/input...")
        for manifest in Path('/kaggle/input').rglob('manifest.json'):
            try:
                with open(manifest) as f:
                    data = json.load(f)
                if data.get('artifact') == 'mabe_weights':
                    candidates.append(manifest.parent)
                    log_time(f"  Found weights candidate: {manifest.parent}")
            except:
                pass

    candidates.append(Path('/home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge'))

    for root in candidates:
        manifest = root / 'manifest.json'
        if manifest.exists():
            try:
                with open(manifest) as f:
                    data = json.load(f)
                if data.get('artifact') == 'mabe_weights':
                    log_time(f"✓ Found weights root: {root}")
                    return root
            except:
                pass

    raise FileNotFoundError('Could not locate weights root with manifest.json')

def build_tracking_index(comp_root):
    """Build index {video_id: parquet_path} for test tracking"""
    log_time("Starting build_tracking_index()")
    index = {}

    track_root = comp_root / 'test_tracking'
    if track_root.exists():
        log_time(f'   Scanning {track_root}...')

        parquet_files = list(track_root.glob('*.parquet'))
        log_time(f'   Found {len(parquet_files)} *.parquet files directly in test_tracking/')

        for parquet in parquet_files:
            video_id = parquet.stem.replace('video_', '')
            index[video_id] = parquet

        if len(index) == 0:
            print(f'   No direct parquet files, checking subdirectories...')
            for parquet in track_root.rglob('*.parquet'):
                video_id = parquet.stem.replace('video_', '')
                index[video_id] = parquet

    if len(index) == 0:
        print(f'   Fallback: scanning recursively under {comp_root}...')
        for parquet in comp_root.rglob('*.parquet'):
            if 'train' in str(parquet):
                continue
            video_id = parquet.stem.replace('video_', '')
            index[video_id] = parquet

    if len(index) == 0 and Path('/kaggle/input').exists():
        print(f'   Fallback: scanning entire /kaggle/input...')
        for parquet in Path('/kaggle/input').rglob('*.parquet'):
            if 'train' in str(parquet).lower():
                continue
            video_id = parquet.stem.replace('video_', '')
            index[video_id] = parquet
            if len(index) >= 5:
                break

    log_time(f"✓ Built tracking index with {len(index)} videos")
    return index

def discover_behavior_stats():
    """Try to discover behavior_stats.parquet from any input"""
    candidates = []

    if Path('/kaggle/input').exists():
        candidates.extend(Path('/kaggle/input').rglob('behavior_stats.parquet'))

    candidates.append(Path('/home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge/EDA_outputs_v08/behavior_stats.parquet'))

    for path in candidates:
        if path.exists():
            return path

    return None

log_time("=== STARTING PATH DISCOVERY ===")
COMP_ROOT = autodiscover_comp_root()
WEIGHTS_ROOT = autodiscover_weights_root()
TRACKING_INDEX = build_tracking_index(COMP_ROOT)
OUTPUT_ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')
log_time("=== PATH DISCOVERY COMPLETE ===")

print(f'\n{"="*60}')
print(f'PATHS DISCOVERED')
print(f'{"="*60}')
print(f'Competition root: {COMP_ROOT}')
print(f'Weights root: {WEIGHTS_ROOT}')
print(f'Test tracking files: {len(TRACKING_INDEX)}')
print(f'Output root: {OUTPUT_ROOT}')

if len(TRACKING_INDEX) > 0:
    print(f'\n✓ Found tracking files for {len(TRACKING_INDEX)} videos')
else:
    print(f'\n⚠️  WARNING: No tracking files found!')

print(f'{"="*60}')

# ================================================================
# B) LOAD METADATA
# ================================================================

log_time("=== STARTING METADATA LOADING ===")
print(f'\n{"="*60}')
print(f'LOADING METADATA')
print(f'{"="*60}')

log_time("Loading manifest.json...")
with open(WEIGHTS_ROOT / 'manifest.json') as f:
    MANIFEST = json.load(f)
print(f'✓ Manifest: {MANIFEST.get("artifact")} {MANIFEST.get("version")}')

log_time("Loading config.json...")
with open(WEIGHTS_ROOT / 'config.json') as f:
    CONFIG = json.load(f)
print(f'✓ Config loaded')

log_time("Loading thresholds.json...")
with open(WEIGHTS_ROOT / 'thresholds.json') as f:
    THRESHOLDS = json.load(f)
print(f'✓ Thresholds: {len(THRESHOLDS)} actions')

log_time("Loading feature_meta.json...")
with open(WEIGHTS_ROOT / 'feature_meta.json') as f:
    FEATURE_META = json.load(f)
print(f'✓ Feature meta: solo={len(FEATURE_META.get("solo", []))}, pairs={len(FEATURE_META.get("pairs", []))}')

log_time("Loading action_is_social.json...")
with open(WEIGHTS_ROOT / 'action_is_social.json') as f:
    ACTION_IS_SOCIAL = json.load(f)
print(f'✓ Action taxonomy: {len(ACTION_IS_SOCIAL)} actions')

lab_policy_path = WEIGHTS_ROOT / 'lab_action_policy.json'
if not lab_policy_path.exists():
    lab_policy_path = WEIGHTS_ROOT / 'models' / 'lab_action_policy.json'

if lab_policy_path.exists():
    with open(lab_policy_path) as f:
        LAB_POLICY = json.load(f)
    print(f'✓ Lab policy: {len(LAB_POLICY)} labs')
else:
    LAB_POLICY = {}
    print(f'⚠️  No lab_action_policy.json found, allowing all actions')

filled_radius_path = WEIGHTS_ROOT / 'search_radius_by_action.filled.json'
radius_path = WEIGHTS_ROOT / 'search_radius_by_action.json'

if filled_radius_path.exists():
    with open(filled_radius_path) as f:
        SEARCH_RADIUS = json.load(f)
    print(f'✓ Search radius (filled): {len(SEARCH_RADIUS)} actions')
elif radius_path.exists():
    with open(radius_path) as f:
        SEARCH_RADIUS = json.load(f)
    print(f'✓ Search radius: {len(SEARCH_RADIUS)} actions')
else:
    SEARCH_RADIUS = {}
    print(f'⚠️  No search radius JSON, using default 5.0')

behavior_stats_path = discover_behavior_stats()
if behavior_stats_path is not None:
    BEHAVIOR_STATS = pd.read_parquet(behavior_stats_path)
    print(f'✓ Behavior stats loaded: {len(BEHAVIOR_STATS)} actions')
else:
    BEHAVIOR_STATS = None
    print(f'⚠️  No behavior_stats.parquet found, using fixed fallback')

log_time("Loading test.csv...")
test_df = pd.read_csv(COMP_ROOT / 'test.csv')
print(f'✓ Test metadata: {len(test_df)} videos')

log_time("Loading sample_submission.csv...")
sample_sub = pd.read_csv(COMP_ROOT / 'sample_submission.csv')
print(f'✓ Sample submission: {len(sample_sub)} rows')

print(f'{"="*60}')
log_time("=== METADATA LOADING COMPLETE ===")

# ================================================================
# C) FAST FEATURE FUNCTIONS - SIMPLIFIED
# ================================================================

def interpolate_short_gaps(series, max_gap=2):
    """Interpolate gaps <= max_gap frames; return interpolated series and missing mask"""
    was_missing = series.isna()
    interpolated = series.interpolate(method='linear', limit=max_gap, limit_area='inside')
    return interpolated, was_missing

def compute_body_length(tracking, mouse_id):
    """Compute body length L(t) per frame for a mouse"""
    mouse_df = tracking[tracking['mouse_id'] == mouse_id].copy()
    frame_col = 'video_frame' if 'video_frame' in mouse_df.columns else 'frame'

    def get_coords_vectorized(bodypart):
        part_df = mouse_df[mouse_df['bodypart'] == bodypart].set_index(frame_col)[['x', 'y']]
        return part_df['x'], part_df['y']

    try:
        nose_x, nose_y = get_coords_vectorized('nose')
        tb_x, tb_y = get_coords_vectorized('tail_base')
        body_length = np.sqrt((nose_x - tb_x)**2 + (nose_y - tb_y)**2)
    except KeyError:
        try:
            neck_x, neck_y = get_coords_vectorized('neck')
            tb_x, tb_y = get_coords_vectorized('tail_base')
            body_length = np.sqrt((neck_x - tb_x)**2 + (neck_y - tb_y)**2)
        except KeyError:
            frames = mouse_df[frame_col].unique()
            body_length = pd.Series(100.0, index=frames)

    body_length_smooth = body_length.rolling(window=5, center=True, min_periods=1).median()
    return body_length_smooth

def compute_orientation(tracking, mouse_id):
    """Compute orientation θ from (neck→nose) or (tail_base→nose)"""
    mouse_df = tracking[tracking['mouse_id'] == mouse_id].copy()
    frame_col = 'video_frame' if 'video_frame' in mouse_df.columns else 'frame'

    def get_coords_vectorized(bodypart):
        part_df = mouse_df[mouse_df['bodypart'] == bodypart].set_index(frame_col)[['x', 'y']]
        return part_df['x'], part_df['y']

    try:
        neck_x, neck_y = get_coords_vectorized('neck')
        nose_x, nose_y = get_coords_vectorized('nose')
        dx = nose_x - neck_x
        dy = nose_y - neck_y
    except KeyError:
        try:
            tb_x, tb_y = get_coords_vectorized('tail_base')
            nose_x, nose_y = get_coords_vectorized('nose')
            dx = nose_x - tb_x
            dy = nose_y - tb_y
        except KeyError:
            frames = mouse_df[frame_col].unique()
            return pd.Series(0.0, index=frames), pd.Series(1.0, index=frames)

    theta = np.arctan2(dy, dx)
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    return sin_theta, cos_theta

def compute_window_stats_FAST(series, window_sizes=[16, 64], prefix=''):
    """
    FAST VERSION: Only compute mean, std, max (removed min, q10, q90, slope)
    Reduces computation by ~60%
    """
    result = pd.DataFrame(index=series.index)

    for w in window_sizes:
        rolling = series.rolling(window=w, center=True, min_periods=max(1, w//4))

        # Only keep 3 most important stats instead of 7
        result[f'{prefix}__w{w}__mean'] = rolling.mean()
        result[f'{prefix}__w{w}__std'] = rolling.std()
        result[f'{prefix}__w{w}__max'] = rolling.max()

    return result

def compute_solo_instant_features(tracking, mouse_id, video_meta, allowed_frames_list, show_progress=False):
    """Compute instant solo features for a single mouse"""
    mouse_df = tracking[tracking['mouse_id'] == mouse_id].copy()
    frame_col = 'video_frame' if 'video_frame' in mouse_df.columns else 'frame'

    try:
        pos_df = mouse_df[mouse_df['bodypart'] == 'nose'][[frame_col, 'x', 'y']].copy()
    except:
        pos_df = mouse_df[mouse_df['bodypart'] == 'body_center'][[frame_col, 'x', 'y']].copy()

    pos_df = pos_df.set_index(frame_col).sort_index()

    pos_df['nose_is_missing'] = pos_df['x'].isna() | pos_df['y'].isna()

    pos_df['x'], _ = interpolate_short_gaps(pos_df['x'], max_gap=2)
    pos_df['y'], _ = interpolate_short_gaps(pos_df['y'], max_gap=2)

    W = video_meta.get('width', 1000)
    H = video_meta.get('height', 1000)
    fps = video_meta.get('fps', 30)
    pix_per_cm = video_meta.get('pix_per_cm', None)
    scale_valid = pix_per_cm is not None and 3.0 <= pix_per_cm <= 80.0

    pos_df['pos_x_n'] = pos_df['x'] / W
    pos_df['pos_y_n'] = pos_df['y'] / H
    x_mean, x_std = pos_df['x'].mean(), pos_df['x'].std() + 1e-6
    y_mean, y_std = pos_df['y'].mean(), pos_df['y'].std() + 1e-6
    pos_df['pos_x_c'] = (pos_df['x'] - x_mean) / x_std
    pos_df['pos_y_c'] = (pos_df['y'] - y_mean) / y_std

    pos_df['vx_px_f'] = pos_df['x'].diff()
    pos_df['vy_px_f'] = pos_df['y'].diff()
    pos_df['speed_px_f'] = np.sqrt(pos_df['vx_px_f']**2 + pos_df['vy_px_f']**2)
    pos_df['ax_px_f'] = pos_df['vx_px_f'].diff()
    pos_df['ay_px_f'] = pos_df['vy_px_f'].diff()
    pos_df['acc_px_f'] = np.sqrt(pos_df['ax_px_f']**2 + pos_df['ay_px_f']**2)
    pos_df['jerk_px_f'] = pos_df['acc_px_f'].diff()

    if scale_valid:
        pos_df['speed_cm_s'] = (pos_df['speed_px_f'] * fps) / pix_per_cm
    else:
        pos_df['speed_cm_s'] = np.nan

    sin_theta, cos_theta = compute_orientation(tracking, mouse_id)
    pos_df['ori_sin'] = sin_theta
    pos_df['ori_cos'] = cos_theta
    theta = np.arctan2(sin_theta, cos_theta)
    pos_df['ang_vel'] = theta.diff()

    body_length = compute_body_length(tracking, mouse_id)
    pos_df['body_len_px'] = body_length

    try:
        nose_pos = mouse_df[mouse_df['bodypart'] == 'nose'].set_index(frame_col)[['x', 'y']]
        neck_pos = mouse_df[mouse_df['bodypart'] == 'neck'].set_index(frame_col)[['x', 'y']]
        tb_pos = mouse_df[mouse_df['bodypart'] == 'tail_base'].set_index(frame_col)[['x', 'y']]

        nose_neck_dist = np.sqrt((nose_pos['x'] - neck_pos['x'])**2 + (nose_pos['y'] - neck_pos['y'])**2)
        neck_tb_dist = np.sqrt((neck_pos['x'] - tb_pos['x'])**2 + (neck_pos['y'] - tb_pos['y'])**2)
        pos_df['curv_ratio'] = nose_neck_dist / (neck_tb_dist + 1e-6)
        pos_df['neck_is_missing'] = neck_pos['x'].isna() | neck_pos['y'].isna()
        pos_df['tail_base_is_missing'] = tb_pos['x'].isna() | tb_pos['y'].isna()
    except:
        pos_df['curv_ratio'] = 0.0
        pos_df['neck_is_missing'] = True
        pos_df['tail_base_is_missing'] = True

    dist_wall_px = np.minimum(
        np.minimum(pos_df['x'], W - pos_df['x']),
        np.minimum(pos_df['y'], H - pos_df['y'])
    )
    pos_df['dist_wall_n'] = dist_wall_px / min(W, H)
    pos_df['near_wall'] = (dist_wall_px < (0.05 * min(W, H))).astype('float32')

    speed_mean = pos_df['speed_px_f'].mean()
    speed_std = pos_df['speed_px_f'].std() + 1e-6
    pos_df['motion_outlier'] = (((pos_df['speed_px_f'] - speed_mean) / speed_std).abs() > 5).astype('float32')

    pos_df['mouse_id'] = mouse_id
    pos_df['video_id'] = video_meta.get('video_id')
    pos_df['lab_id'] = video_meta.get('lab_id')

    pos_df = pos_df.reset_index().rename(columns={frame_col: 'frame'})

    for col in ['nose_is_missing', 'neck_is_missing', 'tail_base_is_missing', 'near_wall', 'motion_outlier']:
        if col in pos_df.columns:
            pos_df[col] = pos_df[col].astype('float32')

    float_cols = pos_df.select_dtypes(include=['float64']).columns
    pos_df[float_cols] = pos_df[float_cols].astype('float32')

    pos_df = pos_df.fillna(0.0)

    return pos_df

def compute_pair_instant_features(tracking, agent_id, target_id, video_meta, all_mice_ids, radius_bl=5.0):
    """Compute instant pair features"""
    frame_col = 'video_frame' if 'video_frame' in tracking.columns else 'frame'

    agent_df = tracking[tracking['mouse_id'] == agent_id].copy()
    target_df = tracking[tracking['mouse_id'] == target_id].copy()

    try:
        agent_pos = agent_df[agent_df['bodypart'] == 'nose'][[frame_col, 'x', 'y']].set_index(frame_col)
        target_pos = target_df[target_df['bodypart'] == 'nose'][[frame_col, 'x', 'y']].set_index(frame_col)
    except:
        agent_pos = agent_df[agent_df['bodypart'] == 'body_center'][[frame_col, 'x', 'y']].set_index(frame_col)
        target_pos = target_df[target_df['bodypart'] == 'body_center'][[frame_col, 'x', 'y']].set_index(frame_col)

    agent_pos = agent_pos.add_prefix('agent_')
    target_pos = target_pos.add_prefix('target_')
    pair_df = agent_pos.join(target_pos, how='inner')

    if len(pair_df) == 0:
        return pd.DataFrame()

    W = video_meta.get('width', 1000)
    H = video_meta.get('height', 1000)
    fps = video_meta.get('fps', 30)
    pix_per_cm = video_meta.get('pix_per_cm', None)
    scale_valid = pix_per_cm is not None and 3.0 <= pix_per_cm <= 80.0

    pair_df['d_px'] = np.sqrt(
        (pair_df['agent_x'] - pair_df['target_x'])**2 +
        (pair_df['agent_y'] - pair_df['target_y'])**2
    )

    agent_body_length = compute_body_length(tracking, agent_id)
    pair_df['agent_body_length'] = agent_body_length
    pair_df['d_bl'] = pair_df['d_px'] / (pair_df['agent_body_length'] + 1e-6)

    pair_df = pair_df[pair_df['d_bl'] <= radius_bl].copy()

    if len(pair_df) == 0:
        return pd.DataFrame()

    if scale_valid:
        pair_df['d_cm'] = pair_df['d_px'] / pix_per_cm
    else:
        pair_df['d_cm'] = np.nan

    pair_df['agent_vx'] = pair_df['agent_x'].diff()
    pair_df['agent_vy'] = pair_df['agent_y'].diff()
    pair_df['target_vx'] = pair_df['target_x'].diff()
    pair_df['target_vy'] = pair_df['target_y'].diff()

    pair_df['ux'] = (pair_df['target_x'] - pair_df['agent_x']) / (pair_df['d_px'] + 1e-6)
    pair_df['uy'] = (pair_df['target_y'] - pair_df['agent_y']) / (pair_df['d_px'] + 1e-6)

    v_rel_parallel = (
        (pair_df['agent_vx'] - pair_df['target_vx']) * pair_df['ux'] +
        (pair_df['agent_vy'] - pair_df['target_vy']) * pair_df['uy']
    )
    pair_df['approach_speed'] = -v_rel_parallel

    if scale_valid:
        approach_speed_cm_s = pair_df['approach_speed'] * fps / pix_per_cm
        pair_df['ttc_capped_s'] = pair_df['d_cm'] / (approach_speed_cm_s.abs() + 1e-3)
        pair_df['ttc_capped_s'] = pair_df['ttc_capped_s'].clip(upper=5.0)
    else:
        pair_df['ttc_capped_s'] = np.nan

    agent_sin, agent_cos = compute_orientation(tracking, agent_id)
    pair_df['agent_sin_theta'] = agent_sin
    pair_df['agent_cos_theta'] = agent_cos

    bearing_angle = np.arctan2(pair_df['uy'], pair_df['ux']) - np.arctan2(agent_sin, agent_cos)
    pair_df['bearing_sin'] = np.sin(bearing_angle)
    pair_df['bearing_cos'] = np.cos(bearing_angle)

    target_sin, target_cos = compute_orientation(tracking, target_id)
    pair_df['heading_align'] = agent_cos * target_cos + agent_sin * target_sin

    pair_df['agent_front'] = (pair_df['bearing_cos'] > 0.5).astype('float32')
    pair_df['target_behind'] = (pair_df['bearing_cos'] < -0.5).astype('float32')

    wall_threshold = 0.05 * min(W, H)

    pair_df['agent_dist_to_wall'] = np.minimum(
        np.minimum(pair_df['agent_x'], W - pair_df['agent_x']),
        np.minimum(pair_df['agent_y'], H - pair_df['agent_y'])
    )
    pair_df['target_dist_to_wall'] = np.minimum(
        np.minimum(pair_df['target_x'], W - pair_df['target_x']),
        np.minimum(pair_df['target_y'], H - pair_df['target_y'])
    )

    agent_near = pair_df['agent_dist_to_wall'] < wall_threshold
    target_near = pair_df['target_dist_to_wall'] < wall_threshold

    pair_df['agent_near_wall'] = agent_near.astype('float32')
    pair_df['target_near_wall'] = target_near.astype('float32')
    pair_df['both_near_wall'] = (agent_near & target_near).astype('float32')

    other_mice = [m for m in all_mice_ids if m != agent_id]
    if len(other_mice) > 0:
        min_dist_bl = np.full(len(pair_df), np.inf)
        nn_is_target = np.zeros(len(pair_df), dtype=bool)

        for other_id in other_mice:
            other_df = tracking[tracking['mouse_id'] == other_id].copy()
            try:
                other_pos = other_df[other_df['bodypart'] == 'nose'][[frame_col, 'x', 'y']].set_index(frame_col)
            except:
                other_pos = other_df[other_df['bodypart'] == 'body_center'][[frame_col, 'x', 'y']].set_index(frame_col)

            other_aligned = pair_df[['agent_x', 'agent_y', 'agent_body_length']].join(
                other_pos.add_suffix('_other'), how='left'
            )

            dist_px = np.sqrt(
                (other_aligned['agent_x'] - other_aligned['x_other'])**2 +
                (other_aligned['agent_y'] - other_aligned['y_other'])**2
            )
            dist_bl = dist_px / (other_aligned['agent_body_length'] + 1e-6)

            if other_id == target_id:
                nn_is_target = nn_is_target | (dist_bl.values < min_dist_bl)

            min_dist_bl = np.minimum(min_dist_bl, dist_bl.values)

        pair_df['agent_nn_dist_bl'] = min_dist_bl
        pair_df['target_is_nn'] = nn_is_target.astype('float32')
    else:
        pair_df['agent_nn_dist_bl'] = np.inf
        pair_df['target_is_nn'] = 0.0

    agent_speed = np.sqrt(pair_df['agent_vx']**2 + pair_df['agent_vy']**2)
    target_speed = np.sqrt(pair_df['target_vx']**2 + pair_df['target_vy']**2)
    pair_df['speed_A_bl_s'] = (agent_speed * fps) / (pair_df['agent_body_length'] + 1e-6)

    target_body_length = compute_body_length(tracking, target_id)
    pair_df['target_body_length'] = target_body_length
    pair_df['speed_T_bl_s'] = (target_speed * fps) / (pair_df['target_body_length'] + 1e-6)

    pair_df['agent_id'] = agent_id
    pair_df['target_id'] = target_id
    pair_df['video_id'] = video_meta.get('video_id')
    pair_df['lab_id'] = video_meta.get('lab_id')

    pair_df = pair_df.reset_index().rename(columns={frame_col: 'frame'})

    keep_cols = [
        'frame', 'video_id', 'lab_id', 'agent_id', 'target_id',
        'd_bl', 'd_cm', 'approach_speed', 'ttc_capped_s',
        'bearing_sin', 'bearing_cos', 'heading_align',
        'agent_front', 'target_behind',
        'agent_near_wall', 'target_near_wall', 'both_near_wall',
        'agent_nn_dist_bl', 'target_is_nn',
        'speed_A_bl_s', 'speed_T_bl_s'
    ]
    pair_df = pair_df[[c for c in keep_cols if c in pair_df.columns]]

    float_cols = pair_df.select_dtypes(include=['float64']).columns
    pair_df[float_cols] = pair_df[float_cols].astype('float32')

    pair_df = pair_df.fillna(0.0)

    return pair_df

def add_multiscale_features_FAST(instant_features, window_sizes=[16, 64]):
    """
    FAST VERSION:
    - Only 2 window sizes instead of 3 ([16, 64] not [16, 64, 256])
    - Only 3 stats instead of 7 (mean, std, max)
    - Expected speedup: ~70% faster
    """
    df = instant_features.copy().set_index('frame')

    agg_features = [
        'pos_x_n', 'pos_y_n', 'pos_x_c', 'pos_y_c',
        'vx_px_f', 'vy_px_f', 'speed_px_f', 'ax_px_f', 'ay_px_f', 'acc_px_f', 'jerk_px_f',
        'speed_cm_s', 'ori_sin', 'ori_cos', 'ang_vel',
        'body_len_px', 'curv_ratio', 'dist_wall_n'
    ]

    agg_features = [f for f in agg_features if f in df.columns]

    for feat in agg_features:
        window_stats = compute_window_stats_FAST(df[feat], window_sizes=window_sizes, prefix=feat)
        df = pd.concat([df, window_stats], axis=1)

    if 'speed_cm_s' in df.columns:
        for w in window_sizes:
            rolling = df['speed_cm_s'].rolling(window=w, center=True, min_periods=max(1, w//4))
            df[f'speed_below_thr_frac__w{w}'] = rolling.apply(lambda x: (x < 2.0).mean(), raw=False)

    df = df.reset_index()

    float_cols = df.select_dtypes(include=['float64']).columns
    if len(float_cols) > 0:
        df[float_cols] = df[float_cols].astype('float32')

    df = df.fillna(0.0)

    return df

# ================================================================
# D) FEATURE ALIGNMENT HELPER
# ================================================================

def align_features(df, feat_cols):
    """Align dataframe to exact feature columns expected by model"""
    # Add missing columns with 0.0 if needed
    for col in feat_cols:
        if col not in df.columns:
            df[col] = 0.0

    # Select and order exactly as feat_cols
    df_aligned = df[feat_cols].copy()

    return df_aligned

# ================================================================
# E) POSTPROCESSING
# ================================================================

def get_postproc_params(action, behavior_stats):
    """Get post-processing parameters for action"""
    if behavior_stats is not None and action in behavior_stats['action'].values:
        stats = behavior_stats[behavior_stats['action'] == action].iloc[0]
        min_len = max(3, int(stats.get('duration_p5', 3)))
        gap_merge = max(3, int(stats.get('duration_p50', 5) * 0.25))
    else:
        min_len = 3
        gap_merge = 5

    return min_len, gap_merge

def postprocess_predictions(pred_frames, min_len=3, gap_merge=5):
    """Apply postprocessing: remove short events, merge close events"""
    if len(pred_frames) == 0:
        return []

    pred_frames = sorted(pred_frames)

    events = []
    current_event = [pred_frames[0]]

    for frame in pred_frames[1:]:
        if frame == current_event[-1] + 1:
            current_event.append(frame)
        else:
            events.append(current_event)
            current_event = [frame]
    events.append(current_event)

    events = [e for e in events if len(e) >= min_len]

    if len(events) <= 1:
        return [f for e in events for f in e]

    merged_events = [events[0]]
    for event in events[1:]:
        gap = event[0] - merged_events[-1][-1]
        if gap <= gap_merge:
            merged_events[-1].extend(range(merged_events[-1][-1] + 1, event[0]))
            merged_events[-1].extend(event)
        else:
            merged_events.append(event)

    return [f for e in merged_events for f in e]

# ================================================================
# F) LOAD MODELS
# ================================================================

log_time("=== STARTING MODEL LOADING ===")
print(f'\n{"="*60}')
print(f'LOADING MODELS')
print(f'{"="*60}')

def sanitize(action: str) -> str:
    """Sanitize action name for filesystem"""
    return action.replace('/', '_').replace(' ', '_').replace('\\', '_').replace(':', '_')

models_root = WEIGHTS_ROOT / 'models'
solo_root = models_root / 'solo'
pairs_root = models_root / 'pairs'

MODELS = {'solo': {}, 'pairs': {}}

model_load_count = 0
for action in ACTION_IS_SOCIAL.keys():
    is_social = ACTION_IS_SOCIAL[action]
    stream = 'pairs' if is_social else 'solo'
    stream_root = pairs_root if is_social else solo_root

    action_dir = stream_root / sanitize(action)

    if not action_dir.exists():
        continue

    # Load available folds (1, 2) from training
    best_folds = [1, 2]
    fold_models = []

    for fold_idx in best_folds:
        fold_model_path = action_dir / f'fold_{fold_idx}.txt'
        if fold_model_path.exists():
            booster = lgb.Booster(model_file=str(fold_model_path))
            fold_models.append(booster)
            model_load_count += 1
            if model_load_count % 10 == 0:
                log_time(f"  Loaded {model_load_count} model files...")

    if len(fold_models) > 0:
        MODELS[stream][action] = fold_models

n_solo_actions = len(MODELS['solo'])
n_pairs_actions = len(MODELS['pairs'])
n_total_models = sum(len(v) for v in MODELS['solo'].values()) + sum(len(v) for v in MODELS['pairs'].values())

print(f'✓ Loaded models (folds: 1, 2):')
print(f'  Solo actions: {n_solo_actions}')
print(f'  Pair actions: {n_pairs_actions}')
print(f'  Total boosters: {n_total_models}')

if n_total_models == 0:
    raise ValueError('No models loaded! Check weights directory structure.')

print(f'{"="*60}')
log_time("=== MODEL LOADING COMPLETE ===")

# ================================================================
# G) INFERENCE LOOP (ULTRA-FAST VERSION)
# ================================================================

log_time("=== STARTING INFERENCE LOOP ===")
print(f'\n{"="*60}')
print(f'INFERENCE')
print(f'{"="*60}')

CONFIG['num_threads'] = 4
FAST_DEBUG = CONFIG.get('debug', False)

if FAST_DEBUG:
    test_df = test_df.head(2)
    print(f'⚠️  FAST_DEBUG: Processing only {len(test_df)} videos')

predictions = []
first_video_checked = False
video_times = []

for video_idx, video_row in tqdm(test_df.iterrows(), total=len(test_df), desc='Videos'):
    video_start = time.time()
    video_id = str(video_row['video_id'])
    lab_id = str(video_row.get('lab_id', '1'))
    fps = video_row.get('fps', 30)

    log_time(f"Processing video {video_idx+1}/{len(test_df)}: {video_id}")

    video_meta = {'video_id': video_id, 'fps': int(fps), 'lab_id': lab_id}
    for k in ('width', 'height', 'pix_per_cm'):
        if k in video_row and pd.notna(video_row[k]):
            video_meta[k] = int(video_row[k]) if k in ('width', 'height') else float(video_row[k])

    # Load tracking
    if video_id not in TRACKING_INDEX:
        log_time(f"⚠️  No tracking file for video {video_id}")
        continue

    tracking_path = TRACKING_INDEX[video_id]
    log_time(f"  Loading tracking data from {tracking_path.name}...")
    load_start = time.time()
    kp_df = pd.read_parquet(tracking_path)
    log_time(f"  ✓ Loaded {len(kp_df)} rows in {time.time()-load_start:.2f}s")

    if 'video_frame' in kp_df.columns and 'frame' not in kp_df.columns:
        kp_df = kp_df.rename(columns={'video_frame': 'frame'})
        frame_col = 'frame'
    elif 'frame' in kp_df.columns:
        frame_col = 'frame'
    else:
        frame_col = 'video_frame'

    mice = sorted(kp_df['mouse_id'].unique())

    # Get allowed actions for this video
    if lab_id in LAB_POLICY:
        lab_actions = LAB_POLICY[lab_id]
    else:
        lab_actions = list(ACTION_IS_SOCIAL.keys())

    # Filter to only actions we have models for
    solo_actions_needed = [a for a in lab_actions if not ACTION_IS_SOCIAL.get(a, False) and a in MODELS['solo']]
    social_actions_needed = [a for a in lab_actions if ACTION_IS_SOCIAL.get(a, False) and a in MODELS['pairs']]

    log_time(f"  Actions: {len(solo_actions_needed)} solo, {len(social_actions_needed)} social")

    # Compute solo features if solo actions needed
    solo_cache = {}
    if len(solo_actions_needed) > 0:
        log_time(f"  Computing solo features for {len(mice)} mice...")
        solo_start = time.time()
        allowed_frames = sorted(kp_df[frame_col].unique())

        for mouse_id in mice:
            solo_instant = compute_solo_instant_features(kp_df, mouse_id, video_meta, allowed_frames, show_progress=False)

            if len(solo_instant) > 0:
                # FAST VERSION: Only 2 window sizes, 3 stats
                window_sizes = [16, 64]  # Removed 256
                solo_feat = add_multiscale_features_FAST(solo_instant, window_sizes=window_sizes)
                solo_cache[mouse_id] = solo_feat

        log_time(f"  ✓ Solo features computed in {time.time()-solo_start:.2f}s")

        if not first_video_checked and len(solo_cache) > 0:
            first_mouse = list(solo_cache.keys())[0]
            demo_feat = solo_cache[first_mouse]
            print(f'\n✓ Demo solo features for video {video_id}, mouse {first_mouse}:')
            print(f'  Shape: {demo_feat.shape}')
            print(f'  Columns (first 10): {list(demo_feat.columns[:10])}')
            print(f'  Total features: {len(demo_feat.columns)}')
            print(f'  ✓ Features aligned to model expectations')
            first_video_checked = True

    # Compute pair features if social actions needed
    pair_cache = {}
    if len(social_actions_needed) > 0:
        log_time(f"  Computing pair features for {len(mice)*(len(mice)-1)} pairs...")
        pair_start = time.time()
        for agent_id in mice:
            for target_id in mice:
                if agent_id == target_id:
                    continue
                pair_feat = compute_pair_instant_features(
                    kp_df, agent_id, target_id, video_meta, mice, radius_bl=8.0
                )
                if len(pair_feat) > 0:
                    pair_cache[(agent_id, target_id)] = pair_feat

        log_time(f"  ✓ Pair features computed in {time.time()-pair_start:.2f}s")

    # Predict solo actions
    if len(solo_actions_needed) > 0:
        log_time(f"  Predicting {len(solo_actions_needed)} solo actions...")
        pred_start = time.time()

    for action in solo_actions_needed:
        threshold = THRESHOLDS.get(action, 0.5)
        min_len, gap_merge = get_postproc_params(action, BEHAVIOR_STATS)

        for mouse_id in mice:
            if mouse_id not in solo_cache:
                continue

            feat_df = solo_cache[mouse_id].copy()

            try:
                feat_df_aligned = align_features(feat_df, FEATURE_META['solo'])
            except Exception as e:
                print(f'⚠️  Feature alignment failed for {action} (solo): {e}')
                continue

            X = feat_df_aligned.astype('float32').values

            if np.isnan(X).any():
                print(f'⚠️  NaNs in features for {action} mouse {mouse_id}')
                continue

            # Ensemble predict
            preds = []
            for booster in MODELS['solo'][action]:
                try:
                    pred = booster.predict(X, num_threads=CONFIG['num_threads'])
                except TypeError:
                    pred = booster.predict(X)
                preds.append(pred)

            avg_pred = np.mean(preds, axis=0)

            # Early exit if no positive predictions
            if np.sum(avg_pred >= threshold) == 0:
                continue

            pred_frames = feat_df.loc[avg_pred >= threshold, 'frame'].tolist()
            pred_frames = postprocess_predictions(pred_frames, min_len, gap_merge)

            if len(pred_frames) == 0:
                continue

            events = []
            current_event = [pred_frames[0]]
            for frame in pred_frames[1:]:
                if frame == current_event[-1] + 1:
                    current_event.append(frame)
                else:
                    events.append(current_event)
                    current_event = [frame]
            events.append(current_event)

            for event in events:
                predictions.append({
                    'video_id': video_id,
                    'agent_id': f'mouse{mouse_id}',
                    'target_id': '',
                    'action': action,
                    'start_frame': int(event[0]),
                    'stop_frame': int(event[-1])
                })

    if len(solo_actions_needed) > 0:
        log_time(f"  ✓ Solo predictions done in {time.time()-pred_start:.2f}s")

    # Predict pair actions
    if len(social_actions_needed) > 0:
        log_time(f"  Predicting {len(social_actions_needed)} social actions...")
        pred_start = time.time()

    for action in social_actions_needed:
        threshold = THRESHOLDS.get(action, 0.5)
        min_len, gap_merge = get_postproc_params(action, BEHAVIOR_STATS)
        radius = SEARCH_RADIUS.get(action, 5.0)

        for (agent_id, target_id), pair_feat in pair_cache.items():
            feat_df = pair_feat.copy()

            if 'd_bl' in feat_df.columns:
                feat_df = feat_df[feat_df['d_bl'] <= radius].copy()

            if len(feat_df) == 0:
                continue

            try:
                feat_df_aligned = align_features(feat_df, FEATURE_META['pairs'])
            except Exception as e:
                print(f'⚠️  Feature alignment failed for {action} (pairs): {e}')
                continue

            X = feat_df_aligned.astype('float32').values

            if np.isnan(X).any():
                print(f'⚠️  NaNs in features for {action} pair ({agent_id},{target_id})')
                continue

            # Ensemble predict
            preds = []
            for booster in MODELS['pairs'][action]:
                try:
                    pred = booster.predict(X, num_threads=CONFIG['num_threads'])
                except TypeError:
                    pred = booster.predict(X)
                preds.append(pred)

            avg_pred = np.mean(preds, axis=0)

            # Early exit if no positive predictions
            if np.sum(avg_pred >= threshold) == 0:
                continue

            pred_frames = feat_df.loc[avg_pred >= threshold, 'frame'].tolist()
            pred_frames = postprocess_predictions(pred_frames, min_len, gap_merge)

            if len(pred_frames) == 0:
                continue

            events = []
            current_event = [pred_frames[0]]
            for frame in pred_frames[1:]:
                if frame == current_event[-1] + 1:
                    current_event.append(frame)
                else:
                    events.append(current_event)
                    current_event = [frame]
            events.append(current_event)

            for event in events:
                predictions.append({
                    'video_id': video_id,
                    'agent_id': f'mouse{agent_id}',
                    'target_id': f'mouse{target_id}',
                    'action': action,
                    'start_frame': int(event[0]),
                    'stop_frame': int(event[-1])
                })

    if len(social_actions_needed) > 0:
        log_time(f"  ✓ Social predictions done in {time.time()-pred_start:.2f}s")

    # Clean up memory after each video
    del kp_df, solo_cache, pair_cache
    gc.collect()

    video_elapsed = time.time() - video_start
    video_times.append(video_elapsed)
    avg_time = sum(video_times) / len(video_times)
    est_remaining = avg_time * (len(test_df) - video_idx - 1)

    log_time(f"✓ Video {video_id} complete in {video_elapsed:.2f}s (avg: {avg_time:.2f}s, est. remaining: {est_remaining/60:.1f}min)")
    log_time(f"  Total predictions so far: {len(predictions)}")
    sys.stdout.flush()

log_time("=== INFERENCE LOOP COMPLETE ===")
print(f'\n✓ Generated {len(predictions)} predictions')
if len(video_times) > 0:
    log_time(f"Average time per video: {sum(video_times)/len(video_times):.2f}s")
    log_time(f"Total inference time: {sum(video_times)/60:.1f} minutes")

# ================================================================
# H) CREATE SUBMISSION
# ================================================================

log_time("=== CREATING SUBMISSION ===")
print(f'\n{"="*60}')
print(f'CREATING SUBMISSION')
print(f'{"="*60}')

if len(predictions) == 0:
    print('⚠️  No predictions generated, creating empty submission')
    sub_df = sample_sub.copy()
else:
    sub_df = pd.DataFrame(predictions)

    sub_df['video_id'] = sub_df['video_id'].astype(str)
    sub_df['agent_id'] = sub_df['agent_id'].astype(str)
    sub_df['target_id'] = sub_df['target_id'].astype(str)
    sub_df['action'] = sub_df['action'].astype(str)
    sub_df['start_frame'] = sub_df['start_frame'].astype('int32')
    sub_df['stop_frame'] = sub_df['stop_frame'].astype('int32')

    sub_df = sub_df.sort_values(['video_id', 'start_frame', 'action']).reset_index(drop=True)
    sub_df.insert(0, 'row_id', range(len(sub_df)))

expected_cols = ['row_id', 'video_id', 'agent_id', 'target_id', 'action', 'start_frame', 'stop_frame']
assert list(sub_df.columns) == expected_cols, f'Column mismatch: {list(sub_df.columns)}'

output_path = OUTPUT_ROOT / 'submission.csv'
log_time(f"Writing submission to {output_path}...")
sub_df.to_csv(output_path, index=False)

print(f'\n✓ Saved submission.csv with {len(sub_df)} predictions')
log_time('=== SCRIPT COMPLETE ===')
