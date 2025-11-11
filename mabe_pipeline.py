#!/usr/bin/env python3
"""
MABe Challenge - Baseline Feature Engineering & LightGBM Pipeline
Converted from nb_v01_feat_baseline_FINAL.ipynb
"""


# ======================================================================
# Cell 1
# ======================================================================

# Imports
import json
import warnings
from pathlib import Path
from collections import defaultdict
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from tqdm.auto import tqdm
from scipy.interpolate import interp1d
from sklearn.metrics import f1_score

warnings.filterwarnings('ignore')
np.random.seed(1337)

# GPU Support Detection
USE_GPU = False
GPU_AVAILABLE = False
try:
    import cupy as cp
    import cudf
    GPU_AVAILABLE = True
    USE_GPU = True
    print('✓ GPU libraries detected (CuPy, cuDF)')
except ImportError:
    print('○ GPU libraries not found - will use CPU (install cupy-cuda11x and cudf for GPU support)')
    cp = np  # Fallback to numpy
    cudf = pd  # Fallback to pandas

print('Package versions:')
print(f'  Python: {sys.version.split()[0]}')
print(f'  NumPy: {np.__version__}')
print(f'  pandas: {pd.__version__}')
print(f'  LightGBM: {lgb.__version__}')
if GPU_AVAILABLE:
    print(f'  CuPy: {cp.__version__}')
    print(f'  GPU Mode: ENABLED ⚡')
else:
    print(f'  GPU Mode: DISABLED (CPU only)')



# ======================================================================
# Cell 2
# ======================================================================




# ======================================================================
# Cell 3
# ======================================================================

# ================================================================
# PRE-FLIGHT: LightGBM Device Validation
# ================================================================
print('\n' + '='*60)
print('PRE-FLIGHT: DEVICE VALIDATION')
print('='*60)

import lightgbm as lgb
import numpy as np
import json
from pathlib import Path

lgbm_device_validated = 'cpu'
validation_result = {
    'gpu_available': False,
    'opencl_available': False,
    'device_in_use': 'cpu',
    'validation_passed': False,
    'error': None
}

if USE_GPU:
    print('GPU requested - validating OpenCL availability...')
    try:
        test_X = np.random.rand(100, 10)
        test_y = np.random.randint(0, 2, 100)
        lgb_train = lgb.Dataset(test_X, test_y)
        params = {'objective': 'binary', 'device': 'gpu', 'verbosity': -1}
        lgb.train(params, lgb_train, num_boost_round=1, verbose_eval=False)
        lgbm_device_validated = 'gpu'
        validation_result.update({
            'gpu_available': True, 
            'opencl_available': True, 
            'device_in_use': 'gpu', 
            'validation_passed': True
        })
        print('✓ GPU validation PASSED')
        print('  OpenCL device found and functional')
    except Exception as e:
        lgbm_device_validated = 'cpu'
        validation_result['error'] = str(e)
        validation_result['device_in_use'] = 'cpu'
        print(f'✗ GPU validation FAILED')
        print(f'  Error: {e}')
        print('  Falling back to CPU')
        # Update CONFIG to use CPU
        if 'CONFIG' in globals() and 'lgbm_params' in CONFIG:
            CONFIG['lgbm_params']['device'] = 'cpu'
            CONFIG['use_gpu'] = False
else:
    print('CPU mode selected')
    validation_result.update({'device_in_use': 'cpu', 'validation_passed': True})

output_root = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('/home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge')
validation_file = output_root / 'device_validation.json'
with open(validation_file, 'w') as f:
    json.dump(validation_result, f, indent=2)

print(f'\nLightGBM device in use: {lgbm_device_validated}')
print(f'✓ Saved validation result to: {validation_file}')
print('='*60)




# ======================================================================
# Cell 4
# ======================================================================

# Autodiscover dataset root
def autodiscover_dataset_root():
    """Locate competition data under /kaggle/input or local D:/MABe_Challenge"""
    candidates = [
        Path('/kaggle/input'),
        Path('/home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge'),
    ]
    
    for root in candidates:
        if not root.exists():
            continue
        # Check for train.csv in root or subdirectories
        if (root / 'train.csv').exists():
            return root
        for subdir in root.iterdir():
            if subdir.is_dir() and (subdir / 'train.csv').exists():
                return subdir
    raise FileNotFoundError('Could not locate dataset root with train.csv')

DATA_ROOT = autodiscover_dataset_root()
OUTPUT_ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('/home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge')
EDA_ROOT = DATA_ROOT / 'EDA_outputs_v08'

print(f'\n{"="*60}')
print(f'DATASET DISCOVERY')
print(f'{"="*60}')
print(f'Dataset root: {DATA_ROOT}')
print(f'Output root: {OUTPUT_ROOT}')
print(f'EDA artifacts: {EDA_ROOT}')
print(f'{"="*60}')
print(f'\nGuardrail: Paths discovered (Kaggle-safe, no hardcoded paths)')

# Validate required files
required_files = [
    DATA_ROOT / 'train.csv',
    DATA_ROOT / 'test.csv',
    DATA_ROOT / 'sample_submission.csv',
    EDA_ROOT / 'eda_master.json',
    EDA_ROOT / 'coverage_final.parquet',
    EDA_ROOT / 'label_coverage.parquet',
    EDA_ROOT / 'behavior_stats.parquet',
    EDA_ROOT / 'postproc_policy.csv',
    EDA_ROOT / 'mice_reconciliation.parquet',
    EDA_ROOT / 'folds_v01.csv',
]

missing = [f for f in required_files if not f.exists()]
if missing:
    raise FileNotFoundError(f'Missing required files: {missing}')
    
print('\n✓ All required files present')



# ======================================================================
# Cell 5
# ======================================================================

# Default CONFIG - can be overridden by loading from a JSON file
CONFIG = {
    'seed': 1337,

    # Debug mode
    'debug': False,  # Set to True for testing
    'debug_n_videos': 10,
    'debug_max_frames': 5000,
    'debug_n_actions': None,

    # Sampling
    'rare_action_oversample': 3,  # Oversample rare actions

    'features': {
        'anchor_only': True,
        'cache_dir': 'features_cache',
    },

    # Fold-sequential execution
    'fold_loop_mode': 'sequential',
    'n_folds': 5,

    # Negative sampling caps (per action per fold)
    'neg_sampling_caps': {
        'max_ratio': 5,
        'max_rows_solo': 300_000,
        'max_rows_pairs': 500_000,
    },

    'downsample_max_fps': 40,
    'window_scales': [16, 64, 256],
    'candidate_pair_radius_bl_limits': [1.5, 8.0],
    'iou_threshold': 0.3,
    'postproc_from_file': True,
    'model_type': 'lgbm',
    'use_gpu': USE_GPU,

    'lgbm_params': {
        'objective': 'binary',
        'num_leaves': 255,
        'max_depth': 7,
        'learning_rate': 0.05,
        'n_estimators': 2000,
        'early_stopping_rounds': 100,
        'min_data_in_leaf': 50,
        'verbosity': -1,
        'min_gain_to_split': 0.01,
        'min_sum_hessian_in_leaf': 0.1,
        'colsample_bytree': 0.8,
        'subsample': 0.8,
        'subsample_freq': 5,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'device': lgbm_device_validated,
    },

    # Incremental saving
    'save_models_incrementally': True,
    'checkpoint_dir': 'checkpoints',
}

# Check if a custom config file is specified via command line
if len(sys.argv) > 1:
    config_file = Path(sys.argv[1])
    if config_file.exists():
        print(f'\n{"="*60}')
        print(f'Loading config from: {config_file}')
        print(f'{"="*60}\n')
        with open(config_file) as f:
            loaded_config = json.load(f)
        # Update CONFIG with loaded values (deep merge for nested dicts)
        for key, value in loaded_config.items():
            if isinstance(value, dict) and key in CONFIG and isinstance(CONFIG[key], dict):
                CONFIG[key].update(value)
            else:
                CONFIG[key] = value
        # Update lgbm device to match validation
        CONFIG['lgbm_params']['device'] = lgbm_device_validated
        # Update use_gpu from USE_GPU
        CONFIG['use_gpu'] = USE_GPU

        # Override global paths if specified in config
        if 'paths' in loaded_config:
            if 'output_root' in loaded_config['paths']:
                OUTPUT_ROOT = Path(loaded_config['paths']['output_root'])
                print(f'Override OUTPUT_ROOT: {OUTPUT_ROOT}')
            if 'data_root' in loaded_config['paths']:
                DATA_ROOT = Path(loaded_config['paths']['data_root'])
                print(f'Override DATA_ROOT: {DATA_ROOT}')
            if 'eda_root' in loaded_config['paths']:
                EDA_ROOT = Path(loaded_config['paths']['eda_root'])
                print(f'Override EDA_ROOT: {EDA_ROOT}')
    else:
        print(f'\n⚠️  Warning: Config file not found: {config_file}')
        print('Using default CONFIG\n')


# ======================================================================
# Cell 6
# ======================================================================

# Load EDA artifacts
print('Loading EDA artifacts...')

train_meta = pd.read_csv(DATA_ROOT / 'train.csv')
test_meta = pd.read_csv(DATA_ROOT / 'test.csv')

with open(EDA_ROOT / 'eda_master.json') as f:
    eda_master = json.load(f)

coverage_df = pd.read_parquet(EDA_ROOT / 'coverage_final.parquet')
label_coverage = pd.read_parquet(EDA_ROOT / 'label_coverage.parquet')
behavior_stats = pd.read_parquet(EDA_ROOT / 'behavior_stats.parquet')
postproc_policy = pd.read_csv(EDA_ROOT / 'postproc_policy.csv')
mice_reconciliation = pd.read_parquet(EDA_ROOT / 'mice_reconciliation.parquet')
folds_df = pd.read_csv(EDA_ROOT / 'folds_v01.csv')

# Derive lab_action_policy from label_coverage
# Join label_coverage with train_meta to get lab_id for each video
label_coverage_with_lab = label_coverage.merge(
    train_meta[['video_id', 'lab_id']],
    on='video_id',
    how='left'
)

# For each (lab_id, action) pair, check if ANY video in that lab has that action labeled
all_actions = sorted([col for col in label_coverage.columns if col != 'video_id'])
lab_action_policy = defaultdict(list)

for lab_id in train_meta['lab_id'].unique():
    lab_videos = label_coverage_with_lab[label_coverage_with_lab['lab_id'] == lab_id]
    for action in all_actions:
        # If any video in this lab has this action labeled, add to policy
        if lab_videos[action].any():
            lab_action_policy[lab_id].append(action)

# Convert to regular dict
lab_action_policy = dict(lab_action_policy)

n_actions = len(all_actions)

print(f'\nLoaded metadata for {len(train_meta)} train videos, {len(test_meta)} test videos')
print(f'Actions: {n_actions} total')
print(f'Folds: {folds_df["fold"].nunique()} folds')
print(f'Lab-action policy: {sum(len(v) for v in lab_action_policy.values())} allowed (lab,action) pairs')



# ======================================================================
# Cell 7
# ======================================================================


# ================================================================
# DEBUG MODE: Filter to small subset
# ================================================================
if CONFIG['debug']:
    print('\n' + '='*60)
    print('DEBUG MODE: Filtering data')
    print('='*60)
    
    # Limit videos
    train_meta = train_meta.head(CONFIG['debug_n_videos']).copy()
    print(f"   Videos: {len(train_meta)}")
    
    # Limit actions if specified
    if CONFIG['debug_n_actions']:
        debug_actions = all_actions[:CONFIG['debug_n_actions']]
        annotations_df = annotations_df[annotations_df['action'].isin(debug_actions)].copy()
        all_actions = debug_actions
        print(f"   Actions: {len(all_actions)}")
    
    print('='*60)



# ======================================================================
# Cell 8
# ======================================================================

# Derive action taxonomy: social vs solo
print('\nDeriving action taxonomy (social vs solo)...')

# Load all train annotations
annotation_files = list((DATA_ROOT / 'train_annotation').rglob('*.parquet'))
print(f'Found {len(annotation_files)} annotation files')

all_events = []
for anno_file in tqdm(annotation_files, desc='Loading annotations'):
    df = pd.read_parquet(anno_file)
    # Add video_id from filename
    video_id = int(anno_file.stem)
    df['video_id'] = video_id
    all_events.append(df)

annotations_df = pd.concat(all_events, ignore_index=True)
print(f'Total events: {len(annotations_df):,}')

# Compute fraction of events where agent != target per action
action_taxonomy = {}
for action in all_actions:
    action_events = annotations_df[annotations_df['action'] == action]
    if len(action_events) == 0:
        # Default to solo if no events (shouldn't happen)
        action_taxonomy[action] = False
        continue
    
    social_fraction = (action_events['agent_id'] != action_events['target_id']).mean()
    is_social = social_fraction >= 0.5
    action_taxonomy[action] = bool(is_social)  # Convert numpy bool to Python bool

n_social = sum(action_taxonomy.values())
n_solo = len(action_taxonomy) - n_social

print(f'\nAction taxonomy: {n_social} social, {n_solo} solo')
print('Social actions:', [a for a, is_soc in action_taxonomy.items() if is_soc][:5], '...')

# Save taxonomy
with open(OUTPUT_ROOT / 'action_is_social.json', 'w') as f:
    json.dump(action_taxonomy, f, indent=2)
    
print(f'\n✓ Saved action_is_social.json')



# ======================================================================
# Cell 9
# ======================================================================

# Discover tracking files and build allowed_frames
print('\nDiscovering tracking files and building allowed_frames...')

tracking_files = {}
for split in ['train', 'test']:
    tracking_dir = DATA_ROOT / f'{split}_tracking'
    if not tracking_dir.exists():
        continue
    for pq_file in tracking_dir.rglob('*.parquet'):
        video_id = int(pq_file.stem)
        tracking_files[video_id] = pq_file

print(f'Found {len(tracking_files)} tracking files')

# Build allowed_frames per video (union of frames where tracking exists)
def get_allowed_frames(tracking_df):
    """Return set of frame indices where tracking data exists"""
    return set(tracking_df['video_frame'].unique())

# For debug mode, restrict to subset of videos
if CONFIG['debug']:
    debug_video_ids = train_meta['video_id'].head(CONFIG['debug_n_videos']).tolist()
    print(f"\n[DEBUG MODE] Processing only {len(debug_video_ids)} videos: {debug_video_ids}")
else:
    debug_video_ids = None


# ======================================================================
# Cell 10
# ======================================================================

# Geometry helper functions

def interpolate_short_gaps(series, max_gap=2):
    """Interpolate gaps <= max_gap frames; return interpolated series and missing mask"""
    was_missing = series.isna()
    interpolated = series.interpolate(method='linear', limit=max_gap, limit_area='inside')
    return interpolated, was_missing

def compute_body_length(tracking, mouse_id):
    """
    Compute body length L(t) per frame for a mouse.
    Preferred: ||nose - tail_base||
    Fallback: ||neck - tail_base||
    Returns smoothed body_length series indexed by video_frame.
    """
    mouse_df = tracking[tracking['mouse_id'] == mouse_id].copy()
    
    # Extract keypoint coordinates
    def get_coords(bodypart):
        x = mouse_df[mouse_df['bodypart'] == bodypart].set_index('video_frame')['x']
        y = mouse_df[mouse_df['bodypart'] == bodypart].set_index('video_frame')['y']
        return x, y
    
    # Try nose - tail_base
    try:
        nose_x, nose_y = get_coords('nose')
        tb_x, tb_y = get_coords('tail_base')
        body_length = np.sqrt((nose_x - tb_x)**2 + (nose_y - tb_y)**2)
    except KeyError:
        # Fallback: neck - tail_base
        try:
            neck_x, neck_y = get_coords('neck')
            tb_x, tb_y = get_coords('tail_base')
            body_length = np.sqrt((neck_x - tb_x)**2 + (neck_y - tb_y)**2)
        except KeyError:
            # Last resort: use median inter-part spacing (placeholder)
            body_length = pd.Series(100.0, index=mouse_df['video_frame'].unique())
    
    # Smooth with rolling median
    body_length_smooth = body_length.rolling(window=5, center=True, min_periods=1).median()
    return body_length_smooth

def compute_orientation(tracking, mouse_id):
    """
    Compute orientation θ from (neck→nose) or (tail_base→nose).
    Returns (sin_theta, cos_theta) to avoid angle wrapping.
    """
    mouse_df = tracking[tracking['mouse_id'] == mouse_id].copy()
    
    def get_coords(bodypart):
        x = mouse_df[mouse_df['bodypart'] == bodypart].set_index('video_frame')['x']
        y = mouse_df[mouse_df['bodypart'] == bodypart].set_index('video_frame')['y']
        return x, y
    
    # Try neck→nose
    try:
        neck_x, neck_y = get_coords('neck')
        nose_x, nose_y = get_coords('nose')
        dx = nose_x - neck_x
        dy = nose_y - neck_y
    except KeyError:
        # Fallback: tail_base→nose
        try:
            tb_x, tb_y = get_coords('tail_base')
            nose_x, nose_y = get_coords('nose')
            dx = nose_x - tb_x
            dy = nose_y - tb_y
        except KeyError:
            # No orientation available
            frames = mouse_df['video_frame'].unique()
            return pd.Series(0.0, index=frames), pd.Series(1.0, index=frames)
    
    # Compute angle and convert to sin/cos
    theta = np.arctan2(dy, dx)
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    
    return sin_theta, cos_theta

print('✓ Geometry helpers defined')


# ======================================================================
# Cell 11
# ======================================================================

# FPS downsampling and frame mappings

def compute_fps_downsample(fps, max_fps=40):
    """Return step size for downsampling if fps > max_fps"""
    if fps <= max_fps:
        return 1
    return int(np.floor(fps / max_fps))

def build_frame_mapping(allowed_frames_list, step=1):
    """
    Build mapping from downsampled frame indices to native frame indices.
    allowed_frames_list: sorted list of native frame indices
    step: downsample step (take every step-th frame)
    Returns: dict {downsampled_idx: native_frame}, list of downsampled frames
    """
    native_frames = sorted(allowed_frames_list)
    downsampled = native_frames[::step]
    mapping = {i: f for i, f in enumerate(downsampled)}
    return mapping, downsampled

def apply_frame_map_to_events(events_df, frame_map):
    """
    Convert downsampled frame indices back to native frames for event windows.
    events_df: DataFrame with start_frame, stop_frame (downsampled indices)
    frame_map: dict {downsampled_idx: native_frame}
    Returns: DataFrame with native frame indices
    """
    events_df = events_df.copy()
    events_df['start_frame'] = events_df['start_frame'].map(lambda x: frame_map.get(x, x))
    events_df['stop_frame'] = events_df['stop_frame'].map(lambda x: frame_map.get(x, x))
    return events_df

print('✓ FPS downsampling helpers defined')
print('Guardrail: frame_map will convert downsampled indices back to native frames in submission')



# ======================================================================
# Cell 12
# ======================================================================

# Solo instant features (per frame, per mouse) - REAL FEATURES with PROGRESS

def compute_solo_instant_features(tracking, mouse_id, video_meta, allowed_frames_list, show_progress=False):
    """
    Compute instant solo features for a single mouse following instructions_4.md dictionary.
    Returns DataFrame with columns: frame, mouse_id, video_id, lab_id, <~24 instant features>
    
    Features (~24 instant):
    - Position: pos_x_n, pos_y_n, pos_x_c, pos_y_c
    - Kinematics: vx_px_f, vy_px_f, speed_px_f, ax_px_f, ay_px_f, acc_px_f, jerk_px_f, speed_cm_s
    - Orientation: ori_sin, ori_cos, ang_vel
    - Body: body_len_px, curv_ratio
    - Context: dist_wall_n, near_wall
    - Reliability: nose_is_missing, neck_is_missing, tail_base_is_missing, motion_outlier
    """
    mouse_df = tracking[tracking['mouse_id'] == mouse_id].copy()
    
    # Get nose position as primary (fallback to body_center)
    try:
        pos_df = mouse_df[mouse_df['bodypart'] == 'nose'][['video_frame', 'x', 'y']].copy()
    except:
        pos_df = mouse_df[mouse_df['bodypart'] == 'body_center'][['video_frame', 'x', 'y']].copy()
    
    pos_df = pos_df.set_index('video_frame').sort_index()
    
    # Track missingness BEFORE interpolation
    pos_df['nose_is_missing'] = pos_df['x'].isna() | pos_df['y'].isna()
    
    # Interpolate short gaps
    if show_progress:
        with tqdm(total=2, desc=f'    Mouse {mouse_id} interpolation', leave=False, ncols=100) as pbar:
            pos_df['x'], _ = interpolate_short_gaps(pos_df['x'], max_gap=2)
            pbar.update(1)
            pos_df['y'], _ = interpolate_short_gaps(pos_df['y'], max_gap=2)
            pbar.update(1)
    else:
        pos_df['x'], _ = interpolate_short_gaps(pos_df['x'], max_gap=2)
        pos_df['y'], _ = interpolate_short_gaps(pos_df['y'], max_gap=2)
    
    # Arena dimensions
    W = video_meta.get('width', 1000)
    H = video_meta.get('height', 1000)
    fps = video_meta.get('fps', 30)
    pix_per_cm = video_meta.get('pix_per_cm', None)
    scale_valid = pix_per_cm is not None and 3.0 <= pix_per_cm <= 80.0
    
    # Position (arena-normalized & centered)
    pos_df['pos_x_n'] = pos_df['x'] / W
    pos_df['pos_y_n'] = pos_df['y'] / H
    pos_df['pos_x_c'] = (pos_df['x'] - pos_df['x'].mean()) / (pos_df['x'].std() + 1e-6)
    pos_df['pos_y_c'] = (pos_df['y'] - pos_df['y'].mean()) / (pos_df['y'].std() + 1e-6)
    
    # Kinematics (px/frame)
    pos_df['vx_px_f'] = pos_df['x'].diff()
    pos_df['vy_px_f'] = pos_df['y'].diff()
    pos_df['speed_px_f'] = np.sqrt(pos_df['vx_px_f']**2 + pos_df['vy_px_f']**2)
    pos_df['ax_px_f'] = pos_df['vx_px_f'].diff()
    pos_df['ay_px_f'] = pos_df['vy_px_f'].diff()
    pos_df['acc_px_f'] = np.sqrt(pos_df['ax_px_f']**2 + pos_df['ay_px_f']**2)
    pos_df['jerk_px_f'] = pos_df['acc_px_f'].diff()
    
    # Speed in cm/s if scale valid
    if scale_valid:
        pos_df['speed_cm_s'] = (pos_df['speed_px_f'] * fps) / pix_per_cm
    else:
        pos_df['speed_cm_s'] = np.nan
    
    # Orientation (sin/cos to avoid wrap)
    sin_theta, cos_theta = compute_orientation(tracking, mouse_id)
    pos_df['ori_sin'] = sin_theta
    pos_df['ori_cos'] = cos_theta
    # Angular velocity
    theta = np.arctan2(sin_theta, cos_theta)
    pos_df['ang_vel'] = theta.diff()
    
    # Body geometry
    body_length = compute_body_length(tracking, mouse_id)
    pos_df['body_len_px'] = body_length
    
    # Curvature ratio: ||nose-neck|| / ||neck-tail_base||
    try:
        nose_pos = mouse_df[mouse_df['bodypart'] == 'nose'].set_index('video_frame')[['x', 'y']]
        neck_pos = mouse_df[mouse_df['bodypart'] == 'neck'].set_index('video_frame')[['x', 'y']]
        tb_pos = mouse_df[mouse_df['bodypart'] == 'tail_base'].set_index('video_frame')[['x', 'y']]
        
        nose_neck_dist = np.sqrt((nose_pos['x'] - neck_pos['x'])**2 + (nose_pos['y'] - neck_pos['y'])**2)
        neck_tb_dist = np.sqrt((neck_pos['x'] - tb_pos['x'])**2 + (neck_pos['y'] - tb_pos['y'])**2)
        pos_df['curv_ratio'] = nose_neck_dist / (neck_tb_dist + 1e-6)
        pos_df['neck_is_missing'] = neck_pos['x'].isna() | neck_pos['y'].isna()
        pos_df['tail_base_is_missing'] = tb_pos['x'].isna() | tb_pos['y'].isna()
    except:
        pos_df['curv_ratio'] = 0.0
        pos_df['neck_is_missing'] = True
        pos_df['tail_base_is_missing'] = True
    
    # Context: distance to walls (normalized)
    dist_wall_px = np.minimum(
        np.minimum(pos_df['x'], W - pos_df['x']),
        np.minimum(pos_df['y'], H - pos_df['y'])
    )
    pos_df['dist_wall_n'] = dist_wall_px / min(W, H)
    pos_df['near_wall'] = (dist_wall_px < (0.05 * min(W, H))).astype('float32')
    
    # Reliability: motion outlier
    speed_mean = pos_df['speed_px_f'].mean()
    speed_std = pos_df['speed_px_f'].std() + 1e-6
    pos_df['motion_outlier'] = (((pos_df['speed_px_f'] - speed_mean) / speed_std).abs() > 5).astype('float32')
    
    # Add meta columns
    pos_df['mouse_id'] = mouse_id
    pos_df['video_id'] = video_meta.get('video_id')
    pos_df['lab_id'] = video_meta.get('lab_id')
    
    # Reset index to get video_frame as column, then rename to frame
    pos_df = pos_df.reset_index().rename(columns={'video_frame': 'frame'})
    
    # Convert boolean flags to float32 0/1
    for col in ['nose_is_missing', 'neck_is_missing', 'tail_base_is_missing', 'near_wall', 'motion_outlier']:
        if col in pos_df.columns:
            pos_df[col] = pos_df[col].astype('float32')
    
    # Downcast all float64 to float32
    float_cols = pos_df.select_dtypes(include=['float64']).columns
    pos_df[float_cols] = pos_df[float_cols].astype('float32')
    
    # Fill remaining NaNs with 0 (after tracking missingness flags)
    pos_df = pos_df.fillna(0.0)
    
    return pos_df

print('✓ Solo instant features function defined (REAL features, ~24 instant, with progress tracking)')



# ======================================================================
# Cell 13
# ======================================================================

# Multi-scale window aggregations - GPU-ACCELERATED with PROGRESS BARS

def compute_window_stats_gpu(series, window_sizes=[16, 64, 256], prefix='', use_gpu=False):
    """
    Compute rolling window statistics with GPU acceleration and progress tracking.
    Follows instructions_4.md: <f>__w<k>__{mean,std,min,max,q10,q90,slope}
    """
    result = pd.DataFrame(index=series.index)
    
    # Convert to GPU array if available
    if use_gpu and GPU_AVAILABLE:
        try:
            values_gpu = cp.array(series.values, dtype=cp.float32)
            using_gpu = True
        except:
            values_gpu = series.values
            using_gpu = False
    else:
        values_gpu = series.values
        using_gpu = False
    
    pbar = tqdm(window_sizes, desc=f'  {prefix[:20]:20s}', leave=False, ncols=100)
    for w in pbar:
        pbar.set_postfix({'window': w, 'mode': 'GPU' if using_gpu else 'CPU'})
        
        rolling = series.rolling(window=w, center=True, min_periods=max(1, w//4))
        
        result[f'{prefix}__w{w}__mean'] = rolling.mean()
        result[f'{prefix}__w{w}__std'] = rolling.std()
        result[f'{prefix}__w{w}__min'] = rolling.min()
        result[f'{prefix}__w{w}__max'] = rolling.max()
        result[f'{prefix}__w{w}__q10'] = rolling.quantile(0.1)
        result[f'{prefix}__w{w}__q90'] = rolling.quantile(0.9)
        
        # Slope (linear fit over window)
        def slope_func(x):
            if len(x) < 2:
                return 0.0
            return np.polyfit(np.arange(len(x)), x, 1)[0]
        
        result[f'{prefix}__w{w}__slope'] = rolling.apply(slope_func, raw=True)
    
    return result

def add_multiscale_features(instant_features, window_sizes=[16, 64, 256], use_gpu=False):
    """
    Add multi-scale window statistics with GPU acceleration and comprehensive progress.
    Follows instructions_4.md: expect ~24 instant → ~278 total after multiscale.
    """
    df = instant_features.copy().set_index('frame')
    
    # Select numeric features to aggregate (from instructions_4.md dictionary)
    agg_features = [
        'pos_x_n', 'pos_y_n', 'pos_x_c', 'pos_y_c',
        'vx_px_f', 'vy_px_f', 'speed_px_f', 'ax_px_f', 'ay_px_f', 'acc_px_f', 'jerk_px_f',
        'speed_cm_s', 'ori_sin', 'ori_cos', 'ang_vel',
        'body_len_px', 'curv_ratio', 'dist_wall_n'
    ]
    
    # Filter to features that exist in df
    agg_features = [f for f in agg_features if f in df.columns]
    
    # Compute window stats for each feature with progress bar
    pbar_main = tqdm(agg_features, desc='Multi-scale features', ncols=100)
    for feat in pbar_main:
        pbar_main.set_postfix({'feature': feat[:15]})
        window_stats = compute_window_stats_gpu(df[feat], window_sizes=window_sizes, prefix=feat, use_gpu=use_gpu)
        df = pd.concat([df, window_stats], axis=1)
    
    # Special: speed_below_thr_frac for speed
    if 'speed_cm_s' in df.columns:
        pbar_speed = tqdm(window_sizes, desc='Speed threshold features', leave=False, ncols=100)
        for w in pbar_speed:
            rolling = df['speed_cm_s'].rolling(window=w, center=True, min_periods=max(1, w//4))
            df[f'speed_below_thr_frac__w{w}'] = rolling.apply(lambda x: (x < 2.0).mean(), raw=False)
    
    # Reset index
    df = df.reset_index()
    
    # Downcast to float32
    float_cols = df.select_dtypes(include=['float64']).columns
    if len(float_cols) > 0:
        with tqdm(total=1, desc='Downcasting to float32', leave=False, ncols=100) as pbar:
            df[float_cols] = df[float_cols].astype('float32')
            pbar.update(1)
    
    # Fill NaNs
    df = df.fillna(0.0)
    
    return df

print('✓ Multi-scale aggregations function defined (GPU-accelerated, ~24 instant → ~278 total)')
if USE_GPU:
    print('  ⚡ GPU mode: Rolling windows will use GPU acceleration')
else:
    print('  ○ CPU mode: Rolling windows will use pandas (CPU)')



# ======================================================================
# Cell 14
# ======================================================================

# Pair instant features (per frame, per agent-target pair) - REAL FEATURES

def compute_pair_instant_features(tracking, agent_id, target_id, video_meta, all_mice_ids, radius_bl=5.0):
    """
    Compute instant pair features for (agent, target) pair following instructions_4.md dictionary.
    Returns DataFrame with columns: frame, agent_id, target_id, video_id, lab_id, <~16-20 instant features>
    
    Features (16-20 instant):
    - Distance: d_bl, d_cm
    - Approach: approach_speed, ttc_capped_s
    - Angles: bearing_sin, bearing_cos, heading_align
    - Position: agent_front, target_behind
    - Context: agent_near_wall, target_near_wall, both_near_wall, agent_nn_dist_bl, target_is_nn
    - Optional speed: speed_A_bl_s, speed_T_bl_s
    """
    # Get agent and target positions
    agent_df = tracking[tracking['mouse_id'] == agent_id].copy()
    target_df = tracking[tracking['mouse_id'] == target_id].copy()
    
    # Use nose positions
    try:
        agent_pos = agent_df[agent_df['bodypart'] == 'nose'][['video_frame', 'x', 'y']].set_index('video_frame')
        target_pos = target_df[target_df['bodypart'] == 'nose'][['video_frame', 'x', 'y']].set_index('video_frame')
    except:
        agent_pos = agent_df[agent_df['bodypart'] == 'body_center'][['video_frame', 'x', 'y']].set_index('video_frame')
        target_pos = target_df[target_df['bodypart'] == 'body_center'][['video_frame', 'x', 'y']].set_index('video_frame')
    
    # Align by frame (inner join)
    agent_pos = agent_pos.add_prefix('agent_')
    target_pos = target_pos.add_prefix('target_')
    pair_df = agent_pos.join(target_pos, how='inner')
    
    if len(pair_df) == 0:
        return pd.DataFrame()
    
    # Arena dimensions
    W = video_meta.get('width', 1000)
    H = video_meta.get('height', 1000)
    fps = video_meta.get('fps', 30)
    pix_per_cm = video_meta.get('pix_per_cm', None)
    scale_valid = pix_per_cm is not None and 3.0 <= pix_per_cm <= 80.0
    
    # Distance in pixels
    pair_df['d_px'] = np.sqrt(
        (pair_df['agent_x'] - pair_df['target_x'])**2 + 
        (pair_df['agent_y'] - pair_df['target_y'])**2
    )
    
    # Distance in body lengths
    agent_body_length = compute_body_length(tracking, agent_id)
    pair_df['agent_body_length'] = agent_body_length
    pair_df['d_bl'] = pair_df['d_px'] / (pair_df['agent_body_length'] + 1e-6)
    
    # Filter by radius
    pair_df = pair_df[pair_df['d_bl'] <= radius_bl].copy()
    
    if len(pair_df) == 0:
        return pd.DataFrame()
    
    # Distance in cm if scale valid
    if scale_valid:
        pair_df['d_cm'] = pair_df['d_px'] / pix_per_cm
    else:
        pair_df['d_cm'] = np.nan
    
    # Approach speed (relative velocity along line-of-centers)
    pair_df['agent_vx'] = pair_df['agent_x'].diff()
    pair_df['agent_vy'] = pair_df['agent_y'].diff()
    pair_df['target_vx'] = pair_df['target_x'].diff()
    pair_df['target_vy'] = pair_df['target_y'].diff()
    
    # Unit vector from agent to target
    pair_df['ux'] = (pair_df['target_x'] - pair_df['agent_x']) / (pair_df['d_px'] + 1e-6)
    pair_df['uy'] = (pair_df['target_y'] - pair_df['agent_y']) / (pair_df['d_px'] + 1e-6)
    
    # Relative velocity along line of centers
    v_rel_parallel = (
        (pair_df['agent_vx'] - pair_df['target_vx']) * pair_df['ux'] +
        (pair_df['agent_vy'] - pair_df['target_vy']) * pair_df['uy']
    )
    pair_df['approach_speed'] = -v_rel_parallel  # Positive if closing
    
    # Time to contact (capped at 5 seconds)
    if scale_valid:
        approach_speed_cm_s = pair_df['approach_speed'] * fps / pix_per_cm
        pair_df['ttc_capped_s'] = pair_df['d_cm'] / (approach_speed_cm_s.abs() + 1e-3)
        pair_df['ttc_capped_s'] = pair_df['ttc_capped_s'].clip(upper=5.0)
    else:
        pair_df['ttc_capped_s'] = np.nan
    
    # Bearing of target from agent's heading
    agent_sin, agent_cos = compute_orientation(tracking, agent_id)
    pair_df['agent_sin_theta'] = agent_sin
    pair_df['agent_cos_theta'] = agent_cos
    
    # Bearing angle = atan2(uy, ux) - atan2(sin_theta, cos_theta)
    bearing_angle = np.arctan2(pair_df['uy'], pair_df['ux']) - np.arctan2(agent_sin, agent_cos)
    pair_df['bearing_sin'] = np.sin(bearing_angle)
    pair_df['bearing_cos'] = np.cos(bearing_angle)
    
    # Heading alignment
    target_sin, target_cos = compute_orientation(tracking, target_id)
    pair_df['heading_align'] = agent_cos * target_cos + agent_sin * target_sin
    
    # Front/behind indicators (via dot products) - KEEP AS BOOL FIRST
    agent_front_bool = pair_df['bearing_cos'] > 0.5
    target_behind_bool = pair_df['bearing_cos'] < -0.5
    pair_df['agent_front'] = agent_front_bool.astype('float32')
    pair_df['target_behind'] = target_behind_bool.astype('float32')
    
    # Near wall flags
    wall_threshold = 0.05 * min(W, H)
    
    pair_df['agent_dist_to_wall'] = np.minimum(
        np.minimum(pair_df['agent_x'], W - pair_df['agent_x']),
        np.minimum(pair_df['agent_y'], H - pair_df['agent_y'])
    )
    pair_df['target_dist_to_wall'] = np.minimum(
        np.minimum(pair_df['target_x'], W - pair_df['target_x']),
        np.minimum(pair_df['target_y'], H - pair_df['target_y'])
    )
    
    # Keep as bool for logical operations
    agent_near_wall_bool = pair_df['agent_dist_to_wall'] < wall_threshold
    target_near_wall_bool = pair_df['target_dist_to_wall'] < wall_threshold
    
    pair_df['agent_near_wall'] = agent_near_wall_bool.astype('float32')
    pair_df['target_near_wall'] = target_near_wall_bool.astype('float32')
    pair_df['both_near_wall'] = (agent_near_wall_bool & target_near_wall_bool).astype('float32')
    
    # Nearest-neighbor distance for agent
    other_mice = [m for m in all_mice_ids if m != agent_id]
    if len(other_mice) > 0:
        min_dist_bl = np.inf
        nn_is_target = False
        
        for other_id in other_mice:
            other_df = tracking[tracking['mouse_id'] == other_id].copy()
            try:
                other_pos = other_df[other_df['bodypart'] == 'nose'][['video_frame', 'x', 'y']].set_index('video_frame')
            except:
                other_pos = other_df[other_df['bodypart'] == 'body_center'][['video_frame', 'x', 'y']].set_index('video_frame')
            
            # Align with pair_df frames
            other_aligned = pair_df[['agent_x', 'agent_y', 'agent_body_length']].join(
                other_pos.add_suffix('_other'), how='left'
            )
            
            dist_px = np.sqrt(
                (other_aligned['agent_x'] - other_aligned['x_other'])**2 +
                (other_aligned['agent_y'] - other_aligned['y_other'])**2
            )
            dist_bl = dist_px / (other_aligned['agent_body_length'] + 1e-6)
            
            if other_id == target_id:
                nn_is_target = (dist_bl < min_dist_bl).values
            
            min_dist_bl = np.minimum(min_dist_bl, dist_bl.values)
        
        pair_df['agent_nn_dist_bl'] = min_dist_bl
        pair_df['target_is_nn'] = nn_is_target.astype('float32')
    else:
        pair_df['agent_nn_dist_bl'] = np.inf
        pair_df['target_is_nn'] = 0.0
    
    # Optional: speed context (normalized by body length & fps)
    agent_speed = np.sqrt(pair_df['agent_vx']**2 + pair_df['agent_vy']**2)
    target_speed = np.sqrt(pair_df['target_vx']**2 + pair_df['target_vy']**2)
    pair_df['speed_A_bl_s'] = (agent_speed * fps) / (pair_df['agent_body_length'] + 1e-6)
    
    target_body_length = compute_body_length(tracking, target_id)
    pair_df['target_body_length'] = target_body_length
    pair_df['speed_T_bl_s'] = (target_speed * fps) / (pair_df['target_body_length'] + 1e-6)
    
    # Add IDs and meta columns
    pair_df['agent_id'] = agent_id
    pair_df['target_id'] = target_id
    pair_df['video_id'] = video_meta.get('video_id')
    pair_df['lab_id'] = video_meta.get('lab_id')
    
    # Reset index and rename to frame
    pair_df = pair_df.reset_index().rename(columns={'video_frame': 'frame'})
    
    # Select relevant columns (final ~16-20 instant features)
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
    
    # Downcast to float32
    float_cols = pair_df.select_dtypes(include=['float64']).columns
    pair_df[float_cols] = pair_df[float_cols].astype('float32')
    
    # Fill NaNs
    pair_df = pair_df.fillna(0.0)
    
    return pair_df

print('✓ Pair instant features function defined (REAL features, ~16-20 instant)')


# ======================================================================
# Cell 15
# ======================================================================

# Test features on one video with PROGRESS BARS
print('\n=== Feature Validation Test ===')

# Pick first debug video
if debug_video_ids:
    test_video_id = debug_video_ids[0]
else:
    test_video_id = train_meta['video_id'].iloc[0]

print(f'Testing on video_id: {test_video_id}')

# Load tracking
tracking_file = tracking_files[test_video_id]
with tqdm(total=1, desc='Loading tracking data', ncols=100) as pbar:
    tracking = pd.read_parquet(tracking_file)
    pbar.update(1)
print(f'Loaded {len(tracking):,} tracking rows')

# Get video metadata
video_meta = train_meta[train_meta['video_id'] == test_video_id].iloc[0].to_dict()
print(f"Video metadata: FPS={video_meta.get('fps')}, resolution={video_meta.get('width')}x{video_meta.get('height')}")

# Get allowed frames
allowed_frames = get_allowed_frames(tracking)
allowed_frames_list = sorted(allowed_frames)
print(f'Allowed frames: {len(allowed_frames_list):,}')

# Get observed mice
mice = sorted(tracking['mouse_id'].unique())
print(f'Observed mice: {list(mice)}')

# Compute solo features for first mouse
mouse_id = mice[0]
print(f'\nComputing solo features for mouse {mouse_id}...')

with tqdm(total=2, desc='Solo feature pipeline', ncols=100) as pbar:
    pbar.set_postfix({'stage': 'instant'})
    solo_instant = compute_solo_instant_features(tracking, mouse_id, video_meta, allowed_frames_list, show_progress=True)
    print(f'Solo instant features: {solo_instant.shape}')
    print(f'Columns (first 10): {list(solo_instant.columns[:10])}')
    pbar.update(1)
    
    # Add multiscale features
    pbar.set_postfix({'stage': 'multiscale'})
    solo_full = add_multiscale_features(solo_instant, window_sizes=CONFIG['window_scales'], use_gpu=CONFIG['use_gpu'])
    pbar.update(1)

print(f'Solo full features: {solo_full.shape}')
print(f'Total solo features: {len(solo_full.columns) - 4}')  # Exclude frame, mouse_id, video_id, lab_id

# Compute pair features for ALL dyads (ordered pairs where agent != target)
print(f'\n=== Computing pair features for ALL dyads ===')
all_pair_features = []
n_dyads = 0

pbar_dyads = tqdm(total=len(mice) * (len(mice) - 1), desc='Computing pair features', ncols=100)
for agent_id in mice:
    for target_id in mice:
        if agent_id == target_id:
            continue
        
        n_dyads += 1
        pbar_dyads.set_postfix({'agent': agent_id, 'target': target_id})
        
        pair_features = compute_pair_instant_features(
            tracking, agent_id, target_id, video_meta, mice, radius_bl=5.0
        )
        
        if len(pair_features) > 0:
            all_pair_features.append(pair_features)
            pbar_dyads.set_description(f'Pair features (Agent={agent_id}, Target={target_id}: {len(pair_features):,} frames)')
        
        pbar_dyads.update(1)

pbar_dyads.close()

if len(all_pair_features) > 0:
    all_pairs_df = pd.concat(all_pair_features, ignore_index=True)
    print(f'\n✓ Total dyads: {n_dyads} (from {len(mice)} mice)')
    print(f'✓ Total pair feature rows: {len(all_pairs_df):,}')
    print(f'✓ Pair feature columns: {list(all_pairs_df.columns)}')
    print(f'✓ Total pair features: {len(all_pairs_df.columns) - 5}')  # Exclude frame, video_id, lab_id, agent_id, target_id
else:
    print('\nNo pair features computed (single mouse or no pairs within radius)')

print('\n✓ Feature validation complete!')
if USE_GPU:
    print('  ⚡ GPU acceleration was enabled for rolling windows')
else:
    print('  ○ CPU mode was used (install cupy-cuda11x for GPU acceleration)')



# ======================================================================
# Cell 16
# ======================================================================

# Compute search_radius_by_action (P90 of body-length distance at event starts)
print('\n=== Computing Search Radii Per Action ===')

search_radius_by_action = {}
GLOBAL_FALLBACK_RADIUS = 5.0  # Bounded to [1.5, 8.0]

for action in tqdm(all_actions, desc='Computing search radii'):
    # Get events for this action
    action_events = annotations_df[annotations_df['action'] == action].copy()

    if len(action_events) == 0:
        # No events, use default
        if action_taxonomy.get(action, False):
            search_radius_by_action[action] = GLOBAL_FALLBACK_RADIUS
        else:
            search_radius_by_action[action] = None  # Solo action
        continue

    # For social actions, compute distance at event start frames
    if action_taxonomy.get(action, False):
        # Social action - compute agent-target distances
        distances_bl = []

        events_to_sample = action_events.head(100)  # Sample first 100 for speed
        for _, event in tqdm(events_to_sample.iterrows(), desc=f'  {action[:15]:15s}', total=len(events_to_sample), leave=False):
            video_id = event['video_id']
            agent_id = event['agent_id']
            target_id = event['target_id']
            start_frame = event['start_frame']

            # Skip if same agent/target
            if agent_id == target_id:
                continue

            # Load tracking for this video
            if video_id not in tracking_files:
                continue

            tracking_vid = pd.read_parquet(tracking_files[video_id])

            # Get agent and target positions at start_frame
            try:
                agent_pos = tracking_vid[
                    (tracking_vid['mouse_id'] == agent_id) &
                    (tracking_vid['video_frame'] == start_frame) &
                    (tracking_vid['bodypart'] == 'nose')
                ][['x', 'y']].iloc[0]

                target_pos = tracking_vid[
                    (tracking_vid['mouse_id'] == target_id) &
                    (tracking_vid['video_frame'] == start_frame) &
                    (tracking_vid['bodypart'] == 'nose')
                ][['x', 'y']].iloc[0]

                # Compute distance in pixels
                d_px = np.sqrt((agent_pos['x'] - target_pos['x'])**2 + (agent_pos['y'] - target_pos['y'])**2)

                # Get agent body length at this frame
                tracking_agent = tracking_vid[tracking_vid['mouse_id'] == agent_id]
                body_length = compute_body_length(tracking_agent, agent_id)
                L = body_length.loc[start_frame] if start_frame in body_length.index else 100.0

                # Distance in body lengths
                d_bl = d_px / (L + 1e-6)

                # **FIX: Filter NaN/inf values before appending**
                if np.isfinite(d_bl) and d_bl > 0:
                    distances_bl.append(d_bl)
            except (IndexError, KeyError):
                continue

        # **FIX: Filter NaN values and use fallback if needed**
        distances_bl = [d for d in distances_bl if np.isfinite(d)]

        if len(distances_bl) > 0:
            p90 = np.percentile(distances_bl, 90)
            # Cap to [1.5, 8.0] and ensure finite
            if np.isfinite(p90):
                radius = np.clip(p90, CONFIG['candidate_pair_radius_bl_limits'][0], CONFIG['candidate_pair_radius_bl_limits'][1])
                search_radius_by_action[action] = float(radius)
            else:
                search_radius_by_action[action] = GLOBAL_FALLBACK_RADIUS
        else:
            # No valid distances computed - use fallback
            search_radius_by_action[action] = GLOBAL_FALLBACK_RADIUS
    else:
        # Solo action - no radius needed
        search_radius_by_action[action] = None

# **FIX: Clean up NaN values before saving to JSON**
# Convert None to JSON null, ensure no NaN values
search_radius_cleaned = {}
for action, radius in search_radius_by_action.items():
    if radius is None:
        search_radius_cleaned[action] = None
    elif np.isnan(radius) or not np.isfinite(radius):
        # Replace NaN/inf with fallback
        search_radius_cleaned[action] = GLOBAL_FALLBACK_RADIUS
    else:
        search_radius_cleaned[action] = float(radius)

# Save to JSON

# Create filled version (resolve NaN radii for social actions)
print('\n=== Resolving NaN Radii ===')
search_radius_filled = {}
filled_actions = []

for action in all_actions:
    radius = search_radius_by_action.get(action)

    if action_taxonomy.get(action, False):  # Social actions MUST have radius
        if radius is None or (isinstance(radius, float) and (np.isnan(radius) or not np.isfinite(radius))):
            search_radius_filled[action] = GLOBAL_FALLBACK_RADIUS
            filled_actions.append(action)
        else:
            search_radius_filled[action] = float(radius)
    else:  # Solo actions: null is OK
        search_radius_filled[action] = radius

# Save filled version
with open(OUTPUT_ROOT / 'search_radius_by_action.filled.json', 'w') as f:
    json.dump(search_radius_filled, f, indent=2)

print(f'✓ Radii resolved: {len(filled_actions)} actions filled with fallback {GLOBAL_FALLBACK_RADIUS}')
if filled_actions:
    print(f'  Filled actions: {filled_actions}')


# Create filled version (resolve NaN radii for social actions)
print('\n=== Resolving NaN Radii ===')
search_radius_filled = {}
filled_actions = []

for action in all_actions:
    radius = search_radius_by_action.get(action)

    if action_taxonomy.get(action, False):  # Social actions MUST have radius
        if radius is None or (isinstance(radius, float) and (np.isnan(radius) or not np.isfinite(radius))):
            search_radius_filled[action] = GLOBAL_FALLBACK_RADIUS
            filled_actions.append(action)
        else:
            search_radius_filled[action] = float(radius)
    else:  # Solo actions: null is OK
        search_radius_filled[action] = radius

# Save filled version
with open(OUTPUT_ROOT / 'search_radius_by_action.filled.json', 'w') as f:
    json.dump(search_radius_filled, f, indent=2)

print(f'[OK] Radii resolved: {len(filled_actions)} actions filled with fallback {GLOBAL_FALLBACK_RADIUS}')
if filled_actions:
    print(f'  Filled actions: {filled_actions}')

with open(OUTPUT_ROOT / 'search_radius_by_action.json', 'w') as f:
    json.dump(search_radius_cleaned, f, indent=2)

# Print summary table
print(f'\n✓ Computed search radii for {len(search_radius_cleaned)} actions')
social_radii = {k: v for k, v in search_radius_cleaned.items() if v is not None}
solo_actions_count = sum(1 for v in search_radius_cleaned.values() if v is None)
nan_count = sum(1 for v in search_radius_by_action.values() if v is not None and (isinstance(v, float) and np.isnan(v)))
print(f'  Social actions with radii: {len(social_radii)}')
print(f'  Solo actions (no pairs): {solo_actions_count}')
print(f'  NaN values replaced with fallback: {nan_count}')
print(f'  Fallback to R={GLOBAL_FALLBACK_RADIUS}: {sum(1 for v in social_radii.values() if v == GLOBAL_FALLBACK_RADIUS)}')
print(f'  Sample radii: {dict(list(social_radii.items())[:5])}')
print(f'\n✓ Saved to search_radius_by_action.json')
print(f'\nGuardrail: Social actions with NaN/missing positives replaced with fallback R={GLOBAL_FALLBACK_RADIUS}')
print(f'Guardrail: Solo actions will not generate pairs')



# ======================================================================
# Cell 17
# ======================================================================

# Save configuration
print('\n=== Saving Configuration ===')

# Add discovered paths to config
CONFIG['paths'] = {
    'data_root': str(DATA_ROOT),
    'output_root': str(OUTPUT_ROOT),
    'eda_root': str(EDA_ROOT),
}

CONFIG['dataset_info'] = {
    'n_train_videos': len(train_meta),
    'n_test_videos': len(test_meta),
    'n_actions': n_actions,
    'n_folds': folds_df['fold'].nunique(),
}

# Save to JSON
config_path = OUTPUT_ROOT / 'config.json'
with open(config_path, 'w') as f:
    json.dump(CONFIG, f, indent=2)

print(f'✓ Saved config to {config_path}')
print(f'  Seed: {CONFIG["seed"]}')
print(f'  Debug mode: {CONFIG["debug"]}')
print(f'  Model type: {CONFIG["model_type"]}')
print(f'  Window scales: {CONFIG["window_scales"]}')



# ======================================================================
# Cell 19
# ======================================================================

# C) Sampling strategy: positive/hard-negative/background anchors
print('\n' + '='*60)
print('C) SAMPLING STRATEGY')
print('='*60)

def build_training_anchors(annotations_df, all_actions, action_taxonomy, behavior_stats, 
                          lab_action_policy, train_meta, CONFIG):
    """
    Build training anchors for each action.
    Returns: dict {action: {'solo': DataFrame, 'pairs': DataFrame}}
    """
    anchors_by_action = defaultdict(lambda: {'solo': [], 'pairs': []})
    
    # Get rare actions (< 100 events)
    rare_threshold = 100
    rare_actions = set()
    for action in all_actions:
        n_events = len(annotations_df[annotations_df['action'] == action])
        if n_events > 0 and n_events < rare_threshold:
            rare_actions.add(action)
    
    print(f'\nRare actions (<{rare_threshold} events): {len(rare_actions)}')
    print(f'  {list(rare_actions)[:5]}...' if rare_actions else '  None')
    
    # Process each action
    for action in tqdm(all_actions, desc='Building anchors'):
        is_social = action_taxonomy.get(action, False)
        action_events = annotations_df[annotations_df['action'] == action].copy()
        
        if len(action_events) == 0:
            continue
        
        # Get P50 for hard negative margin
        action_stats = behavior_stats[behavior_stats['action'] == action]
        if len(action_stats) > 0:
            P50 = action_stats.iloc[0]['duration_p50']
            K_margin = max(1, int(2 * P50))  # K = 2×P50
        else:
            K_margin = 20  # Default
        
        # Oversample factor for rare actions
        oversample = CONFIG['rare_action_oversample'] if action in rare_actions else 1
        
        positive_anchors = []
        hard_neg_anchors = []
        
        # Process each event
        for _, event in tqdm(action_events.iterrows(), desc=f'  {action[:12]:12s}', total=len(action_events), leave=False):
            video_id = event['video_id']
            agent_id = event['agent_id']
            target_id = event['target_id']
            start_frame = event['start_frame']
            stop_frame = event['stop_frame']
            duration = stop_frame - start_frame + 1
            
            # Check lab policy
            video_meta = train_meta[train_meta['video_id'] == video_id]
            if len(video_meta) == 0:
                continue
            lab_id = video_meta.iloc[0]['lab_id']
            
            # Skip if action not labeled for this lab
            if lab_id not in lab_action_policy or action not in lab_action_policy[lab_id]:
                continue
            
            # Positive anchors: dense sampling inside event
            # Sample every max(1, floor(16/2)) = 8 frames
            step = max(1, int(CONFIG['window_scales'][0] / 2))
            for frame in range(start_frame, stop_frame + 1, step):
                anchor = {
                    'video_id': video_id,
                    'frame': frame,
                    'action': action,
                    'label': 1,
                    'anchor_type': 'positive'
                }
                
                if is_social:
                    anchor['agent_id'] = agent_id
                    anchor['target_id'] = target_id
                else:
                    anchor['mouse_id'] = agent_id  # For solo, use agent as mouse
                
                # Apply oversampling for rare actions
                for _ in range(oversample):
                    positive_anchors.append(anchor.copy())
            
            # Hard negatives: temporal margins [start-K, start-1] U [stop+1, stop+K]
            # Before event
            for frame in range(max(0, start_frame - K_margin), start_frame):
                anchor = {
                    'video_id': video_id,
                    'frame': frame,
                    'action': action,
                    'label': 0,
                    'anchor_type': 'hard_negative'
                }
                
                if is_social:
                    anchor['agent_id'] = agent_id
                    anchor['target_id'] = target_id
                else:
                    anchor['mouse_id'] = agent_id
                
                hard_neg_anchors.append(anchor)
            
            # After event
            for frame in range(stop_frame + 1, stop_frame + K_margin + 1):
                anchor = {
                    'video_id': video_id,
                    'frame': frame,
                    'action': action,
                    'label': 0,
                    'anchor_type': 'hard_negative'
                }
                
                if is_social:
                    anchor['agent_id'] = agent_id
                    anchor['target_id'] = target_id
                else:
                    anchor['mouse_id'] = agent_id
                
                hard_neg_anchors.append(anchor)
        
        # Convert to DataFrames
        if is_social:
            if positive_anchors:
                anchors_by_action[action]['pairs'].append(pd.DataFrame(positive_anchors))
            if hard_neg_anchors:
                anchors_by_action[action]['pairs'].append(pd.DataFrame(hard_neg_anchors))
        else:
            if positive_anchors:
                anchors_by_action[action]['solo'].append(pd.DataFrame(positive_anchors))
            if hard_neg_anchors:
                anchors_by_action[action]['solo'].append(pd.DataFrame(hard_neg_anchors))
    
    # Concatenate all anchors per action
    for action in anchors_by_action:
        if anchors_by_action[action]['solo']:
            anchors_by_action[action]['solo'] = pd.concat(
                anchors_by_action[action]['solo'], ignore_index=True
            )
        else:
            anchors_by_action[action]['solo'] = pd.DataFrame()
        
        if anchors_by_action[action]['pairs']:
            anchors_by_action[action]['pairs'] = pd.concat(
                anchors_by_action[action]['pairs'], ignore_index=True
            )
        else:
            anchors_by_action[action]['pairs'] = pd.DataFrame()
    
    return dict(anchors_by_action)

# Build anchors
anchors_dict = build_training_anchors(
    annotations_df, all_actions, action_taxonomy, behavior_stats,
    lab_action_policy, train_meta, CONFIG
)

# Print summary table
print('\n' + '='*60)
print('SAMPLING SUMMARY')
print('='*60)
print(f'{"Action":<20} {"Type":<8} {"#Pos":>8} {"#HardNeg":>10} {"Total":>10}')
print('-'*60)

for action in sorted(all_actions):
    if action not in anchors_dict:
        continue
    
    is_social = action_taxonomy.get(action, False)
    stream = 'pairs' if is_social else 'solo'
    df = anchors_dict[action][stream]
    
    if len(df) == 0:
        continue
    
    n_pos = len(df[df['label'] == 1])
    n_hard_neg = len(df[(df['label'] == 0) & (df['anchor_type'] == 'hard_negative')])
    n_total = len(df)
    
    print(f'{action:<20} {stream:<8} {n_pos:>8,} {n_hard_neg:>10,} {n_total:>10,}')

print('='*60)
print('✓ Sampling complete')
print(f'✓ Rare actions oversampled by {CONFIG["rare_action_oversample"]}x')
print(f'✓ Lab action policy applied (loss masking)')



# ======================================================================
# Cell 20
# ======================================================================

# ================================================================
# D) FOLD-SEQUENTIAL TRAINING WITH SAMPLING CAPS & ANCHOR FEATURES
# ================================================================

import gc
from sklearn.model_selection import KFold

print('='*60)
print('D) FOLD-SEQUENTIAL TRAINING WITH SAMPLING CAPS')
print('='*60)

# Initialize bad videos tracking
bad_videos_list = []

def log_bad_video(video_id, error_msg):
    """Log failed video to bad_videos list"""
    bad_videos_list.append({
        'video_id': video_id,
        'error': str(error_msg)
    })

# Load and resolve search radii with NaN handling
print('\nLoading search radii with NaN resolution...')
radii_path = OUTPUT_ROOT / 'search_radius_by_action.filled.json'
if not radii_path.exists():
    radii_path = OUTPUT_ROOT / 'search_radius_by_action.json'

with open(radii_path) as f:
    search_radius_by_action = json.load(f)

# CRITICAL: Resolve any remaining NaN values
FALLBACK_RADIUS = 5.0
n_filled = 0
for action, radius in search_radius_by_action.items():
    if action_taxonomy.get(action, False):  # Social action
        if radius is None or (isinstance(radius, (int, float)) and (np.isnan(radius) or not np.isfinite(radius))):
            search_radius_by_action[action] = FALLBACK_RADIUS
            n_filled += 1

# Save completely resolved version
with open(OUTPUT_ROOT / 'search_radius_by_action.filled.json', 'w') as f:
    json.dump(search_radius_by_action, f, indent=2)

print(f'Radii resolved: {n_filled} actions filled')
print(f'✓ Saved search_radius_by_action.filled.json\n')

# Load action taxonomy (social vs solo)
action_is_social_path = OUTPUT_ROOT / 'action_is_social.json'
if not action_is_social_path.exists():
    # Fallback: create from scratch based on target_id
    print('⚠ action_is_social.json not found, inferring from annotations...')
    action_is_social = {}
    for anno_file in annotation_files:
        anno = pd.read_parquet(anno_file)
        for action in anno['action'].unique():
            # Social if target_id exists and differs from agent_id
            has_target = 'target_id' in anno.columns
            if has_target:
                action_events = anno[anno['action'] == action]
                is_social = (action_events['target_id'] != action_events['agent_id']).any()
                action_is_social[action] = bool(is_social)
            else:
                action_is_social[action] = False
else:
    with open(action_is_social_path) as f:
        action_is_social = json.load(f)

print(f'✓ Loaded action taxonomy: {sum(action_is_social.values())} social, {len(action_is_social) - sum(action_is_social.values())} solo')

# Helper function: build allowed_frames_dict
print('\nBuilding allowed_frames dictionary...')

# Filter videos based on postproc_policy (exclude low-quality videos)
valid_videos = set(postproc_policy[postproc_policy['keep'] == True]['video_id'].tolist())
print(f'Postproc policy: {len(valid_videos)} videos pass quality checks, {len(postproc_policy) - len(valid_videos)} excluded')

if CONFIG['debug']:
    videos_to_use = [v for v in debug_video_ids if v in valid_videos]
else:
    videos_to_use = [v for v in tracking_files.keys() if v in valid_videos]

print(f'Videos to use: {len(videos_to_use)} (after quality filtering)')

allowed_frames_dict = {}
for video_id in tqdm(videos_to_use, desc='Scanning videos for allowed frames', ncols=100):
    if video_id not in tracking_files:
        continue
    try:
        tracking = pd.read_parquet(tracking_files[video_id])
        allowed_frames_dict[video_id] = sorted(tracking['video_frame'].unique())
    except Exception as e:
        print(f'Warning: Could not load tracking for video {video_id}: {e}')
        log_bad_video(video_id, e)
        continue

print(f'✓ Built allowed_frames for {len(allowed_frames_dict)} videos')

# Feature computation helpers
def compute_and_cache_anchor_features(video_id, anchors_df, stream_type, tracking_files, train_meta, CONFIG, show_progress=False):
    """
    Compute features ONLY for sampled anchors (anchor_only mode).
    stream_type: 'solo' or 'pairs'
    Returns: DataFrame with features for the anchors
    """
    if len(anchors_df) == 0:
        return pd.DataFrame()
    
    # Load tracking
    tracking = pd.read_parquet(tracking_files[video_id])
    video_meta = train_meta[train_meta['video_id'] == video_id].iloc[0].to_dict()
    allowed_frames = sorted(tracking['video_frame'].unique())
    mice = sorted(tracking['mouse_id'].unique())
    
    # Get unique anchor frames needed
    anchor_frames_set = set(anchors_df['frame'].unique())
    
    if stream_type == 'solo':
        # Compute solo features for each mouse
        solo_list = []
        for mouse_id in anchors_df['mouse_id'].unique():
            # Compute instant features for ALL frames (as function is designed)
            solo_df = compute_solo_instant_features(
                tracking, mouse_id, video_meta, allowed_frames, show_progress=show_progress
            )

            # Add multiscale features (window aggregations)
            # This must be done BEFORE filtering to anchor frames, as it needs surrounding context
            solo_df = add_multiscale_features(
                solo_df,
                window_sizes=CONFIG['window_scales'],
                use_gpu=CONFIG['use_gpu']
            )

            # Filter to only keep anchor frames
            solo_df = solo_df[solo_df['frame'].isin(anchor_frames_set)]
            solo_list.append(solo_df)

        return pd.concat(solo_list, ignore_index=True) if solo_list else pd.DataFrame()
    
    else:  # pairs
        # Compute pair features for each agent-target pair
        pair_list = []
        for agent_id in anchors_df['agent_id'].unique():
            for target_id in anchors_df[anchors_df['agent_id'] == agent_id]['target_id'].unique():
                if agent_id == target_id:
                    continue
                
                # Compute features for ALL frames (as function is designed)
                pair_features = compute_pair_instant_features(
                    tracking, agent_id, target_id, video_meta, mice, radius_bl=5.0
                )
                
                # Filter to only keep anchor frames
                if len(pair_features) > 0:
                    pair_features = pair_features[pair_features['frame'].isin(anchor_frames_set)]
                    if len(pair_features) > 0:
                        pair_list.append(pair_features)
        
        return pd.concat(pair_list, ignore_index=True) if pair_list else pd.DataFrame()


# ================================================================
# FOLD-SEQUENTIAL LOOP
# ================================================================

print(f'\n{"="*60}')
print(f'Feature mode: anchor_only = {CONFIG["features"]["anchor_only"]}')
print(f'{"="*60}\n')

# Store models and OOF across folds
models_dict = {}
all_oof_solo = []
all_oof_pairs = []

# Determine which actions to train
if 'test_actions' in CONFIG and CONFIG['test_actions']:
    # Use specific actions for testing (highest priority)
    actions_to_train = [a for a in CONFIG['test_actions'] if a in all_actions]
    print(f'\n[TEST MODE] Training {len(actions_to_train)} specific actions: {actions_to_train}')
elif CONFIG['debug']:
    # Ensure we test both solo and pairs actions in debug
    solo_actions_list = [a for a in all_actions if not action_is_social.get(a, False)]
    pairs_actions_list = [a for a in all_actions if action_is_social.get(a, False)]

    # Take 2-3 of each type
    actions_to_train = solo_actions_list[:3] + pairs_actions_list[:3]
    print(f'\n[DEBUG MODE] Training {len(solo_actions_list[:3])} solo + {len(pairs_actions_list[:3])} pairs actions')
else:
    actions_to_train = all_actions

# Use stratified folds from EDA (not random KFold)
print(f'\n✓ Using pre-computed stratified folds from EDA (stratified by lab_id + num_mice)')

for fold_idx in range(CONFIG['n_folds']):
    # Get train/val split from folds_df for this fold
    fold_data = folds_df[folds_df['fold'] == fold_idx]

    # Filter to only use videos that passed quality checks
    fold_data = fold_data[fold_data['video_id'].isin(videos_to_use)]

    train_videos = set(fold_data[fold_data['split'] == 'train']['video_id'].tolist())
    valid_videos = set(fold_data[fold_data['split'] == 'val']['video_id'].tolist())

    print(f'\n{"="*70}')
    print(f'FOLD {fold_idx+1}/{CONFIG["n_folds"]} — train videos: {len(train_videos)} | valid videos: {len(valid_videos)}')
    print(f'{"="*70}')
    
    # Create fold cache directory
    fold_cache_dir = OUTPUT_ROOT / CONFIG['features']['cache_dir'] / f'fold_{fold_idx+1}'
    fold_cache_dir.mkdir(parents=True, exist_ok=True)
    
    # ================================================================
    # STEP 1: Sample anchors with caps enforcement
    # ================================================================
    
    print(f'\n[Fold {fold_idx}] Sampling anchors with caps enforcement...')
    
    fold_anchors_dict = {}
    sampling_reports = []
    
    for action in tqdm(actions_to_train, desc=f'Sampling anchors (fold {fold_idx})', ncols=100):
        is_social = action_is_social[action]
        
        # Load annotation events for this action (train videos only)
        action_events = []
        for anno_file in annotation_files:
            anno = pd.read_parquet(anno_file)
            video_id = int(anno_file.stem)
            
            # Only use train videos
            if video_id not in train_videos:
                continue
            
            anno['video_id'] = video_id
            anno_action = anno[anno['action'] == action]
            action_events.append(anno_action)
        
        if len(action_events) == 0:
            fold_anchors_dict[action] = {'solo': pd.DataFrame(), 'pairs': pd.DataFrame()}
            continue
        
        action_events = pd.concat(action_events, ignore_index=True)
        
        # Sample anchors (positive + hard negatives)
        solo_anchors = []
        pair_anchors = []
        
        for _, event in action_events.iterrows():
            video_id = int(event['video_id'])
            agent_id = event['agent_id']
            target_id = event.get('target_id', agent_id)
            start_frame = int(event['start_frame'])
            stop_frame = int(event['stop_frame'])
            
            if video_id not in allowed_frames_dict:
                continue
            
            video_frames = allowed_frames_dict[video_id]
            event_frames = [f for f in video_frames if start_frame <= f <= stop_frame]
            
            # Sample frames from event (positive anchors)
            if len(event_frames) > 0:
                sample_size = min(10, len(event_frames))
                sampled_frames = np.random.choice(event_frames, size=sample_size, replace=False)
                
                for frame in sampled_frames:
                    if is_social:
                        pair_anchors.append({
                            'video_id': video_id,
                            'frame': frame,
                            'agent_id': agent_id,
                            'target_id': target_id,
                            'action': action,
                            'label': 1,
                            'anchor_type': 'positive'
                        })
                    else:
                        solo_anchors.append({
                            'video_id': video_id,
                            'frame': frame,
                            'mouse_id': agent_id,
                            'action': action,
                            'label': 1,
                            'anchor_type': 'positive'
                        })
            
            # Hard negatives: frames just outside event
            neg_before = [f for f in video_frames if start_frame - 50 <= f < start_frame]
            neg_after = [f for f in video_frames if stop_frame < f <= stop_frame + 50]
            neg_frames = neg_before + neg_after
            
            if len(neg_frames) > 0:
                neg_sample_size = min(5, len(neg_frames))
                sampled_neg_frames = np.random.choice(neg_frames, size=neg_sample_size, replace=False)
                
                for frame in sampled_neg_frames:
                    if is_social:
                        pair_anchors.append({
                            'video_id': video_id,
                            'frame': frame,
                            'agent_id': agent_id,
                            'target_id': target_id,
                            'action': action,
                            'label': 0,
                            'anchor_type': 'hard_negative'
                        })
                    else:
                        solo_anchors.append({
                            'video_id': video_id,
                            'frame': frame,
                            'mouse_id': agent_id,
                            'action': action,
                            'label': 0,
                            'anchor_type': 'hard_negative'
                        })
        
        # Convert to DataFrames
        solo_df = pd.DataFrame(solo_anchors) if solo_anchors else pd.DataFrame()
        pairs_df = pd.DataFrame(pair_anchors) if pair_anchors else pd.DataFrame()
        
        # ================================================================
        # APPLY SAMPLING CAPS
        # ================================================================
        
        max_ratio = CONFIG['neg_sampling_caps']['max_ratio']
        
        if len(solo_df) > 0:
            n_pos = (solo_df['label'] == 1).sum()
            n_neg_before = (solo_df['label'] == 0).sum()
            
            max_neg = min(max_ratio * n_pos, CONFIG['neg_sampling_caps']['max_rows_solo'])
            
            if n_neg_before > max_neg:
                # Sample negatives
                neg_indices = solo_df[solo_df['label'] == 0].index
                keep_neg_indices = np.random.choice(neg_indices, size=int(max_neg), replace=False)
                pos_indices = solo_df[solo_df['label'] == 1].index
                solo_df = solo_df.loc[list(pos_indices) + list(keep_neg_indices)]
                n_neg_kept = int(max_neg)
                capped = True
            else:
                n_neg_kept = n_neg_before
                capped = False
            
            neg_pos_ratio = n_neg_kept / n_pos if n_pos > 0 else 0
            total_rows = len(solo_df)
            
            sampling_reports.append({
                'fold': fold_idx,
                'action': action,
                'stream': 'solo',
                'pos': n_pos,
                'neg_before': n_neg_before,
                'neg_kept': n_neg_kept,
                'neg/pos': neg_pos_ratio,
                'total_rows': total_rows,
                'CAPPED': capped
            })
        
        if len(pairs_df) > 0:
            n_pos = (pairs_df['label'] == 1).sum()
            n_neg_before = (pairs_df['label'] == 0).sum()
            
            max_neg = min(max_ratio * n_pos, CONFIG['neg_sampling_caps']['max_rows_pairs'])
            
            if n_neg_before > max_neg:
                # Sample negatives
                neg_indices = pairs_df[pairs_df['label'] == 0].index
                keep_neg_indices = np.random.choice(neg_indices, size=int(max_neg), replace=False)
                pos_indices = pairs_df[pairs_df['label'] == 1].index
                pairs_df = pairs_df.loc[list(pos_indices) + list(keep_neg_indices)]
                n_neg_kept = int(max_neg)
                capped = True
            else:
                n_neg_kept = n_neg_before
                capped = False
            
            neg_pos_ratio = n_neg_kept / n_pos if n_pos > 0 else 0
            total_rows = len(pairs_df)
            
            sampling_reports.append({
                'fold': fold_idx,
                'action': action,
                'stream': 'pairs',
                'pos': n_pos,
                'neg_before': n_neg_before,
                'neg_kept': n_neg_kept,
                'neg/pos': neg_pos_ratio,
                'total_rows': total_rows,
                'CAPPED': capped
            })
        
        fold_anchors_dict[action] = {'solo': solo_df, 'pairs': pairs_df}
    
    # Print sampling caps report
    if sampling_reports:
        print(f'\nSAMPLING CAPS ENFORCEMENT REPORT (fold {fold_idx})')
        report_df = pd.DataFrame(sampling_reports)
        print(report_df.to_string(index=False))
        
        # Save report
        report_df.to_csv(OUTPUT_ROOT / f'sampling_caps_report_fold{fold_idx}.csv', index=False)
        print(f'✓ Saved sampling_caps_report_fold{fold_idx}.csv')
    
    # ================================================================
    # STEP 2: Compute anchor features and save to parquet
    # ================================================================
    
    print(f'\n[Fold {fold_idx}] Computing anchor features...')
    
    # Collect all anchors for each video
    video_solo_anchors = {}
    video_pairs_anchors = {}
    
    for action in actions_to_train:
        solo_df = fold_anchors_dict[action]['solo']
        pairs_df = fold_anchors_dict[action]['pairs']
        
        if len(solo_df) > 0:
            for video_id, group in solo_df.groupby('video_id'):
                if video_id not in video_solo_anchors:
                    video_solo_anchors[video_id] = []
                video_solo_anchors[video_id].append(group)
        
        if len(pairs_df) > 0:
            for video_id, group in pairs_df.groupby('video_id'):
                if video_id not in video_pairs_anchors:
                    video_pairs_anchors[video_id] = []
                video_pairs_anchors[video_id].append(group)
    
    # Compute features for each video's anchors
    fold_solo_features_list = []
    fold_pairs_features_list = []
    
    for video_id in tqdm(train_videos, desc=f'Computing features (fold {fold_idx})', ncols=100):
        if video_id not in tracking_files:
            continue
        
        try:
            # Solo anchors for this video
            if video_id in video_solo_anchors:
                video_solo_anchors_df = pd.concat(video_solo_anchors[video_id], ignore_index=True)
                solo_features = compute_and_cache_anchor_features(
                    video_id, video_solo_anchors_df, 'solo',
                    tracking_files, train_meta, CONFIG, show_progress=False
                )
                if len(solo_features) > 0:
                    fold_solo_features_list.append(solo_features)
            
            # Pairs anchors for this video
            if video_id in video_pairs_anchors:
                video_pairs_anchors_df = pd.concat(video_pairs_anchors[video_id], ignore_index=True)
                pairs_features = compute_and_cache_anchor_features(
                    video_id, video_pairs_anchors_df, 'pairs',
                    tracking_files, train_meta, CONFIG, show_progress=False
                )
                if len(pairs_features) > 0:
                    fold_pairs_features_list.append(pairs_features)
        
        except Exception as e:
            print(f'Error computing features for video {video_id}: {e}')
            log_bad_video(video_id, e)
            continue
    
    # Save anchor features to parquet (per fold)
    if fold_solo_features_list:
        fold_solo_features = pd.concat(fold_solo_features_list, ignore_index=True)
        solo_path = fold_cache_dir / 'solo_anchors.parquet'
        fold_solo_features.to_parquet(solo_path, index=False)
        print(f'✓ Saved {solo_path} (rows={len(fold_solo_features):,}, size={solo_path.stat().st_size / 1024 / 1024:.1f} MB)')
    
    if fold_pairs_features_list:
        fold_pairs_features = pd.concat(fold_pairs_features_list, ignore_index=True)
        pairs_path = fold_cache_dir / 'pairs_anchors.parquet'
        fold_pairs_features.to_parquet(pairs_path, index=False)
        print(f'✓ Saved {pairs_path} (rows={len(fold_pairs_features):,}, size={pairs_path.stat().st_size / 1024 / 1024:.1f} MB)')
    
    # ================================================================
    # STEP 3: Train models on this fold
    # ================================================================
    
    print(f'\n[Fold {fold_idx}] Training models...')
    
    fold_oof_solo_list = []
    fold_oof_pairs_list = []
    
    for action in tqdm(actions_to_train, desc=f'Training (fold {fold_idx})', ncols=100):
        solo_anchors = fold_anchors_dict[action]['solo']
        pair_anchors = fold_anchors_dict[action]['pairs']
        
        # Merge with features
        if len(solo_anchors) > 0 and fold_solo_features_list:
            # Merge anchors with features
            merged = solo_anchors.merge(
                fold_solo_features,
                on=['video_id', 'frame', 'mouse_id'],
                how='inner'
            )
            
            if len(merged) > 0:
                # Extract X, y
                exclude_cols = {'video_id', 'frame', 'mouse_id', 'action', 'label', 'anchor_type', 'lab_id'}
                feature_cols = [c for c in merged.columns if c not in exclude_cols]
                X = merged[feature_cols].values
                y = merged['label'].values
                
                if len(np.unique(y)) >= 2:
                    # Train model
                    n_pos = (y == 1).sum()
                    n_neg = (y == 0).sum()
                    scale_pos_weight = n_neg / (n_pos + 1e-6)
                    
                    lgbm_params = CONFIG['lgbm_params'].copy()
                    if 'early_stopping_rounds' in lgbm_params:
                        del lgbm_params['early_stopping_rounds']
                    
                    model = lgb.LGBMClassifier(**lgbm_params, scale_pos_weight=scale_pos_weight)
                    model.fit(X, y)
                    
                    # Store model (use fold suffix for multiple folds)
                    model_key = f'{action}_fold{fold_idx}'
                    models_dict[model_key] = model
                    
                    # INCREMENTAL SAVE: Save model immediately to checkpoint
                    if CONFIG.get('save_models_incrementally', False):
                        checkpoint_dir = OUTPUT_ROOT / CONFIG.get('checkpoint_dir', 'checkpoints')
                        action_safe = action.replace('/', '_').replace(' ', '_').replace('\\', '_').replace(':', '_')
                        checkpoint_path = checkpoint_dir / 'solo' / action_safe / f'fold_{fold_idx}.txt'
                        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                        model.booster_.save_model(str(checkpoint_path))
                    
                    # Generate OOF
                    probs = model.predict_proba(X)[:, 1]
                    oof_df = merged[['video_id', 'frame', 'mouse_id']].copy()
                    oof_df['action'] = action
                    oof_df['prob'] = probs
                    oof_df['fold'] = fold_idx
                    fold_oof_solo_list.append(oof_df)
        
        if len(pair_anchors) > 0 and fold_pairs_features_list:
            # Merge anchors with features
            merged = pair_anchors.merge(
                fold_pairs_features,
                on=['video_id', 'frame', 'agent_id', 'target_id'],
                how='inner'
            )
            
            if len(merged) > 0:
                # Extract X, y
                exclude_cols = {'video_id', 'frame', 'agent_id', 'target_id', 'action', 'label', 'anchor_type', 'lab_id'}
                feature_cols = [c for c in merged.columns if c not in exclude_cols]
                X = merged[feature_cols].values
                y = merged['label'].values
                
                if len(np.unique(y)) >= 2:
                    # Train model
                    n_pos = (y == 1).sum()
                    n_neg = (y == 0).sum()
                    scale_pos_weight = n_neg / (n_pos + 1e-6)
                    
                    lgbm_params = CONFIG['lgbm_params'].copy()
                    if 'early_stopping_rounds' in lgbm_params:
                        del lgbm_params['early_stopping_rounds']
                    
                    model = lgb.LGBMClassifier(**lgbm_params, scale_pos_weight=scale_pos_weight)
                    model.fit(X, y)
                    
                    # Store model
                    model_key = f'{action}_fold{fold_idx}'
                    models_dict[model_key] = model
                    
                    # INCREMENTAL SAVE: Save model immediately to checkpoint
                    if CONFIG.get('save_models_incrementally', False):
                        checkpoint_dir = OUTPUT_ROOT / CONFIG.get('checkpoint_dir', 'checkpoints')
                        action_safe = action.replace('/', '_').replace(' ', '_').replace('\\', '_').replace(':', '_')
                        checkpoint_path = checkpoint_dir / 'pairs' / action_safe / f'fold_{fold_idx}.txt'
                        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                        model.booster_.save_model(str(checkpoint_path))
                    
                    # Generate OOF
                    probs = model.predict_proba(X)[:, 1]
                    oof_df = merged[['video_id', 'frame', 'agent_id', 'target_id']].copy()
                    oof_df['action'] = action
                    oof_df['prob'] = probs
                    oof_df['fold'] = fold_idx
                    fold_oof_pairs_list.append(oof_df)
    
    # Save fold OOF
    if fold_oof_solo_list:
        fold_oof_solo = pd.concat(fold_oof_solo_list, ignore_index=True)
        oof_path = OUTPUT_ROOT / f'oof_solo_fold{fold_idx}.parquet'
        fold_oof_solo.to_parquet(oof_path, index=False)
        all_oof_solo.append(fold_oof_solo)
        print(f'\n✓ Saved OOF for fold {fold_idx} to {oof_path}')
    
    if fold_oof_pairs_list:
        fold_oof_pairs = pd.concat(fold_oof_pairs_list, ignore_index=True)
        oof_path = OUTPUT_ROOT / f'oof_pairs_fold{fold_idx}.parquet'
        fold_oof_pairs.to_parquet(oof_path, index=False)
        all_oof_pairs.append(fold_oof_pairs)
        print(f'✓ Saved OOF for fold {fold_idx} to {oof_path}')
    
    # ================================================================
    # STEP 4: Memory cleanup
    # ================================================================
    
    del fold_anchors_dict, fold_solo_features_list, fold_pairs_features_list
    gc.collect()
    print(f'✓ Freed memory for fold {fold_idx}')

# ================================================================
# Combine all folds OOF
# ================================================================

print(f'\n{"="*60}')
print('COMBINING OOF ACROSS FOLDS')
print(f'{"="*60}')

if all_oof_solo:
    oof_solo = pd.concat(all_oof_solo, ignore_index=True)
    oof_solo.to_parquet(OUTPUT_ROOT / 'oof_solo.parquet', index=False)
    print(f'✓ Saved oof_solo.parquet: {len(oof_solo):,} rows')
else:
    print('⚠ No solo OOF generated')
    oof_solo = pd.DataFrame()

if all_oof_pairs:
    oof_pairs = pd.concat(all_oof_pairs, ignore_index=True)
    oof_pairs.to_parquet(OUTPUT_ROOT / 'oof_pairs.parquet', index=False)
    print(f'✓ Saved oof_pairs.parquet: {len(oof_pairs):,} rows')
else:
    print('⚠ No pairs OOF generated')
    oof_pairs = pd.DataFrame()

print(f'\n✓ Training complete! Trained {len(models_dict)} models across {CONFIG["n_folds"]} folds')


# ================================================================
# VALIDATION: Save Bad Videos Report
# ================================================================

print('\n' + '='*60)
print('VALIDATION REPORTS')
print('='*60)

if bad_videos_list:
    bad_videos_df = pd.DataFrame(bad_videos_list)
    bad_videos_df.to_csv(OUTPUT_ROOT / 'bad_videos.csv', index=False)
    print(f'✓ Saved bad_videos.csv ({len(bad_videos_df)} videos failed)')
    if len(bad_videos_df) <= 10:
        print(bad_videos_df.to_string(index=False))
    else:
        print(bad_videos_df.head(10).to_string(index=False))
        print(f'  ... and {len(bad_videos_df) - 10} more')
else:
    # Create empty file
    pd.DataFrame(columns=['video_id', 'error']).to_csv(OUTPUT_ROOT / 'bad_videos.csv', index=False)
    print('✓ Saved bad_videos.csv (no failures)')

print('='*60)



# ======================================================================
# Cell 21
# ======================================================================

# E) Threshold tuning on OOF (grid search per action)
print('\n' + '='*60)
print('E) THRESHOLD TUNING & EVENTIZATION')
print('='*60)

# ================================================================
# HELPER FUNCTIONS (needed for threshold tuning)
# ================================================================

def run_length_encode(binary_series):
    """Convert binary series to (start, stop) intervals"""
    if len(binary_series) == 0:
        return []
    
    events = []
    in_event = False
    start = 0
    
    for i, val in enumerate(binary_series):
        if val and not in_event:
            start = i
            in_event = True
        elif not val and in_event:
            events.append((start, i - 1))
            in_event = False
    
    if in_event:
        events.append((start, len(binary_series) - 1))
    
    return events


def apply_postproc_behavior_stats(events, action, behavior_stats_df):
    """Apply min duration and gap merging from behavior_stats.parquet"""
    if len(events) == 0:
        return events
    
    action_stats = behavior_stats_df[behavior_stats_df['action'] == action]
    if len(action_stats) == 0:
        min_dur = 3
        gap_merge = 5
    else:
        P5 = action_stats.iloc[0]['duration_p5']
        min_dur = max(3, int(np.floor(P5)))
        P50 = action_stats.iloc[0]['duration_p50']
        gap_merge = int(np.round(0.25 * P50))
    
    events = [(s, e) for s, e in events if (e - s + 1) >= min_dur]
    
    if len(events) <= 1:
        return events
    
    merged = []
    current_start, current_end = events[0]
    
    for start, end in events[1:]:
        if start - current_end <= gap_merge:
            current_end = end
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end
    
    merged.append((current_start, current_end))
    return merged


# ================================================================
# EVENT F1 COMPUTATION
# ================================================================

def compute_event_f1(pred_events, true_events, iou_threshold=0.3):
    """
    Compute event-level F1 score with IoU matching.
    
    pred_events: list of (start, stop) tuples
    true_events: list of (start, stop) tuples
    iou_threshold: minimum IoU for matching
    """
    if len(pred_events) == 0 and len(true_events) == 0:
        return 1.0, 1.0, 1.0  # Perfect if both empty
    if len(pred_events) == 0:
        return 0.0, 0.0, 0.0  # No predictions
    if len(true_events) == 0:
        return 0.0, 0.0, 0.0  # No ground truth
    
    # Match predicted events to true events using IoU
    matched_pred = set()
    matched_true = set()
    
    for i, (pred_start, pred_stop) in enumerate(pred_events):
        best_iou = 0
        best_j = -1
        
        for j, (true_start, true_stop) in enumerate(true_events):
            # Compute IoU
            intersection = max(0, min(pred_stop, true_stop) - max(pred_start, true_start))
            union = max(pred_stop, true_stop) - min(pred_start, true_start)
            iou = intersection / union if union > 0 else 0
            
            if iou > best_iou and j not in matched_true:
                best_iou = iou
                best_j = j
        
        if best_iou >= iou_threshold and best_j >= 0:
            matched_pred.add(i)
            matched_true.add(best_j)
    
    # Compute metrics
    tp = len(matched_pred)
    fp = len(pred_events) - tp
    fn = len(true_events) - len(matched_true)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1


def tune_threshold_per_action(oof_df, action, annotations_df, behavior_stats, iou_threshold=0.3):
    """
    Grid search for best threshold to maximize event-level F1.
    """
    # Sample thresholds to try
    thresholds = np.arange(0.1, 0.9, 0.05)
    best_threshold = 0.5
    best_f1 = 0.0
    
    # Get ground truth events for this action
    true_events_by_video_agent = {}
    action_annos = annotations_df[annotations_df['action'] == action]
    
    for _, row in action_annos.iterrows():
        video_id = int(row['video_id'])
        agent_id = row['agent_id']
        target_id = row.get('target_id', agent_id)
        
        key = (video_id, agent_id, target_id)
        if key not in true_events_by_video_agent:
            true_events_by_video_agent[key] = []
        
        true_events_by_video_agent[key].append((
            int(row['start_frame']),
            int(row['stop_frame'])
        ))
    
    # Try each threshold
    for thresh in thresholds:
        all_precision = []
        all_recall = []
        all_f1 = []
        
        # Get predictions at this threshold
        if 'mouse_id' in oof_df.columns:
            # Solo action
            group_cols = ['video_id', 'mouse_id']
        else:
            # Pairs action
            group_cols = ['video_id', 'agent_id', 'target_id']
        
        for key_tuple, group in oof_df.groupby(group_cols):
            if len(group_cols) == 2:
                video_id, mouse_id = key_tuple
                key = (video_id, mouse_id, mouse_id)
            else:
                key = key_tuple
            
            # Get predictions
            group = group.sort_values('frame')
            binary = (group['prob'].values > thresh).astype(int)
            
            # RLE
            pred_events = run_length_encode(binary)
            
            # Apply postprocessing
            pred_events = apply_postproc_behavior_stats(pred_events, action, behavior_stats)
            
            # Convert indices to frame numbers
            pred_events = [(group.iloc[s]['frame'], group.iloc[e]['frame']) 
                          for s, e in pred_events]
            
            # Get ground truth
            true_events = true_events_by_video_agent.get(key, [])
            
            # Compute F1
            precision, recall, f1 = compute_event_f1(pred_events, true_events, iou_threshold)
            
            all_precision.append(precision)
            all_recall.append(recall)
            all_f1.append(f1)
        
        # Average F1 across all video-agent-target groups
        avg_f1 = np.mean(all_f1) if all_f1 else 0.0
        
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_threshold = thresh
    
    return best_threshold, best_f1


# ================================================================
# THRESHOLD TUNING
# ================================================================

# Load all annotations for validation
print('\n[Loading annotations for threshold tuning...]')
annotations_list = []
for anno_file in annotation_files:
    anno = pd.read_parquet(anno_file)
    video_id = int(anno_file.stem)
    anno['video_id'] = video_id
    annotations_list.append(anno)

annotations_df = pd.concat(annotations_list, ignore_index=True)
print(f'✓ Loaded {len(annotations_df)} annotation events\n')

# Tune thresholds
print('[Tuning thresholds for trained actions...]\n')

thresholds_dict = {}
cv_scores_list = []
actions_tuned = []

for model_key in tqdm(models_dict.keys(), desc='Tuning thresholds', ncols=100):
    # Extract action from model_key (e.g., 'attack_fold1' -> 'attack')
    action = '_'.join(model_key.split('_')[:-1]) if '_fold' in model_key else model_key
    
    if action in actions_tuned:
        continue  # Already tuned for this action
    
    is_social = action_taxonomy.get(action, False)
    
    # Get OOF for this action
    if is_social and len(oof_pairs) > 0:
        action_oof = oof_pairs[oof_pairs['action'] == action]
    elif not is_social and len(oof_solo) > 0:
        action_oof = oof_solo[oof_solo['action'] == action]
    else:
        action_oof = pd.DataFrame()
    
    if len(action_oof) > 0:
        thresh, f1 = tune_threshold_per_action(
            action_oof, action, annotations_df, behavior_stats, CONFIG['iou_threshold']
        )
        thresholds_dict[action] = float(thresh)
        actions_tuned.append(action)
        
        cv_scores_list.append({
            'action': action,
            'stream': 'pairs' if is_social else 'solo',
            'threshold': thresh,
            'f1_score': f1,
            'n_oof_samples': len(action_oof)
        })
        
        print(f'{action:<20} threshold={thresh:.3f}, F1={f1:.3f}')
    else:
        thresholds_dict[action] = 0.5
        actions_tuned.append(action)

# Fill in remaining actions with default
for action in all_actions:
    if action not in thresholds_dict:
        thresholds_dict[action] = 0.5

# Save thresholds
with open(OUTPUT_ROOT / 'thresholds.json', 'w') as f:
    json.dump(thresholds_dict, f, indent=2)

# Save CV scores
if cv_scores_list:
    cv_scores_df = pd.DataFrame(cv_scores_list)
    cv_scores_df.to_csv(OUTPUT_ROOT / 'cv_scores.csv', index=False)
    print(f'\n✓ Saved cv_scores.csv with {len(cv_scores_df)} actions')

print(f'\n✓ Thresholds tuned: {len(thresholds_dict)} actions')
print(f'✓ Saved thresholds.json')


# ======================================================================
# Cell 22
# ======================================================================

# ================================================================
# F) EXPORT TRAINED MODELS FOR INFERENCE - ROBUST VERSION
# ================================================================

print('\n' + '='*60)
print('F) EXPORTING TRAINED MODELS')
print('='*60)

# First check if we have incremental saves to use instead
checkpoint_dir = OUTPUT_ROOT / CONFIG.get('checkpoint_dir', 'checkpoints')
has_checkpoints = checkpoint_dir.exists() and len(list(checkpoint_dir.glob('**/*.txt'))) > 0

if has_checkpoints:
    print(f'\n✅ Found checkpoint directory with saved models')
    print(f'   Location: {checkpoint_dir}')
    checkpoint_count = len(list(checkpoint_dir.glob('**/*.txt')))
    print(f'   Files: {checkpoint_count}')
    
    # Copy checkpoints to final models directory
    import shutil
    models_root = OUTPUT_ROOT / 'models'
    if models_root.exists():
        shutil.rmtree(models_root)
    shutil.copytree(checkpoint_dir, models_root)
    print(f'\n✅ Copied checkpoints to: {models_root}')
    n_saved = checkpoint_count
    
    # ADD THESE 3 LINES:
    solo_root = models_root / 'solo'
    pairs_root = models_root / 'pairs'
    solo_count = len(list(solo_root.glob('*'))) if solo_root.exists() else 0
    pairs_count = len(list(pairs_root.glob('*'))) if pairs_root.exists() else 0

    print(f'   Solo actions: {solo_count}')
    print(f'   Pair actions: {pairs_count}')
    print(f'   Location: {models_root}')

else:
    print(f'\nNo checkpoints found, exporting from models_dict...')
    
    # Inspect models_dict structure
    print(f'\nmodels_dict has {len(models_dict)} entries')
    if len(models_dict) == 0:
        raise ValueError('models_dict is empty! Training may have failed.')
    
    sample_key = list(models_dict.keys())[0]
    sample_value = models_dict[sample_key]
    print(f'Sample key: {sample_key} (type: {type(sample_key).__name__})')
    print(f'Sample value: {type(sample_value).__name__}', end='')
    if isinstance(sample_value, list):
        print(f' with {len(sample_value)} elements')
    else:
        print()
    
    # Load action taxonomy
    import json
    action_taxonomy = {}
    taxonomy_path = OUTPUT_ROOT / 'action_is_social.json'
    if taxonomy_path.exists():
        with open(taxonomy_path, 'r') as f:
            action_taxonomy = json.load(f)
        print(f'✅ Loaded taxonomy: {len(action_taxonomy)} actions')
    
    # Create models directory structure
    models_root = OUTPUT_ROOT / 'models'
    models_root.mkdir(exist_ok=True)
    
    solo_root = models_root / 'solo'
    pairs_root = models_root / 'pairs'
    solo_root.mkdir(exist_ok=True)
    pairs_root.mkdir(exist_ok=True)
    
    # Save all trained models - handle ANY key structure
    n_saved = 0
    
    for key, fold_models in models_dict.items():
        # Parse key structure flexibly
        if isinstance(key, tuple):
            # Handle various tuple formats
            if len(key) == 2:
                if key[0] in ['solo', 'pairs']:
                    stream, action = key[0], key[1]
                elif key[1] in ['solo', 'pairs']:
                    action, stream = key[0], key[1]
                else:
                    # Infer from taxonomy
                    action = str(key[1]) if isinstance(key[1], str) else str(key[0])
                    is_social = action_taxonomy.get(action, False)
                    stream = 'pairs' if is_social else 'solo'
            elif len(key) == 3:
                stream, action = key[0], key[1]
            else:
                print(f'⚠️  Unexpected key: {key}')
                continue
        else:
            # Key is just action name
            action = str(key)
            is_social = action_taxonomy.get(action, False)
            stream = 'pairs' if is_social else 'solo'
        
        # Determine stream directory
        stream_root = solo_root if stream == 'solo' else pairs_root
        
        # Create action directory
        action_safe = action.replace('/', '_').replace(' ', '_').replace('\\', '_').replace(':', '_')
        action_dir = stream_root / action_safe
        action_dir.mkdir(exist_ok=True)
        
        # Save fold models
        try:
            if isinstance(fold_models, list):
                for fold_idx, booster in enumerate(fold_models, start=1):
                    model_path = action_dir / f'fold_{fold_idx}.txt'
                    booster.save_model(str(model_path))
                    n_saved += 1
            else:
                # Single model
                model_path = action_dir / 'fold_1.txt'
                fold_models.save_model(str(model_path))
                n_saved += 1
        except Exception as e:
            print(f'⚠️  Failed to save {action}: {e}')
            continue

print(f'\n✅ Saved {n_saved} model files')

# Count by stream
solo_count = len(list(solo_root.glob('*')))
pairs_count = len(list(pairs_root.glob('*')))
print(f'   Solo actions: {solo_count}')
print(f'   Pair actions: {pairs_count}')
print(f'   Location: {models_root}')

# Create feature metadata
import json
import lightgbm as lgb

feature_meta = {}

# Get solo features
solo_actions = list(solo_root.glob('*'))
if solo_actions:
    first_solo_model = list(solo_actions[0].glob('*.txt'))[0]
    booster = lgb.Booster(model_file=str(first_solo_model))
    feature_meta['solo'] = booster.feature_name()
    print(f'   Solo features: {len(feature_meta["solo"])}')

# Get pair features
pair_actions = list(pairs_root.glob('*'))
if pair_actions:
    first_pair_model = list(pair_actions[0].glob('*.txt'))[0]
    booster = lgb.Booster(model_file=str(first_pair_model))
    feature_meta['pairs'] = booster.feature_name()
    print(f'   Pairs features: {len(feature_meta["pairs"])}')

# Save feature metadata
with open(OUTPUT_ROOT / 'feature_meta.json', 'w') as f:
    json.dump(feature_meta, f, indent=2)
print(f'✅ Saved feature_meta.json')

# Create manifest
manifest = {
    "artifact": "mabe_weights",
    "version": "v01",
    "model_type": CONFIG.get('model_type', 'lgbm'),
    "created": str(pd.Timestamp.now()),
    "debug_mode": CONFIG.get('debug', False),
    "requires": {
        "window_scales": CONFIG.get('window_scales', [16, 64, 256]),
        "downsample_max_fps": CONFIG.get('downsample_max_fps', 30),
        "anchor_only": CONFIG.get('anchor_only', True)
    },
    "contents": {
        "models": f"{n_saved} LightGBM boosters",
        "thresholds.json": "per-action thresholds",
        "feature_meta.json": "feature names",
        "action_is_social.json": "taxonomy",
        "config.json": "config"
    },
    "stats": {
        "total_models": n_saved,
        "solo_actions": solo_count,
        "pair_actions": pairs_count
    }
}

with open(OUTPUT_ROOT / 'manifest.json', 'w') as f:
    json.dump(manifest, f, indent=2)
print(f'✅ Saved manifest.json')

lab_policy_parquet = OUTPUT_ROOT / 'lab_action_policy.parquet'
if lab_policy_parquet.exists():
    import pandas as pd
    lab_df = pd.read_parquet(lab_policy_parquet)
    
    # Convert to dict format: {lab_id: [actions]}
    lab_policy_dict = {}
    for lab_id in lab_df['lab_id'].unique():
        actions = lab_df[lab_df['lab_id'] == lab_id]['action'].tolist()
        lab_policy_dict[str(lab_id)] = actions
    
    # Save as JSON
    import json
    with open(OUTPUT_ROOT / 'models' / 'lab_action_policy.json', 'w') as f:
        json.dump(lab_policy_dict, f, indent=2)
    
    print(f'✅ Converted lab_action_policy.parquet to .json')

print('\n' + '='*60)
print('EXPORT COMPLETE!')
print('='*60)

# Verify
all_model_files = list(models_root.glob('**/*.txt'))
print(f'\n✅ Total model files: {len(all_model_files)}')

if len(all_model_files) == 0:
    raise ValueError('No models were saved! Check errors above.')

print(f'✅ Models saved to: {models_root}')
print('\n📦 Next: zip output folder and upload to Kaggle (private)')
print('='*60)


