# MABe Training Deployment Guide

## Overview

This guide explains how to deploy the **fixed training script** that preserves descriptive feature names (no more `Column_0`, `Column_1`, etc.).

## Files Created

1. **`nb_v01_feat_baseline_PRODUCTION.py`** - Fixed training script
   - ✅ Removed `.values` bug - keeps pandas column names
   - ✅ Full production settings: debug=False, n_folds=5, all actions, all videos
   - ✅ Outputs to standard location (not debug_train_output)

2. **`run_training_full.sh`** - SLURM deployment script
   - SBATCH job configuration for cluster
   - 48 hours runtime limit
   - 256GB RAM, 16 CPUs
   - Automatic logging and output verification

3. **`nb_v01_feat_baseline_FINAL.py`** - Debug version (for testing)
   - Same fix, but with debug=True settings
   - Use for testing before full run

---

## Quick Start

### Option 1: Submit to SLURM Cluster (Recommended)

```bash
cd /home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge

# Submit job
sbatch run_training_full.sh

# Check job status
squeue -u $USER

# Monitor log (replace JOBID with actual job ID)
tail -f logs/mabe_training_JOBID.out
```

### Option 2: Run Directly (Interactive)

```bash
cd /home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge

# Activate environment
conda activate Research

# Run training (will take 10-16 hours)
python nb_v01_feat_baseline_PRODUCTION.py 2>&1 | tee training_run.log
```

---

## Expected Runtime

- **Full training**: 10-16 hours (depending on system)
- **Per fold**: ~2-3 hours
- **Total models**: 185 (37 actions × 5 folds)

---

## Expected Outputs

After successful completion, you should see:

```
/home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge/
├── models/                          ← 185 trained models
│   ├── solo/
│   │   ├── rear/
│   │   │   ├── fold_0.txt
│   │   │   ├── fold_1.txt
│   │   │   ├── fold_2.txt
│   │   │   ├── fold_3.txt
│   │   │   └── fold_4.txt
│   │   └── ...
│   └── pairs/
│       ├── attack/
│       │   ├── fold_0.txt
│       │   └── ...
│       └── ...
├── feature_meta.json                ← Feature names (WITH DESCRIPTIVE NAMES!)
├── cv_scores.csv                    ← Per-action CV F1 scores
├── thresholds.json                  ← Optimal thresholds per action
├── oof_solo.parquet                 ← Out-of-fold predictions (solo)
├── oof_pairs.parquet                ← Out-of-fold predictions (pairs)
├── config.json                      ← Training configuration
├── manifest.json                    ← Model metadata
├── action_is_social.json           ← Action taxonomy
└── device_validation.json          ← Device check results
```

---

## Verification Steps

### 1. Check Feature Names (CRITICAL!)

```bash
# Should show descriptive names like "d_bl", "speed_px_f__mean__w16"
# NOT "Column_0", "Column_1", etc.
cat feature_meta.json
```

**Expected output:**
```json
{
  "solo": [
    "pos_x_n",
    "pos_y_n",
    "speed_px_f",
    "speed_px_f__mean__w16",
    ...
  ],
  "pairs": [
    "d_bl",
    "d_cm",
    "approach_speed",
    ...
  ]
}
```

### 2. Check CV Scores

```bash
# Should show F1 scores for all 37 actions
head -20 cv_scores.csv
```

### 3. Check Model Count

```bash
# Should output: 185
find models -name "*.txt" | wc -l
```

### 4. Test Model Loading

```bash
python -c "
import lightgbm as lgb
booster = lgb.Booster(model_file='models/pairs/attack/fold_0.txt')
print('Feature names:', booster.feature_name()[:5])
"
```

Should show: `['d_bl', 'd_cm', 'approach_speed', ...]`

---

## What Changed from Original?

### Before (Original - BROKEN):
```python
X = merged[feature_cols].values  # ❌ Strips pandas column names
y = merged['label'].values
# Result: Models learn with generic names Column_0, Column_1, ...
```

### After (Fixed - WORKING):
```python
X = merged[feature_cols]  # ✅ Keeps pandas DataFrame with column names
y = merged['label']
# Result: Models learn with descriptive names d_bl, speed_px_f, ...
```

---

## Troubleshooting

### Job Fails with "Out of Memory"

Increase memory in `run_training_full.sh`:
```bash
#SBATCH --mem=384G  # Increase from 256G
```

### Job Times Out After 48 Hours

This is unusual - check if debug mode is accidentally enabled:
```bash
grep "'debug':" nb_v01_feat_baseline_PRODUCTION.py
# Should show: 'debug': False
```

### Feature Names Still Show "Column_X"

Check if you're looking at OLD artifacts:
```bash
# NEW (from fixed training):
cat feature_meta.json

# OLD (original with .values bug):
cat feature_meta_old.json  # backup of original
```

---

## After Training: Update Inference Scripts

Once training completes with descriptive feature names, you need to **update your inference scripts**:

### Current Inference (with workaround):
```python
def align_features(df, feat_cols):
    # Rename pos_x_n → Column_0, etc. (WORKAROUND for old models)
    rename_map = {old: f'Column_{i}' for i, old in enumerate(computed_features)}
    df = df.rename(columns=rename_map)
    ...
```

### New Inference (clean):
```python
def align_features(df, feat_cols):
    # Just ensure all expected columns exist
    for col in feat_cols:
        if col not in df.columns:
            df[col] = 0.0
    return df[feat_cols].copy()
```

The models now expect descriptive names directly - no renaming needed!

---

## Resource Requirements

- **Disk space**: ~10GB (models + cached features)
- **RAM**: 256GB recommended (128GB minimum)
- **CPU**: 16 cores recommended (faster training per fold)
- **GPU**: Not required (LightGBM CPU training is fine)
- **Time**: 10-16 hours for full 5-fold CV

---

## Monitoring Progress

### Check Log File
```bash
tail -f logs/mabe_training_JOBID.out
```

### Check What Fold/Action Currently Training
```bash
tail -50 logs/mabe_training_JOBID.out | grep -E "fold|action|Training"
```

### Check Memory Usage
```bash
sstat -j JOBID --format=JobID,MaxRSS,MaxVMSize
```

---

## Comparison: Debug vs Production

| Setting | Debug (Testing) | Production (Full) |
|---------|----------------|-------------------|
| `debug` | True | False |
| `n_folds` | 2 | 5 |
| `debug_n_videos` | 2 | All (~8,789) |
| `debug_n_actions` | 5 | All (37) |
| `OUTPUT_ROOT` | `debug_train_output/` | Current directory |
| Runtime | ~2 minutes | 10-16 hours |
| Models | 3 | 185 |

---

## FAQ

**Q: Can I run this on Kaggle?**
A: Yes, but you'll need to adapt it:
- Remove SBATCH directives
- Kaggle has 12-hour notebook timeout
- May need to split into multiple notebooks (per fold)

**Q: Will this improve my Kaggle score?**
A: No - the FIX is just technical cleanliness. Your CV scores and predictions will be the same. The benefit is:
- Cleaner code (no workaround needed)
- Easier debugging (descriptive names)
- More maintainable pipeline

**Q: Can I use these models with the old inference scripts?**
A: No - the old inference scripts rename features to `Column_X`, but these new models expect descriptive names. You need to update inference scripts (remove the renaming logic).

**Q: What if I want to keep the old models?**
A: Backup before running:
```bash
mv models models_old
mv feature_meta.json feature_meta_old.json
# Then run new training
```

---

## Contact

If you encounter issues, check:
1. Log files in `logs/mabe_training_*.err`
2. Disk space: `df -h`
3. Memory limits: `ulimit -a`
4. Conda environment: `conda list | grep lightgbm`

---

*Created: 2025-11-04*
*Training script: nb_v01_feat_baseline_PRODUCTION.py*
*Deployment script: run_training_full.sh*
