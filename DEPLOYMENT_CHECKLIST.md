# Deployment Checklist - Feature Name Fix

Use this checklist when deploying the fixed training pipeline.

---

## Pre-Deployment Checks

### ☐ 1. Verify Environment
```bash
conda activate Research
python --version  # Should be 3.12.x
conda list | grep lightgbm  # Should show 4.6.0
```

### ☐ 2. Check Disk Space
```bash
df -h /home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge
# Need: ~10GB free for models and cached features
```

### ☐ 3. Backup Existing Artifacts (if any)
```bash
cd /home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge

# Backup old models
if [ -d "models" ]; then
    mv models models_old_$(date +%Y%m%d)
    mv feature_meta.json feature_meta_old_$(date +%Y%m%d).json
    mv thresholds.json thresholds_old_$(date +%Y%m%d).json
    echo "✓ Backed up old artifacts"
fi
```

### ☐ 4. Create Logs Directory
```bash
mkdir -p logs
```

### ☐ 5. Verify Scripts Exist
```bash
ls -lh nb_v01_feat_baseline_PRODUCTION.py  # Should be ~97KB
ls -lh run_training_full.sh                 # Should be ~4.2KB, executable
```

---

## Deployment

### ☐ 6. Submit Training Job
```bash
cd /home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge
sbatch run_training_full.sh
```

**Expected output**:
```
Submitted batch job XXXXXXX
```

### ☐ 7. Note Job ID
```
Job ID: ___________ (fill in)
```

### ☐ 8. Monitor Job Status
```bash
# Check if job is running:
squeue -u $USER

# Check log in real-time:
tail -f logs/mabe_training_XXXXXXX.out  # Replace with actual job ID
```

---

## During Training (Optional Monitoring)

### ☐ 9. Check Progress Periodically
```bash
# See current fold/action:
tail -50 logs/mabe_training_XXXXXXX.out | grep -E "fold|action|Training"

# Check memory usage:
sstat -j XXXXXXX --format=JobID,MaxRSS,MaxVMSize
```

### ☐ 10. Estimated Checkpoints
- [ ] Hour 0-2: Fold 0 (solo + pairs)
- [ ] Hour 2-5: Fold 1
- [ ] Hour 5-8: Fold 2
- [ ] Hour 8-11: Fold 3
- [ ] Hour 11-14: Fold 4
- [ ] Hour 14-16: Threshold tuning + export

---

## Post-Training Verification

### ☐ 11. Check Job Completion
```bash
# Job should show as COMPLETED:
sacct -j XXXXXXX --format=JobID,State,ExitCode

# Exit code should be 0:
# State: COMPLETED
# ExitCode: 0:0
```

### ☐ 12. Verify feature_meta.json
```bash
cat feature_meta.json | head -20
```

**✅ PASS if shows**: `"d_bl"`, `"d_cm"`, `"approach_speed"`, etc.
**❌ FAIL if shows**: `"Column_0"`, `"Column_1"`, `"Column_2"`, etc.

### ☐ 13. Check Model Count
```bash
find models -name "*.txt" | wc -l
```

**Expected**: 185 models (37 actions × 5 folds)

### ☐ 14. Verify Model Files Structure
```bash
# Should show directory tree:
tree -L 3 models | head -30
```

**Expected structure**:
```
models/
├── solo/
│   ├── rear/
│   │   ├── fold_0.txt
│   │   ├── fold_1.txt
│   │   ├── fold_2.txt
│   │   ├── fold_3.txt
│   │   └── fold_4.txt
│   └── ...
└── pairs/
    ├── attack/
    │   ├── fold_0.txt
    │   └── ...
    └── ...
```

### ☐ 15. Check CV Scores
```bash
head -20 cv_scores.csv
```

**Should show**: 37 actions with F1 scores

### ☐ 16. Verify Other Artifacts
```bash
ls -lh *.json *.csv *.parquet
```

**Expected files**:
- ✓ `feature_meta.json`
- ✓ `cv_scores.csv`
- ✓ `thresholds.json`
- ✓ `config.json`
- ✓ `manifest.json`
- ✓ `action_is_social.json`
- ✓ `oof_solo.parquet`
- ✓ `oof_pairs.parquet`

### ☐ 17. Test Model Loading
```bash
python test_debug_inference.py
```

**Expected output**: ✓ PERFECT MATCH! Models accept descriptive names.

---

## Update Inference Scripts

### ☐ 18. Backup Current Inference Scripts
```bash
cp mabe_inference_v2_optimized.py mabe_inference_v2_optimized_old.py
cp mabe_inference_v2_best3folds.py mabe_inference_v2_best3folds_old.py
cp mabe_inference_v2_parallel.py mabe_inference_v2_parallel_old.py
```

### ☐ 19. Update align_features() Function

**In all 3 inference scripts**, change `align_features()`:

**OLD** (lines ~698-717):
```python
def align_features(df, feat_cols):
    # WORKAROUND: Rename to Column_0, Column_1, etc.
    exclude_cols = {'video_id', 'frame', 'mouse_id', ...}
    computed_features = [c for c in df.columns if c not in exclude_cols]

    rename_map = {old: f'Column_{i}' for i, old in enumerate(computed_features)}
    df = df.rename(columns=rename_map)  # ← REMOVE THIS BLOCK

    for col in feat_cols:
        if col not in df.columns:
            df[col] = 0.0

    return df[feat_cols].copy()
```

**NEW** (simplified):
```python
def align_features(df, feat_cols):
    # Just ensure all expected columns exist
    for col in feat_cols:
        if col not in df.columns:
            df[col] = 0.0

    return df[feat_cols].copy()
```

### ☐ 20. Test Inference Locally
```bash
conda activate Research
python mabe_inference_v2_optimized.py

# Should complete without errors
# Check submission.csv created:
wc -l submission.csv
```

---

## Final Checks

### ☐ 21. Compare Predictions (Sanity Check)
```bash
# If you have old submission.csv:
diff <(tail -n +2 submission_old.csv | cut -d, -f2-7 | sort) \
     <(tail -n +2 submission.csv | cut -d, -f2-7 | sort) | wc -l

# Should be small difference (due to randomness in feature computation)
# Large difference = something wrong
```

### ☐ 22. Verify File Sizes
```bash
du -sh models/
du -sh features_cache/
```

**Expected**:
- models/: ~5-8GB
- features_cache/: ~2-5GB (if present)

---

## Kaggle Upload (When Ready)

### ☐ 23. Prepare Kaggle Upload
```bash
# Create upload directory:
mkdir -p kaggle_upload

# Copy necessary files:
cp -r models/ kaggle_upload/
cp feature_meta.json kaggle_upload/
cp thresholds.json kaggle_upload/
cp action_is_social.json kaggle_upload/
cp mabe_inference_v2_optimized.py kaggle_upload/
```

### ☐ 24. Upload to Kaggle
- [ ] Create new dataset version with models/
- [ ] Upload updated inference script
- [ ] Test run on Kaggle
- [ ] Verify submission.csv format
- [ ] Submit to competition

---

## Rollback (If Needed)

### ☐ 25. Restore Old Artifacts
```bash
# If new models don't work:
rm -rf models/
mv models_old_YYYYMMDD/ models/

mv feature_meta_old_YYYYMMDD.json feature_meta.json
mv thresholds_old_YYYYMMDD.json thresholds.json

# Restore old inference scripts:
cp mabe_inference_v2_optimized_old.py mabe_inference_v2_optimized.py
```

---

## Completion Checklist

- [ ] Training completed successfully (185 models)
- [ ] feature_meta.json has descriptive names (not Column_X)
- [ ] All artifacts created (cv_scores.csv, thresholds.json, etc.)
- [ ] Models tested and loadable
- [ ] Inference scripts updated
- [ ] Local inference test passed
- [ ] Predictions look reasonable
- [ ] Ready for Kaggle upload

---

## Sign-Off

**Deployed by**: _______________
**Date**: _______________
**Job ID**: _______________
**Notes**:
```






```

---

## Troubleshooting

### Issue: Job fails with "Out of Memory"
**Fix**: Increase memory in run_training_full.sh:
```bash
#SBATCH --mem=384G  # or higher
```

### Issue: feature_meta.json still shows Column_X
**Check**: Did you run nb_v01_feat_baseline_PRODUCTION.py or the old notebook?
**Fix**: Ensure using PRODUCTION.py script

### Issue: Model count < 185
**Check**: Did training complete all folds?
**Fix**: Check error logs, may need to increase time limit

### Issue: Inference fails after updating scripts
**Check**: Are you using NEW models with UPDATED inference?
**Fix**: Ensure both models AND inference are updated together

---

**For detailed troubleshooting, see**: `TRAINING_DEPLOYMENT_GUIDE.md`
