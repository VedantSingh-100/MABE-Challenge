#!/bin/bash
#SBATCH --job-name=mabe_training_full
#SBATCH --output=logs/mabe_training_%j.out
#SBATCH --error=logs/mabe_training_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=256G
#SBATCH --partition=general

# MABe Challenge - Full Training Run with Fixed Feature Names
# This script trains all 185 models (37 actions × 5 folds) with descriptive feature names
# Expected runtime: 10-16 hours
# Output: models/, feature_meta.json, cv_scores.csv, oof_*.parquet, thresholds.json

echo "========================================================================"
echo "MABe Challenge - Full Model Training (Fixed Feature Names)"
echo "========================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "========================================================================"

# Create logs directory if it doesn't exist
mkdir -p logs

# Change to project directory
cd /home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge || exit 1

# Initialize conda and activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Research

# Check conda environment
echo ""
echo "Environment Info:"
echo "  Python: $(python --version)"
echo "  Working directory: $(pwd)"
echo "  Conda env: $CONDA_DEFAULT_ENV"
echo ""

# Check disk space
echo "Disk space before training:"
df -h /home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge
echo ""

# Run the production training script
echo "========================================================================"
echo "Starting full training run..."
echo "  Script: nb_v01_feat_baseline_PRODUCTION.py"
echo "  Config: debug=False, n_folds=5, all actions, all videos"
echo "  Feature fix: Descriptive names preserved (no .values)"
echo "========================================================================"
echo ""

python nb_v01_feat_baseline_PRODUCTION.py

EXIT_CODE=$?

echo ""
echo "========================================================================"
echo "Training completed with exit code: $EXIT_CODE"
echo "End time: $(date)"
echo "========================================================================"

# Check outputs
if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "✓ Training successful! Checking outputs..."
    echo ""

    if [ -f "feature_meta.json" ]; then
        echo "✓ feature_meta.json created"
        echo "  Preview:"
        head -20 feature_meta.json
    else
        echo "✗ feature_meta.json NOT found!"
    fi

    echo ""
    if [ -d "models" ]; then
        MODEL_COUNT=$(find models -name "*.txt" | wc -l)
        echo "✓ models/ directory created"
        echo "  Total models: $MODEL_COUNT (expected: 185)"
    else
        echo "✗ models/ directory NOT found!"
    fi

    echo ""
    if [ -f "cv_scores.csv" ]; then
        echo "✓ cv_scores.csv created"
        echo "  Preview:"
        head -10 cv_scores.csv
    else
        echo "✗ cv_scores.csv NOT found!"
    fi

    echo ""
    if [ -f "thresholds.json" ]; then
        echo "✓ thresholds.json created"
    else
        echo "✗ thresholds.json NOT found!"
    fi

    echo ""
    echo "Disk space after training:"
    df -h /home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge

    echo ""
    echo "========================================================================"
    echo "SUCCESS! All models trained with descriptive feature names."
    echo "========================================================================"
    echo ""
    echo "Next steps:"
    echo "  1. Check cv_scores.csv for model performance"
    echo "  2. Verify feature_meta.json has descriptive names (not Column_X)"
    echo "  3. Update inference scripts to remove Column_X renaming"
    echo "  4. Test inference on local test set"
    echo "  5. Submit to Kaggle"
    echo ""
else
    echo ""
    echo "========================================================================"
    echo "ERROR! Training failed with exit code: $EXIT_CODE"
    echo "========================================================================"
    echo ""
    echo "Check the log file for details:"
    echo "  logs/mabe_training_$SLURM_JOB_ID.err"
    echo ""
fi

exit $EXIT_CODE
