#!/usr/bin/env python3
"""
Test inference using debug models to verify feature names work correctly
"""

import json
import pandas as pd
import lightgbm as lgb
from pathlib import Path

print("="*80)
print("DEBUG INFERENCE TEST - Feature Name Verification")
print("="*80)

# Load feature_meta.json from debug output
debug_dir = Path('debug_train_output')
feature_meta_path = debug_dir / 'feature_meta.json'

print(f"\nLoading feature_meta.json from: {feature_meta_path}")
with open(feature_meta_path) as f:
    feature_meta = json.load(f)

print(f"\nFeature names in feature_meta.json:")
print(f"  Pairs: {len(feature_meta.get('pairs', []))} features")
for i, name in enumerate(feature_meta.get('pairs', [])):
    print(f"    [{i:2d}] {name}")

# Load a model
models_dir = debug_dir / 'models' / 'pairs'
model_dirs = list(models_dir.glob('*'))

if model_dirs:
    first_action = model_dirs[0].name
    model_files = list(model_dirs[0].glob('*.txt'))

    if model_files:
        model_path = model_files[0]
        print(f"\n{'='*80}")
        print(f"Loading model: {model_path}")
        print(f"{'='*80}")

        booster = lgb.Booster(model_file=str(model_path))

        # Get feature names from model
        model_feature_names = booster.feature_name()

        print(f"\nFeature names in MODEL:")
        print(f"  Total: {len(model_feature_names)} features")
        for i, name in enumerate(model_feature_names[:20]):
            print(f"    [{i:2d}] {name}")

        if len(model_feature_names) > 20:
            print(f"    ...")

        # Compare
        expected_features = feature_meta.get('pairs', [])

        print(f"\n{'='*80}")
        print("COMPARISON: feature_meta.json vs MODEL")
        print(f"{'='*80}")

        if model_feature_names == expected_features:
            print("\n✓ PERFECT MATCH!")
            print("  Model feature names match feature_meta.json exactly!")
            print("  This means the fix worked - descriptive names preserved!")
        else:
            print("\n✗ MISMATCH DETECTED")
            print(f"  feature_meta.json has {len(expected_features)} features")
            print(f"  Model has {len(model_feature_names)} features")

            if set(model_feature_names) == set(expected_features):
                print("  ⚠️  Same features but different order!")
            else:
                missing_in_model = set(expected_features) - set(model_feature_names)
                extra_in_model = set(model_feature_names) - set(expected_features)

                if missing_in_model:
                    print(f"\n  Missing in model ({len(missing_in_model)}): {list(missing_in_model)[:5]}")
                if extra_in_model:
                    print(f"  Extra in model ({len(extra_in_model)}): {list(extra_in_model)[:5]}")

        # Test with dummy data
        print(f"\n{'='*80}")
        print("TEST: Creating dummy data with descriptive names")
        print(f"{'='*80}")

        # Create dummy DataFrame with descriptive names
        import numpy as np
        dummy_data = pd.DataFrame({
            name: np.random.randn(10)
            for name in expected_features
        })

        print(f"\nDummy data shape: {dummy_data.shape}")
        print(f"Dummy data columns: {list(dummy_data.columns)[:5]}...")

        try:
            # Try to predict
            preds = booster.predict(dummy_data)
            print(f"\n✓ Prediction successful!")
            print(f"  Predictions shape: {preds.shape}")
            print(f"  Sample predictions: {preds[:5]}")
            print(f"\n✓ MODEL ACCEPTS DESCRIPTIVE FEATURE NAMES!")
        except Exception as e:
            print(f"\n✗ Prediction failed!")
            print(f"  Error: {e}")
            print(f"\n✗ MODEL DOES NOT ACCEPT DESCRIPTIVE NAMES")

else:
    print("\nNo models found in debug_train_output/models/pairs/")

print(f"\n{'='*80}")
print("CONCLUSION")
print(f"{'='*80}")
print("""
If the test above shows:
1. feature_meta.json has descriptive names (d_bl, d_cm, etc.) ✓
2. Model has descriptive names (d_bl, d_cm, etc.) ✓
3. Prediction with descriptive names works ✓

Then the fix is COMPLETE! The .values bug is resolved.

If the test shows Column_0, Column_1, etc., then the fix didn't work.
""")
