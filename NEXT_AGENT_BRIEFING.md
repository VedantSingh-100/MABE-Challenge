# Next Agent Briefing - Feature Naming Bug

## Current Status

**Problem:** Solo models trained with generic `Column_0, Column_1...` names instead of descriptive names like `pos_x_n, speed_px_f, ...`

**Impact:** Inference crashes with feature count mismatch errors.

---

## What's Working ✅

1. **Pairs models**: Correctly use descriptive names (`d_bl`, `d_cm`, `approach_speed`, etc.)
2. **Feature computation**: Multiscale features ARE being computed (406 features total)
3. **Training script runs**: No runtime errors, models train successfully

---

## What's Broken ❌

**Solo models have generic Column_X names**

**Evidence:**
```json
// feature_meta.json (current)
{
  "solo": ["Column_0", "Column_1", ..., "Column_405"],  // ❌ WRONG
  "pairs": ["d_bl", "d_cm", "approach_speed", ...]      // ✅ CORRECT
}
```

**Expected:**
```json
{
  "solo": ["pos_x_n", "pos_y_n", "vx_px_f", "speed_px_f__w16__mean", ...],
  "pairs": ["d_bl", "d_cm", ...]
}
```

---

## Root Cause

Somewhere in the **solo training path** (lines 1886-1937 in `nb_v01_feat_baseline_PRODUCTION.py`), there's a `.values` call that strips DataFrame column names before passing to LightGBM.

**Pairs models work** because they DON'T have this bug.

---

## What Was Already Fixed

✅ Added multiscale features in `compute_and_cache_anchor_features()` (line 1543)
- Now computes 406 features instead of 29
- But names still get stripped later

---

## What Needs to Be Fixed

**Find and remove `.values` in solo training path:**

1. Check lines **1886-1937** (solo training loop)
2. Look for: `X = something.values` or `merged[...].values`
3. Change to: `X = something` (keep DataFrame)
4. Verify `model.fit(X, y)` receives DataFrame with column names

**Key locations to check:**
- Line 1903: `X = merged[feature_cols]` - Is this being passed correctly?
- Line 1917: `model.fit(X, y)` - Does X have column names here?
- Any intermediate transformations between 1903-1917?

---

## How to Verify Fix

After fixing, check `feature_meta.json`:
```bash
head -30 feature_meta.json
# Should show: "pos_x_n", "pos_y_n", etc.
# NOT: "Column_0", "Column_1", etc.
```

---

## Files Modified So Far

- `nb_v01_feat_baseline_PRODUCTION.py:1543` - Added multiscale features
- `nb_v01_feat_baseline_PRODUCTION.py:178` - Set debug=True

---

## Current Models

- Location: `checkpoints/`
- Pairs: 2 models (approach, attack) - ✅ Correct names
- Solo: 0 models (debug mode only trains 3 solo actions, but none finished yet)
