#!/bin/bash
cd /home/vhsingh/MABe_Mouse_Behavior_Detection/MABe_Challenge
while true; do
  if [ -f feature_meta.json ]; then
    echo "=== feature_meta.json FOUND at $(date) ===" | tee -a monitor.log
    head -30 feature_meta.json | tee -a monitor.log
    if grep -q '"Column_' feature_meta.json; then
      echo "❌ FAIL: Generic Column_X names detected" | tee -a monitor.log
    else
      echo "✅ PASS: Descriptive feature names confirmed" | tee -a monitor.log
    fi
    exit 0
  fi
  sleep 60
done
