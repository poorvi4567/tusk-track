"""
========================================================
  Master Diagnostic Test Suite Runner
  ElephantSense — Conflict Prediction Model
========================================================
  Runs all 4 diagnostic test modules:
    1. Train vs Validation Performance Gap
    2. Generalization to Unseen Herds (GroupKFold)
    3. Chronological Time Split (Temporal Leakage Test)
    4. Leak-Free Pipeline & Feature Ablation
========================================================
"""

import sys
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import test_train_vs_val
import test_group_kfold
import test_temporal_split
import test_leak_free_ablation

def run_suite():
    start_time = time.time()
    print("\n" + "═" * 70)
    print("  ELEPHANTSENSE — DIAGNOSTIC TEST SUITE FOR CONFLICT PREDICTION")
    print("═" * 70)

    print("\n[TEST 1/4] Running Train vs. Validation Performance Gap Test...")
    test_train_vs_val.run_test()

    print("\n\n[TEST 2/4] Running GroupKFold Unseen Herd Generalization Test...")
    test_group_kfold.run_test()

    print("\n\n[TEST 3/4] Running Chronological Time Split Test...")
    test_temporal_split.run_test()

    print("\n\n[TEST 4/4] Running Leak-Free Pipeline & Feature Ablation Test...")
    test_leak_free_ablation.run_test()

    elapsed = time.time() - start_time
    print("\n" + "═" * 70)
    print(f"  DIAGNOSTIC SUITE COMPLETE (Elapsed time: {elapsed:.2f} seconds)")
    print("═" * 70 + "\n")

if __name__ == "__main__":
    run_suite()
