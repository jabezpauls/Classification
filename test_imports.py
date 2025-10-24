"""
Test script to verify all modules can be imported correctly
Run this to check if the environment is set up properly
"""

import sys

def test_imports():
    """Test importing all modules"""
    print("Testing module imports...")
    print("=" * 60)

    tests_passed = 0
    tests_failed = 0

    # Test 1: Standard libraries
    print("\n[1/9] Testing standard libraries...")
    try:
        import os
        import json
        import pickle
        from datetime import datetime
        from typing import Dict, List, Tuple, Optional
        print("✓ Standard libraries imported successfully")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Failed to import standard libraries: {e}")
        tests_failed += 1

    # Test 2: NumPy
    print("\n[2/9] Testing NumPy...")
    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__} imported successfully")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Failed to import NumPy: {e}")
        tests_failed += 1

    # Test 3: Pandas
    print("\n[3/9] Testing Pandas...")
    try:
        import pandas as pd
        print(f"✓ Pandas {pd.__version__} imported successfully")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Failed to import Pandas: {e}")
        tests_failed += 1

    # Test 4: TensorFlow
    print("\n[4/9] Testing TensorFlow...")
    try:
        import tensorflow as tf
        print(f"✓ TensorFlow {tf.__version__} imported successfully")
        print(f"  GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Failed to import TensorFlow: {e}")
        tests_failed += 1

    # Test 5: Scikit-learn
    print("\n[5/9] Testing Scikit-learn...")
    try:
        import sklearn
        print(f"✓ Scikit-learn {sklearn.__version__} imported successfully")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Failed to import Scikit-learn: {e}")
        tests_failed += 1

    # Test 6: Matplotlib
    print("\n[6/9] Testing Matplotlib...")
    try:
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend
        import matplotlib.pyplot as plt
        print(f"✓ Matplotlib {matplotlib.__version__} imported successfully")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Failed to import Matplotlib: {e}")
        tests_failed += 1

    # Test 7: Seaborn
    print("\n[7/9] Testing Seaborn...")
    try:
        import seaborn as sns
        print(f"✓ Seaborn {sns.__version__} imported successfully")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Failed to import Seaborn: {e}")
        tests_failed += 1

    # Test 8: SciPy
    print("\n[8/9] Testing SciPy...")
    try:
        import scipy
        from scipy import stats
        from scipy.signal import welch
        from scipy.interpolate import CubicSpline
        print(f"✓ SciPy {scipy.__version__} imported successfully")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Failed to import SciPy: {e}")
        tests_failed += 1

    # Test 9: Custom modules
    print("\n[9/9] Testing custom modules...")
    try:
        from data_loader import GaitDataLoader
        from preprocessor import GaitPreprocessor, DataAugmentation
        from feature_engineering import GaitFeatureExtractor
        from model import GaitCNNLSTMModel, AttentionLayer
        from evaluation import GaitEvaluator
        print("✓ All custom modules imported successfully")
        tests_passed += 1
    except Exception as e:
        print(f"✗ Failed to import custom modules: {e}")
        tests_failed += 1

    # Summary
    print("\n" + "=" * 60)
    print("IMPORT TEST SUMMARY")
    print("=" * 60)
    print(f"Tests passed: {tests_passed}/9")
    print(f"Tests failed: {tests_failed}/9")

    if tests_failed == 0:
        print("\n✓ All imports successful! Environment is ready.")
        return True
    else:
        print("\n✗ Some imports failed. Please install missing packages:")
        print("  pip install -r requirements.txt")
        return False


def test_basic_functionality():
    """Test basic functionality of key modules"""
    print("\n" + "=" * 60)
    print("TESTING BASIC FUNCTIONALITY")
    print("=" * 60)

    try:
        # Test data loader
        print("\n[1/3] Testing GaitDataLoader...")
        from data_loader import GaitDataLoader
        data_dir = "/home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0"

        if not os.path.exists(data_dir):
            print("✗ Dataset directory not found")
            print(f"  Expected: {data_dir}")
            return False

        loader = GaitDataLoader(data_dir)
        time_series, labels, demographics = loader.load_all_data()
        print(f"✓ Loaded {len(time_series)} samples")
        print(f"  Classes: {loader.get_class_names()}")

        # Test preprocessor
        print("\n[2/3] Testing GaitPreprocessor...")
        from preprocessor import GaitPreprocessor
        preprocessor = GaitPreprocessor()
        padded_ts, seq_lengths, demo_features, encoded_labels = preprocessor.prepare_data(
            time_series, demographics, labels, fit=True
        )
        print(f"✓ Preprocessed data successfully")
        print(f"  Time series shape: {padded_ts.shape}")
        print(f"  Demographics shape: {demo_features.shape}")

        # Test model creation
        print("\n[3/3] Testing Model Creation...")
        from model import GaitCNNLSTMModel
        model_builder = GaitCNNLSTMModel(
            n_timesteps=padded_ts.shape[1],
            n_features=padded_ts.shape[2],
            n_demographic_features=demo_features.shape[1],
            n_classes=4,
            use_attention=True
        )
        model = model_builder.build_model()
        print(f"✓ Model created successfully")
        print(f"  Total parameters: {model.count_params():,}")

        print("\n" + "=" * 60)
        print("✓ All functionality tests passed!")
        print("=" * 60)
        return True

    except Exception as e:
        print(f"\n✗ Functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    import os

    print("\n" + "=" * 60)
    print("GAIT CLASSIFIER - ENVIRONMENT TEST")
    print("=" * 60)

    # Test imports
    imports_ok = test_imports()

    # Test functionality if imports are OK
    if imports_ok:
        functionality_ok = test_basic_functionality()
    else:
        print("\n⚠ Skipping functionality tests due to import failures")
        functionality_ok = False

    # Final summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    if imports_ok and functionality_ok:
        print("✓ Environment is fully set up and ready to use!")
        print("\nNext steps:")
        print("  1. Run training: python3 main.py --data_dir /path/to/data --mode train")
        print("  2. See QUICKSTART.md for detailed instructions")
        sys.exit(0)
    else:
        print("✗ Environment setup incomplete")
        print("\nPlease fix the issues above and run this test again")
        sys.exit(1)
