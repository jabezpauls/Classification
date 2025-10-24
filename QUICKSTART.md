# Quick Start Guide

This guide will help you get started with the Gait Classification System in 5 minutes.

## Prerequisites

- Python 3.8 or higher
- pip package manager
- The gait dataset downloaded and extracted

## Installation

### Step 1: Install Dependencies

```bash
cd /home/lin/Workspace/aadhitya/gait_classifier
pip install -r requirements.txt
```

or install packages individually:

```bash
pip install tensorflow numpy pandas scikit-learn matplotlib seaborn scipy
```

## Running the System

### Option 1: Full Pipeline (Recommended for First Run)

Run training, evaluation, and inference in one command:

```bash
python3 main.py \
    --data_dir /home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0 \
    --output_dir ./outputs \
    --mode full \
    --epochs 100 \
    --batch_size 16
```

This will:
1. Load and preprocess the data
2. Perform 5-fold cross-validation
3. Train a final model on all data
4. Evaluate the model with visualizations
5. Run inference on sample data

**Expected time**: 30-60 minutes (depending on hardware)

### Option 2: Quick Test (Fewer Epochs)

For a quick test run:

```bash
python3 main.py \
    --data_dir /home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0 \
    --output_dir ./outputs \
    --mode full \
    --epochs 20 \
    --batch_size 16
```

**Expected time**: 10-15 minutes

### Option 3: Step-by-Step Execution

#### 1. Test Data Loading

```bash
python3 data_loader.py
```

Expected output:
```
============================================================
GAIT DATASET INFORMATION
============================================================
Total Subjects: 64
Number of Classes: 4
Class Distribution:
  Control: 16
  Huntington: 20
  Parkinson: 15
  ALS: 13
...
```

#### 2. Train the Model

```bash
python3 main.py \
    --data_dir /home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0 \
    --mode train \
    --epochs 100
```

#### 3. Evaluate the Model

```bash
python3 main.py \
    --data_dir /home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0 \
    --mode evaluate
```

#### 4. Run Inference

```bash
python3 main.py \
    --data_dir /home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0 \
    --mode inference
```

## Command Line Arguments

### Required
- `--data_dir`: Path to the gait dataset directory

### Optional
- `--output_dir`: Output directory (default: `./outputs`)
- `--mode`: Execution mode - `train`, `evaluate`, `inference`, or `full` (default: `full`)
- `--epochs`: Maximum training epochs (default: 100)
- `--batch_size`: Batch size (default: 16)
- `--learning_rate`: Learning rate (default: 0.001)
- `--n_folds`: Number of CV folds (default: 5)
- `--no_augmentation`: Disable data augmentation
- `--no_attention`: Disable attention mechanism
- `--random_seed`: Random seed (default: 42)

## Expected Outputs

After running the full pipeline, you'll find in the `outputs/` directory:

### Models
- `final_model.h5` - Trained model ready for inference
- `best_model_fold_0.h5` to `best_model_fold_4.h5` - Best models from each CV fold
- `preprocessor.pkl` - Fitted preprocessor for inference

### Results
- `cv_results.json` - Cross-validation metrics and results

### Visualizations (in `outputs/evaluation/`)
- `confusion_matrix.png` - Confusion matrix
- `classification_report.png` - Per-class metrics heatmap
- `roc_curves.png` - ROC curves for all classes
- `metrics.json` - Detailed evaluation metrics

## Using the Trained Model

### Python API

```python
from inference import create_inference_pipeline
import numpy as np

# Load the classifier
classifier = create_inference_pipeline(
    model_path='outputs/final_model.h5',
    data_dir='/path/to/gait-database',
    preprocessor_path='outputs/preprocessor.pkl'
)

# Prepare your data
# time_series: numpy array of shape (timesteps, 13)
# demographics: dictionary with keys: age, height, weight, gender, gait_speed, duration_severity

demographics = {
    'age': 65,
    'height': 1.75,
    'weight': 70,
    'gender': 'm',
    'gait_speed': 1.2,
    'duration_severity': 0
}

# Make prediction
result = classifier.predict_with_confidence(time_series, demographics)

print(f"Predicted class: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"All probabilities: {result['all_probabilities']}")
```

## Expected Performance

With default settings and proper cross-validation:

| Metric | Expected Range |
|--------|---------------|
| Accuracy | 80-90% |
| Precision (macro) | 75-85% |
| Recall (macro) | 75-85% |
| F1-Score (macro) | 75-85% |

**Note**: Results may vary based on:
- Number of training epochs
- Data augmentation settings
- Random seed
- Hardware capabilities

## Troubleshooting

### Issue: Out of Memory
**Solution**: Reduce batch size
```bash
python3 main.py --data_dir /path/to/data --batch_size 8
```

### Issue: Training takes too long
**Solution**: Reduce epochs or use smaller model
```bash
python3 main.py --data_dir /path/to/data --epochs 50
```

### Issue: Model not found during evaluation
**Solution**: Make sure to train first or specify correct model path
```bash
python3 main.py --data_dir /path/to/data --mode evaluate --model_path outputs/final_model.h5
```

### Issue: Import errors
**Solution**: Install missing packages
```bash
pip install tensorflow numpy pandas scikit-learn matplotlib seaborn scipy
```

## Next Steps

1. **Hyperparameter Tuning**: Experiment with different learning rates, batch sizes, and architectures
2. **Feature Engineering**: Add custom features in `feature_engineering.py`
3. **Model Architecture**: Modify the model in `model.py`
4. **Data Augmentation**: Adjust augmentation parameters in `preprocessor.py`
5. **Ensemble Methods**: Combine predictions from multiple folds

## Support

For issues or questions, refer to:
- `README.md` - Detailed documentation
- Source code comments - In-depth explanations
- Individual module tests - Run each `.py` file directly

## Performance Optimization Tips

1. **Use GPU**: Install `tensorflow-gpu` for faster training
2. **Increase Batch Size**: If you have enough memory
3. **Enable Mixed Precision**: Add to model training for faster computation
4. **Parallel Processing**: Use multiple workers in data loading
5. **Early Stopping**: Already enabled with patience=15
