# Gait Classification System for Neurodegenerative Diseases

A deep learning-based multi-class classification system to identify neurodegenerative diseases from gait time-series data.

## Overview

This system uses a hybrid CNN-LSTM architecture with attention mechanism to classify gait patterns into 4 categories:
- **Control** (Healthy individuals)
- **Huntington's Disease**
- **Parkinson's Disease**
- **ALS** (Amyotrophic Lateral Sclerosis)

### Key Features

- **Hybrid Architecture**: Combines CNN for feature extraction and LSTM for temporal modeling
- **Attention Mechanism**: Focuses on discriminative gait patterns
- **Data Augmentation**: Time warping, jittering, scaling, and window slicing
- **Cross-Validation**: 5-fold stratified cross-validation for robust evaluation
- **Class Balancing**: Automated class weight computation for imbalanced data
- **Comprehensive Evaluation**: Confusion matrix, ROC curves, precision/recall metrics
- **Feature Engineering**: Statistical, temporal, and frequency-domain features

## Dataset

**Gait in Neurodegenerative Disease Database v1.0.0**
- 64 subjects total
  - Control: 16 subjects
  - Huntington's: 20 subjects
  - Parkinson's: 15 subjects
  - ALS: 13 subjects

**Features**:
- Time-series gait measurements (13 features per timestep)
- Demographic data: age, height, weight, gender
- Clinical data: gait speed, disease duration/severity

## Project Structure

```
gait_classifier/
├── data_loader.py          # Data loading and parsing
├── preprocessor.py         # Data preprocessing and augmentation
├── feature_engineering.py  # Feature extraction (statistical, temporal, frequency)
├── model.py               # Deep learning model architectures
├── train.py               # Training pipeline with cross-validation
├── evaluation.py          # Evaluation metrics and visualizations
├── inference.py           # Inference on new data
├── main.py               # Main execution script
├── requirements.txt       # Python dependencies
└── outputs/              # Training outputs and models
```

## Installation

### Requirements

- Python 3.8+
- TensorFlow 2.x
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
- scipy

### Setup

```bash
# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Quick Start - Full Pipeline

Run the complete pipeline (training, evaluation, and inference):

```bash
python main.py --data_dir /path/to/gait-database --mode full
```

### 2. Training Only

Train the model with cross-validation:

```bash
python main.py --data_dir /path/to/gait-database --mode train
```

Or use the training script directly:

```bash
python train.py
```

### 3. Evaluation Only

Evaluate a trained model:

```bash
python main.py --data_dir /path/to/gait-database --mode evaluate --model_path outputs/final_model.h5
```

### 4. Inference on New Data

```python
from inference import create_inference_pipeline

# Create classifier
classifier = create_inference_pipeline(
    model_path='outputs/final_model.h5',
    data_dir='/path/to/gait-database',
    preprocessor_path='outputs/preprocessor.pkl'
)

# Prepare data
demographics = {
    'age': 65,
    'height': 1.75,
    'weight': 70,
    'gender': 'm',
    'gait_speed': 1.2,
    'duration_severity': 0
}

# Make prediction
result = classifier.predict_with_confidence(time_series_data, demographics)
print(f"Predicted: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## Model Architecture

### CNN-LSTM Hybrid Model

```
Time Series Input (timesteps, 13)
    ↓
Conv1D (64 filters) → BatchNorm → MaxPool → Dropout
    ↓
Conv1D (128 filters) → BatchNorm → MaxPool → Dropout
    ↓
Bidirectional LSTM (128 units) → Dropout
    ↓
Bidirectional LSTM (64 units) → Dropout
    ↓
Attention Layer (64 units)
    ↓
                    ┌─────────────────┐
                    │  Concatenate    │
                    └─────────────────┘
                           ↑
Demographic Input → Dense → BatchNorm → Dense
    ↓
Dense (128) → BatchNorm → Dropout
    ↓
Dense (64) → BatchNorm → Dropout
    ↓
Output (4 classes, softmax)
```

## Configuration

Default model configuration:

```python
model_config = {
    'use_attention': True,      # Use attention mechanism
    'learning_rate': 0.001,     # Initial learning rate
    'epochs': 100,              # Maximum epochs
    'batch_size': 16,           # Batch size
    'patience': 15              # Early stopping patience
}
```

## Expected Performance

With proper regularization and cross-validation:
- **Accuracy**: 80-90%
- **Precision**: 75-85% (macro average)
- **Recall**: 75-85% (macro average)
- **F1-Score**: 75-85% (macro average)

Note: Performance depends on data quality, preprocessing, and hyperparameter tuning.

## Data Augmentation

The system implements several augmentation techniques:

1. **Jittering**: Add random noise to time series
2. **Scaling**: Random magnitude scaling
3. **Time Warping**: Smooth time-axis warping
4. **Window Slicing**: Extract and interpolate random windows

## Outputs

Training produces:

- `outputs/best_model_fold_*.h5`: Best model from each fold
- `outputs/final_model.h5`: Final model trained on all data
- `outputs/preprocessor.pkl`: Fitted preprocessor for inference
- `outputs/cv_results.json`: Cross-validation results
- `outputs/confusion_matrix.png`: Confusion matrix visualization
- `outputs/roc_curves.png`: ROC curves for all classes
- `outputs/training_history.png`: Training history plots

## Citation

If you use this code, please cite the original dataset:

```
Hausdorff JM, Lertratanakul A, Cudkowicz ME, Peterson AL, Kaliton D, Goldberger AL.
Dynamic markers of altered gait rhythm in amyotrophic lateral sclerosis.
Journal of Applied Physiology 88:2045-2053, 2000.
```

## License

MIT License

## Author

Built using Claude Code
