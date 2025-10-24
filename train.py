"""
Training Pipeline for Gait Classification
Includes cross-validation, data augmentation, and class weighting
"""

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from typing import Dict, Tuple, List
import os
import json
from datetime import datetime

from data_loader import GaitDataLoader
from preprocessor import GaitPreprocessor, DataAugmentation
from model import GaitCNNLSTMModel, create_callbacks


class GaitTrainer:
    """Training pipeline for gait classification models"""

    def __init__(
        self,
        data_dir: str,
        output_dir: str = './outputs',
        use_augmentation: bool = True,
        n_folds: int = 5,
        random_seed: int = 42
    ):
        """
        Initialize trainer

        Args:
            data_dir: Path to gait dataset
            output_dir: Directory to save outputs
            use_augmentation: Whether to use data augmentation
            n_folds: Number of folds for cross-validation
            random_seed: Random seed for reproducibility
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.use_augmentation = use_augmentation
        self.n_folds = n_folds
        self.random_seed = random_seed

        # Set random seeds
        np.random.seed(random_seed)
        tf.random.set_seed(random_seed)

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Initialize components
        self.loader = GaitDataLoader(data_dir)
        self.preprocessor = GaitPreprocessor()
        self.augmenter = DataAugmentation() if use_augmentation else None

        # Storage for results
        self.fold_results = []

    def load_and_prepare_data(self) -> Tuple:
        """Load and prepare all data"""
        print("Loading data...")
        time_series, labels, demographics = self.loader.load_all_data()

        print(f"Loaded {len(time_series)} samples")
        print(f"Class distribution: {np.bincount(labels)}")

        # Prepare data using preprocessor
        print("Preprocessing data...")
        padded_ts, seq_lengths, demo_features, encoded_labels = self.preprocessor.prepare_data(
            time_series, demographics, labels, max_length=None, fit=True
        )

        return padded_ts, demo_features, encoded_labels, seq_lengths

    def augment_training_data(
        self,
        X_train_ts: np.ndarray,
        X_train_demo: np.ndarray,
        y_train: np.ndarray,
        augmentation_factor: int = 2
    ) -> Tuple:
        """
        Augment training data

        Args:
            X_train_ts: Training time series data
            X_train_demo: Training demographic data
            y_train: Training labels
            augmentation_factor: Number of augmented samples per original sample

        Returns:
            Augmented data
        """
        if not self.use_augmentation or self.augmenter is None:
            return X_train_ts, X_train_demo, y_train

        print(f"Augmenting training data (factor: {augmentation_factor})...")

        augmented_ts = [X_train_ts]
        augmented_demo = [X_train_demo]
        augmented_labels = [y_train]

        for i in range(augmentation_factor):
            aug_ts = []
            for ts in X_train_ts:
                # Apply random augmentation
                aug_methods = np.random.choice(
                    ['jitter', 'scaling', 'window_slice'],
                    size=np.random.randint(1, 3),
                    replace=False
                ).tolist()

                augmented = self.augmenter.augment(ts, methods=aug_methods)
                aug_ts.append(augmented)

            augmented_ts.append(np.array(aug_ts))
            augmented_demo.append(X_train_demo.copy())
            augmented_labels.append(y_train.copy())

        X_train_ts_aug = np.vstack(augmented_ts)
        X_train_demo_aug = np.vstack(augmented_demo)
        y_train_aug = np.concatenate(augmented_labels)

        print(f"Augmented data shape: {X_train_ts_aug.shape}")
        return X_train_ts_aug, X_train_demo_aug, y_train_aug

    def compute_class_weights(self, y_train: np.ndarray) -> Dict:
        """Compute class weights for handling imbalanced data"""
        classes = np.unique(y_train)
        weights = compute_class_weight('balanced', classes=classes, y=y_train)
        class_weights = dict(zip(classes, weights))
        print(f"Class weights: {class_weights}")
        return class_weights

    def train_single_fold(
        self,
        fold: int,
        X_train_ts: np.ndarray,
        X_train_demo: np.ndarray,
        y_train: np.ndarray,
        X_val_ts: np.ndarray,
        X_val_demo: np.ndarray,
        y_val: np.ndarray,
        model_config: Dict
    ) -> Tuple:
        """
        Train model on a single fold

        Args:
            fold: Fold number
            X_train_ts, X_train_demo, y_train: Training data
            X_val_ts, X_val_demo, y_val: Validation data
            model_config: Model configuration

        Returns:
            model, history
        """
        print(f"\n{'='*60}")
        print(f"Training Fold {fold + 1}/{self.n_folds}")
        print(f"{'='*60}")

        # Augment training data
        X_train_ts_aug, X_train_demo_aug, y_train_aug = self.augment_training_data(
            X_train_ts, X_train_demo, y_train, augmentation_factor=2
        )

        # Compute class weights
        class_weights = self.compute_class_weights(y_train_aug)

        # Create model
        model_builder = GaitCNNLSTMModel(
            n_timesteps=X_train_ts.shape[1],
            n_features=X_train_ts.shape[2],
            n_demographic_features=X_train_demo.shape[1],
            n_classes=len(np.unique(y_train)),
            use_attention=model_config.get('use_attention', True)
        )

        model_builder.compile_model(
            learning_rate=model_config.get('learning_rate', 0.001)
        )
        model = model_builder.get_model()

        # Create callbacks
        model_path = os.path.join(self.output_dir, f'best_model_fold_{fold}.h5')
        callbacks = create_callbacks(model_path, patience=model_config.get('patience', 15))

        # Train model
        history = model.fit(
            [X_train_ts_aug, X_train_demo_aug],
            y_train_aug,
            validation_data=([X_val_ts, X_val_demo], y_val),
            epochs=model_config.get('epochs', 100),
            batch_size=model_config.get('batch_size', 16),
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )

        return model, history

    def cross_validate(self, model_config: Dict = None) -> Dict:
        """
        Perform cross-validation training

        Args:
            model_config: Model configuration dictionary

        Returns:
            Results dictionary
        """
        if model_config is None:
            model_config = {
                'use_attention': True,
                'learning_rate': 0.001,
                'epochs': 100,
                'batch_size': 16,
                'patience': 15
            }

        # Load and prepare data
        X_ts, X_demo, y, seq_lengths = self.load_and_prepare_data()

        # K-fold cross-validation
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_seed)

        fold_results = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_ts, y)):
            # Split data
            X_train_ts, X_val_ts = X_ts[train_idx], X_ts[val_idx]
            X_train_demo, X_val_demo = X_demo[train_idx], X_demo[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Train model
            model, history = self.train_single_fold(
                fold, X_train_ts, X_train_demo, y_train,
                X_val_ts, X_val_demo, y_val, model_config
            )

            # Evaluate
            eval_results = model.evaluate([X_val_ts, X_val_demo], y_val, verbose=0)
            val_loss = eval_results[0]
            val_acc = eval_results[1]

            # Get predictions
            y_pred_proba = model.predict([X_val_ts, X_val_demo], verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)

            # Compute precision and recall manually
            from sklearn.metrics import precision_recall_fscore_support
            val_precision, val_recall, _, _ = precision_recall_fscore_support(
                y_val, y_pred, average='macro', zero_division=0
            )

            # Store results
            fold_result = {
                'fold': fold,
                'val_loss': float(val_loss),
                'val_accuracy': float(val_acc),
                'val_precision': float(val_precision),
                'val_recall': float(val_recall),
                'history': history.history,
                'predictions': y_pred.tolist(),
                'true_labels': y_val.tolist()
            }

            fold_results.append(fold_result)

            print(f"\nFold {fold + 1} Results:")
            print(f"  Validation Accuracy: {val_acc:.4f}")
            print(f"  Validation Precision: {val_precision:.4f}")
            print(f"  Validation Recall: {val_recall:.4f}")

        # Compute average results
        avg_accuracy = np.mean([r['val_accuracy'] for r in fold_results])
        avg_precision = np.mean([r['val_precision'] for r in fold_results])
        avg_recall = np.mean([r['val_recall'] for r in fold_results])

        print(f"\n{'='*60}")
        print(f"Cross-Validation Results (Average over {self.n_folds} folds):")
        print(f"{'='*60}")
        print(f"Accuracy:  {avg_accuracy:.4f} ± {np.std([r['val_accuracy'] for r in fold_results]):.4f}")
        print(f"Precision: {avg_precision:.4f} ± {np.std([r['val_precision'] for r in fold_results]):.4f}")
        print(f"Recall:    {avg_recall:.4f} ± {np.std([r['val_recall'] for r in fold_results]):.4f}")
        print(f"{'='*60}")

        # Save results
        results = {
            'model_config': model_config,
            'fold_results': fold_results,
            'average_metrics': {
                'accuracy': float(avg_accuracy),
                'precision': float(avg_precision),
                'recall': float(avg_recall)
            },
            'timestamp': datetime.now().isoformat()
        }

        results_path = os.path.join(self.output_dir, 'cv_results.json')
        with open(results_path, 'w') as f:
            # Remove history from fold_results for JSON serialization
            results_to_save = results.copy()
            for fold_result in results_to_save['fold_results']:
                fold_result.pop('history', None)
            json.dump(results_to_save, f, indent=2)

        print(f"\nResults saved to: {results_path}")

        self.fold_results = fold_results
        return results

    def train_final_model(self, model_config: Dict = None) -> tf.keras.Model:
        """
        Train final model on all data

        Args:
            model_config: Model configuration

        Returns:
            Trained model
        """
        if model_config is None:
            model_config = {
                'use_attention': True,
                'learning_rate': 0.001,
                'epochs': 100,
                'batch_size': 16,
                'patience': 15
            }

        print("\nTraining final model on all data...")

        # Load and prepare data
        X_ts, X_demo, y, seq_lengths = self.load_and_prepare_data()

        # Split into train and validation (80-20)
        from sklearn.model_selection import train_test_split
        X_train_ts, X_val_ts, X_train_demo, X_val_demo, y_train, y_val = train_test_split(
            X_ts, X_demo, y, test_size=0.2, stratify=y, random_state=self.random_seed
        )

        # Augment training data
        X_train_ts_aug, X_train_demo_aug, y_train_aug = self.augment_training_data(
            X_train_ts, X_train_demo, y_train, augmentation_factor=2
        )

        # Compute class weights
        class_weights = self.compute_class_weights(y_train_aug)

        # Create model
        model_builder = GaitCNNLSTMModel(
            n_timesteps=X_train_ts.shape[1],
            n_features=X_train_ts.shape[2],
            n_demographic_features=X_train_demo.shape[1],
            n_classes=len(np.unique(y)),
            use_attention=model_config.get('use_attention', True)
        )

        model_builder.compile_model(learning_rate=model_config.get('learning_rate', 0.001))
        model = model_builder.get_model()

        # Create callbacks
        model_path = os.path.join(self.output_dir, 'final_model.h5')
        callbacks = create_callbacks(model_path, patience=model_config.get('patience', 15))

        # Train
        history = model.fit(
            [X_train_ts_aug, X_train_demo_aug],
            y_train_aug,
            validation_data=([X_val_ts, X_val_demo], y_val),
            epochs=model_config.get('epochs', 100),
            batch_size=model_config.get('batch_size', 16),
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )

        print(f"\nFinal model saved to: {model_path}")

        return model


if __name__ == "__main__":
    # Configuration
    data_dir = "/home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0"
    output_dir = "/home/lin/Workspace/aadhitya/gait_classifier/outputs"

    model_config = {
        'use_attention': True,
        'learning_rate': 0.001,
        'epochs': 100,
        'batch_size': 16,
        'patience': 15
    }

    # Create trainer
    trainer = GaitTrainer(
        data_dir=data_dir,
        output_dir=output_dir,
        use_augmentation=True,
        n_folds=5,
        random_seed=42
    )

    # Run cross-validation
    results = trainer.cross_validate(model_config)

    # Train final model
    final_model = trainer.train_final_model(model_config)
