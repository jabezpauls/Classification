"""
Improved Training Script with Enhanced Strategies
"""

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
import os

from data_loader import GaitDataLoader
from preprocessor import GaitPreprocessor, DataAugmentation
from improved_model import ImprovedGaitModel, create_advanced_callbacks


class ImprovedTrainer:
    """Enhanced trainer with better strategies"""

    def __init__(self, data_dir: str, output_dir: str = './outputs_improved', random_seed: int = 42):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.random_seed = random_seed

        np.random.seed(random_seed)
        tf.random.set_seed(random_seed)

        os.makedirs(output_dir, exist_ok=True)

        self.loader = GaitDataLoader(data_dir)
        self.preprocessor = GaitPreprocessor()
        self.augmenter = DataAugmentation()

    def create_balanced_augmentation(self, X_ts, X_demo, y, target_samples_per_class=50):
        """Create balanced dataset through targeted augmentation"""
        unique_classes, counts = np.unique(y, return_counts=True)

        X_ts_balanced = []
        X_demo_balanced = []
        y_balanced = []

        for class_idx, count in zip(unique_classes, counts):
            # Get samples for this class
            class_mask = (y == class_idx)
            class_ts = X_ts[class_mask]
            class_demo = X_demo[class_mask]

            # Add original samples
            X_ts_balanced.append(class_ts)
            X_demo_balanced.append(class_demo)
            y_balanced.extend([class_idx] * count)

            # Calculate how many augmented samples we need
            samples_needed = max(0, target_samples_per_class - count)
            augment_per_sample = samples_needed // count + 1

            # Augment to balance
            for i in range(len(class_ts)):
                for _ in range(augment_per_sample):
                    if len([l for l in y_balanced if l == class_idx]) >= target_samples_per_class:
                        break

                    # Apply random augmentation
                    aug_methods = np.random.choice(
                        ['jitter', 'scaling', 'time_warp', 'window_slice'],
                        size=np.random.randint(1, 3),
                        replace=False
                    ).tolist()

                    augmented_ts = self.augmenter.augment(class_ts[i], methods=aug_methods)

                    X_ts_balanced.append(augmented_ts.reshape(1, *augmented_ts.shape))
                    X_demo_balanced.append(class_demo[i].reshape(1, -1))
                    y_balanced.append(class_idx)

        X_ts_balanced = np.vstack(X_ts_balanced)
        X_demo_balanced = np.vstack(X_demo_balanced)
        y_balanced = np.array(y_balanced)

        # Shuffle
        indices = np.random.permutation(len(y_balanced))
        return X_ts_balanced[indices], X_demo_balanced[indices], y_balanced[indices]

    def train_with_improvements(
        self,
        n_folds: int = 5,
        epochs: int = 100,
        batch_size: int = 8,  # Smaller batch for better generalization
        learning_rate: float = 0.0003,
        dropout_rate: float = 0.5,
        l2_reg: float = 0.01
    ):
        """Train with all improvements"""

        print("\n" + "="*80)
        print("IMPROVED TRAINING PIPELINE")
        print("="*80)

        # Load and prepare data
        print("\nLoading data...")
        time_series, labels, demographics = self.loader.load_all_data()
        X_ts, seq_lengths, X_demo, y = self.preprocessor.prepare_data(
            time_series, demographics, labels, fit=True
        )

        print(f"Original dataset: {len(y)} samples")
        print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

        # Cross-validation
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.random_seed)
        fold_results = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_ts, y)):
            print(f"\n{'='*60}")
            print(f"Training Fold {fold + 1}/{n_folds}")
            print(f"{'='*60}")

            # Split data
            X_train_ts, X_val_ts = X_ts[train_idx], X_ts[val_idx]
            X_train_demo, X_val_demo = X_demo[train_idx], X_demo[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Balanced augmentation
            print("\nCreating balanced augmented dataset...")
            X_train_ts_aug, X_train_demo_aug, y_train_aug = self.create_balanced_augmentation(
                X_train_ts, X_train_demo, y_train, target_samples_per_class=60
            )

            print(f"Augmented dataset: {len(y_train_aug)} samples")
            print(f"Balanced distribution: {dict(zip(*np.unique(y_train_aug, return_counts=True)))}")

            # Compute class weights (even after balancing, for fine-tuning)
            classes = np.unique(y_train_aug)
            weights = compute_class_weight('balanced', classes=classes, y=y_train_aug)
            class_weights = dict(zip(classes, weights))

            # Create improved model
            model_builder = ImprovedGaitModel(
                n_timesteps=X_ts.shape[1],
                n_features=X_ts.shape[2],
                n_demographic_features=X_demo.shape[1],
                n_classes=len(np.unique(y)),
                dropout_rate=dropout_rate,
                l2_reg=l2_reg
            )

            model_builder.compile_model(learning_rate=learning_rate)
            model = model_builder.get_model()

            # Callbacks
            model_path = os.path.join(self.output_dir, f'improved_model_fold_{fold}.h5')
            callbacks = create_advanced_callbacks(model_path, patience=25)

            # Train
            history = model.fit(
                [X_train_ts_aug, X_train_demo_aug],
                y_train_aug,
                validation_data=([X_val_ts, X_val_demo], y_val),
                epochs=epochs,
                batch_size=batch_size,
                class_weight=class_weights,
                callbacks=callbacks,
                verbose=1
            )

            # Evaluate
            eval_results = model.evaluate([X_val_ts, X_val_demo], y_val, verbose=0)
            val_loss, val_acc = eval_results[0], eval_results[1]

            # Predictions
            y_pred_proba = model.predict([X_val_ts, X_val_demo], verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)

            # Per-class metrics
            from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_val, y_pred, average='macro', zero_division=0
            )

            cm = confusion_matrix(y_val, y_pred)

            fold_results.append({
                'fold': fold,
                'val_accuracy': float(val_acc),
                'val_precision': float(precision),
                'val_recall': float(recall),
                'val_f1': float(f1),
                'confusion_matrix': cm.tolist()
            })

            print(f"\nFold {fold + 1} Results:")
            print(f"  Accuracy:  {val_acc:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1-Score:  {f1:.4f}")

        # Summary
        avg_acc = np.mean([r['val_accuracy'] for r in fold_results])
        avg_prec = np.mean([r['val_precision'] for r in fold_results])
        avg_rec = np.mean([r['val_recall'] for r in fold_results])
        avg_f1 = np.mean([r['val_f1'] for r in fold_results])

        print(f"\n{'='*60}")
        print(f"FINAL RESULTS (Average over {n_folds} folds)")
        print(f"{'='*60}")
        print(f"Accuracy:  {avg_acc:.4f} ± {np.std([r['val_accuracy'] for r in fold_results]):.4f}")
        print(f"Precision: {avg_prec:.4f} ± {np.std([r['val_precision'] for r in fold_results]):.4f}")
        print(f"Recall:    {avg_rec:.4f} ± {np.std([r['val_recall'] for r in fold_results]):.4f}")
        print(f"F1-Score:  {avg_f1:.4f} ± {np.std([r['val_f1'] for r in fold_results]):.4f}")
        print(f"{'='*60}")

        # Save results
        import json
        results = {
            'fold_results': fold_results,
            'average_metrics': {
                'accuracy': float(avg_acc),
                'precision': float(avg_prec),
                'recall': float(avg_rec),
                'f1_score': float(avg_f1)
            }
        }

        with open(os.path.join(self.output_dir, 'improved_results.json'), 'w') as f:
            json.dump(results, f, indent=2)

        return fold_results


if __name__ == "__main__":
    data_dir = "/home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0"

    trainer = ImprovedTrainer(data_dir, output_dir='./outputs_improved')

    # Train with improvements
    results = trainer.train_with_improvements(
        n_folds=5,
        epochs=100,
        batch_size=8,
        learning_rate=0.0003,
        dropout_rate=0.5,
        l2_reg=0.01
    )
