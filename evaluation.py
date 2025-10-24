"""
Evaluation and Visualization Module
Comprehensive evaluation metrics and visualizations for model performance
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_recall_fscore_support, roc_curve, auc, roc_auc_score
)
from sklearn.preprocessing import label_binarize
import pandas as pd
import json
import os
from typing import List, Dict, Tuple, Optional


class GaitEvaluator:
    """Evaluation and visualization for gait classification models"""

    def __init__(self, class_names: List[str]):
        """
        Initialize evaluator

        Args:
            class_names: List of class names
        """
        self.class_names = class_names
        self.n_classes = len(class_names)

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Compute comprehensive evaluation metrics

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (optional)

        Returns:
            Dictionary of metrics
        """
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)

        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, labels=range(self.n_classes)
        )

        # Macro and weighted averages
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro'
        )
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted'
        )

        metrics = {
            'accuracy': float(accuracy),
            'precision_macro': float(precision_macro),
            'recall_macro': float(recall_macro),
            'f1_macro': float(f1_macro),
            'precision_weighted': float(precision_weighted),
            'recall_weighted': float(recall_weighted),
            'f1_weighted': float(f1_weighted),
            'per_class_metrics': {}
        }

        # Store per-class metrics
        for i, class_name in enumerate(self.class_names):
            metrics['per_class_metrics'][class_name] = {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1_score': float(f1[i]),
                'support': int(support[i])
            }

        # ROC-AUC if probabilities provided
        if y_pred_proba is not None:
            try:
                # Binarize labels for multi-class ROC-AUC
                y_true_bin = label_binarize(y_true, classes=range(self.n_classes))

                # Compute ROC-AUC for each class
                roc_auc = {}
                for i, class_name in enumerate(self.class_names):
                    if y_true_bin[:, i].sum() > 0:  # Check if class exists in y_true
                        roc_auc[class_name] = float(roc_auc_score(
                            y_true_bin[:, i], y_pred_proba[:, i]
                        ))

                # Macro average ROC-AUC
                if len(roc_auc) > 0:
                    metrics['roc_auc_macro'] = float(np.mean(list(roc_auc.values())))
                    metrics['per_class_roc_auc'] = roc_auc
            except Exception as e:
                print(f"Could not compute ROC-AUC: {e}")

        return metrics

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None,
        normalize: bool = True
    ):
        """
        Plot confusion matrix

        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save plot
            normalize: Whether to normalize the confusion matrix
        """
        cm = confusion_matrix(y_true, y_pred)

        if normalize:
            cm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='.2f' if normalize else 'd',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Proportion' if normalize else 'Count'}
        )

        plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")

        plt.show()

    def plot_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        Plot classification report as heatmap

        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save plot
        """
        # Get classification report as dict
        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            output_dict=True
        )

        # Convert to DataFrame
        df_report = pd.DataFrame(report).transpose()
        df_report = df_report.iloc[:-3, :-1]  # Remove avg rows and support column

        plt.figure(figsize=(10, 6))
        sns.heatmap(
            df_report,
            annot=True,
            fmt='.3f',
            cmap='YlGnBu',
            cbar_kws={'label': 'Score'}
        )

        plt.title('Classification Report')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Classification report saved to: {save_path}")

        plt.show()

    def plot_roc_curves(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        Plot ROC curves for all classes

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_path: Path to save plot
        """
        # Binarize labels
        y_true_bin = label_binarize(y_true, classes=range(self.n_classes))

        plt.figure(figsize=(10, 8))

        # Plot ROC curve for each class
        for i, class_name in enumerate(self.class_names):
            if y_true_bin[:, i].sum() > 0:
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
                roc_auc = auc(fpr, tpr)

                plt.plot(
                    fpr, tpr,
                    label=f'{class_name} (AUC = {roc_auc:.3f})',
                    linewidth=2
                )

        # Plot diagonal
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC = 0.5)')

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - Multi-Class Classification')
        plt.legend(loc='lower right')
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to: {save_path}")

        plt.show()

    def plot_training_history(
        self,
        history: Dict,
        save_path: Optional[str] = None
    ):
        """
        Plot training history

        Args:
            history: Training history dictionary
            save_path: Path to save plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Accuracy
        axes[0, 0].plot(history['accuracy'], label='Train')
        axes[0, 0].plot(history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)

        # Loss
        axes[0, 1].plot(history['loss'], label='Train')
        axes[0, 1].plot(history['val_loss'], label='Validation')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)

        # Precision
        if 'precision' in history:
            axes[1, 0].plot(history['precision'], label='Train')
            axes[1, 0].plot(history['val_precision'], label='Validation')
            axes[1, 0].set_title('Model Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(alpha=0.3)

        # Recall
        if 'recall' in history:
            axes[1, 1].plot(history['recall'], label='Train')
            axes[1, 1].plot(history['val_recall'], label='Validation')
            axes[1, 1].set_title('Model Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history saved to: {save_path}")

        plt.show()

    def plot_cross_validation_results(
        self,
        fold_results: List[Dict],
        save_path: Optional[str] = None
    ):
        """
        Plot cross-validation results

        Args:
            fold_results: List of fold results
            save_path: Path to save plot
        """
        n_folds = len(fold_results)
        metrics = ['val_accuracy', 'val_precision', 'val_recall']
        metric_names = ['Accuracy', 'Precision', 'Recall']

        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(n_folds)
        width = 0.25

        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            values = [fold['results'][metric] for fold in fold_results]
            ax.bar(x + i * width, values, width, label=name)

        ax.set_xlabel('Fold')
        ax.set_ylabel('Score')
        ax.set_title('Cross-Validation Results per Fold')
        ax.set_xticks(x + width)
        ax.set_xticklabels([f'Fold {i+1}' for i in range(n_folds)])
        ax.legend()
        ax.grid(alpha=0.3, axis='y')
        ax.set_ylim([0, 1])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"CV results saved to: {save_path}")

        plt.show()

    def generate_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
        output_dir: str = './evaluation_results'
    ):
        """
        Generate comprehensive evaluation report

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            output_dir: Directory to save results
        """
        os.makedirs(output_dir, exist_ok=True)

        print("\n" + "="*60)
        print("GENERATING EVALUATION REPORT")
        print("="*60)

        # Compute metrics
        metrics = self.compute_metrics(y_true, y_pred, y_pred_proba)

        # Save metrics to JSON
        metrics_path = os.path.join(output_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to: {metrics_path}")

        # Print summary
        print("\n" + "-"*60)
        print("OVERALL METRICS")
        print("-"*60)
        print(f"Accuracy:         {metrics['accuracy']:.4f}")
        print(f"Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"Recall (macro):    {metrics['recall_macro']:.4f}")
        print(f"F1-Score (macro):  {metrics['f1_macro']:.4f}")

        print("\n" + "-"*60)
        print("PER-CLASS METRICS")
        print("-"*60)
        for class_name, class_metrics in metrics['per_class_metrics'].items():
            print(f"\n{class_name}:")
            print(f"  Precision: {class_metrics['precision']:.4f}")
            print(f"  Recall:    {class_metrics['recall']:.4f}")
            print(f"  F1-Score:  {class_metrics['f1_score']:.4f}")
            print(f"  Support:   {class_metrics['support']}")

        # Generate visualizations
        print("\n" + "-"*60)
        print("GENERATING VISUALIZATIONS")
        print("-"*60)

        # Confusion matrix
        cm_path = os.path.join(output_dir, 'confusion_matrix.png')
        self.plot_confusion_matrix(y_true, y_pred, save_path=cm_path)

        # Classification report
        report_path = os.path.join(output_dir, 'classification_report.png')
        self.plot_classification_report(y_true, y_pred, save_path=report_path)

        # ROC curves
        if y_pred_proba is not None:
            roc_path = os.path.join(output_dir, 'roc_curves.png')
            self.plot_roc_curves(y_true, y_pred_proba, save_path=roc_path)

        print("\n" + "="*60)
        print("EVALUATION REPORT COMPLETE")
        print("="*60)

        return metrics


if __name__ == "__main__":
    # Test evaluation
    from data_loader import GaitDataLoader
    import tensorflow as tf

    data_dir = "/home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0"
    loader = GaitDataLoader(data_dir)

    class_names = loader.get_class_names()
    evaluator = GaitEvaluator(class_names)

    # Create dummy predictions for testing
    n_samples = 64
    n_classes = 4
    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = np.random.randint(0, n_classes, n_samples)
    y_pred_proba = np.random.rand(n_samples, n_classes)
    y_pred_proba = y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)

    # Generate report
    evaluator.generate_report(
        y_true, y_pred, y_pred_proba,
        output_dir='./test_evaluation'
    )
