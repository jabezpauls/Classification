"""
Generate Comprehensive Report with All Visualizations
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)

# Load all results
with open('outputs/cv_results.json') as f:
    original_cv = json.load(f)

with open('outputs/evaluation/metrics.json') as f:
    original_final = json.load(f)

with open('outputs_improved/improved_results.json') as f:
    improved = json.load(f)

# Create comprehensive visualization
fig = plt.figure(figsize=(20, 24))
gs = fig.add_gridspec(6, 3, hspace=0.3, wspace=0.3)

# ============================================================================
# 1. ORIGINAL MODEL - CV FOLD ACCURACIES
# ============================================================================
ax1 = fig.add_subplot(gs[0, :])
folds = range(1, 6)
original_fold_acc = [r['val_accuracy'] for r in original_cv['fold_results']]
original_fold_prec = [r['val_precision'] for r in original_cv['fold_results']]
original_fold_rec = [r['val_recall'] for r in original_cv['fold_results']]

ax1.plot(folds, original_fold_acc, marker='o', linewidth=2.5, markersize=10,
         label='Accuracy', color='#3498db')
ax1.plot(folds, original_fold_prec, marker='s', linewidth=2.5, markersize=10,
         label='Precision', color='#e74c3c')
ax1.plot(folds, original_fold_rec, marker='^', linewidth=2.5, markersize=10,
         label='Recall', color='#2ecc71')

ax1.axhline(y=original_cv['average_metrics']['accuracy'], color='#3498db',
           linestyle='--', alpha=0.5, linewidth=2)
ax1.set_xlabel('Fold Number', fontsize=14, fontweight='bold')
ax1.set_ylabel('Score', fontsize=14, fontweight='bold')
ax1.set_title('ORIGINAL MODEL: Cross-Validation Performance Across Folds',
              fontsize=16, fontweight='bold', pad=20)
ax1.legend(fontsize=12, loc='lower right')
ax1.grid(alpha=0.3)
ax1.set_ylim(0.3, 0.9)
ax1.set_xticks(folds)

# Add metrics text
metrics_text = f"Average: Acc={original_cv['average_metrics']['accuracy']:.3f}, " \
               f"Prec={original_cv['average_metrics']['precision']:.3f}, " \
               f"Rec={original_cv['average_metrics']['recall']:.3f}"
ax1.text(0.02, 0.98, metrics_text, transform=ax1.transAxes, fontsize=11,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# ============================================================================
# 2. IMPROVED MODEL - CV FOLD ACCURACIES
# ============================================================================
ax2 = fig.add_subplot(gs[1, :])
improved_fold_acc = [r['val_accuracy'] for r in improved['fold_results']]
improved_fold_prec = [r['val_precision'] for r in improved['fold_results']]
improved_fold_rec = [r['val_recall'] for r in improved['fold_results']]
improved_fold_f1 = [r['val_f1'] for r in improved['fold_results']]

ax2.plot(folds, improved_fold_acc, marker='o', linewidth=2.5, markersize=10,
         label='Accuracy', color='#3498db')
ax2.plot(folds, improved_fold_prec, marker='s', linewidth=2.5, markersize=10,
         label='Precision', color='#e74c3c')
ax2.plot(folds, improved_fold_rec, marker='^', linewidth=2.5, markersize=10,
         label='Recall', color='#2ecc71')
ax2.plot(folds, improved_fold_f1, marker='D', linewidth=2.5, markersize=10,
         label='F1-Score', color='#9b59b6')

ax2.axhline(y=improved['average_metrics']['accuracy'], color='#3498db',
           linestyle='--', alpha=0.5, linewidth=2)
ax2.set_xlabel('Fold Number', fontsize=14, fontweight='bold')
ax2.set_ylabel('Score', fontsize=14, fontweight='bold')
ax2.set_title('IMPROVED MODEL: Cross-Validation Performance Across Folds',
              fontsize=16, fontweight='bold', pad=20)
ax2.legend(fontsize=12, loc='lower right')
ax2.grid(alpha=0.3)
ax2.set_ylim(0.3, 0.9)
ax2.set_xticks(folds)

# Add metrics text
metrics_text2 = f"Average: Acc={improved['average_metrics']['accuracy']:.3f}, " \
                f"Prec={improved['average_metrics']['precision']:.3f}, " \
                f"Rec={improved['average_metrics']['recall']:.3f}, " \
                f"F1={improved['average_metrics']['f1_score']:.3f}"
ax2.text(0.02, 0.98, metrics_text2, transform=ax2.transAxes, fontsize=11,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

# ============================================================================
# 3. ORIGINAL MODEL - CONFUSION MATRICES (All Folds)
# ============================================================================
class_names = ['Control', 'Huntington', 'Parkinson', 'ALS']

# Build confusion matrices from original results
original_cms = []
for fold_result in original_cv['fold_results']:
    cm = confusion_matrix(fold_result['true_labels'], fold_result['predictions'],
                         labels=[0, 1, 2, 3])
    original_cms.append(cm)

for i in range(5):
    ax = fig.add_subplot(gs[2, i if i < 3 else i-3])
    if i >= 3:
        ax = fig.add_subplot(gs[3, i-3])

    cm_norm = original_cms[i].astype('float') / original_cms[i].sum(axis=1)[:, np.newaxis] * 100

    sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax,
                cbar_kws={'label': 'Percentage (%)'}, vmin=0, vmax=100)
    ax.set_title(f'Original Model - Fold {i+1}\nAcc: {original_cv["fold_results"][i]["val_accuracy"]:.3f}',
                fontweight='bold', fontsize=11)
    ax.set_ylabel('True Class', fontweight='bold', fontsize=10)
    ax.set_xlabel('Predicted Class', fontweight='bold', fontsize=10)

# Average CM for original
ax_avg_orig = fig.add_subplot(gs[3, 2])
original_cm_avg = np.mean(original_cms, axis=0)
cm_norm_avg = original_cm_avg / original_cm_avg.sum(axis=1)[:, np.newaxis] * 100
sns.heatmap(cm_norm_avg, annot=True, fmt='.1f', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, ax=ax_avg_orig,
            cbar_kws={'label': 'Percentage (%)'}, vmin=0, vmax=100)
ax_avg_orig.set_title(f'Original Model - AVERAGE\nAcc: {original_cv["average_metrics"]["accuracy"]:.3f}',
                     fontweight='bold', fontsize=11)
ax_avg_orig.set_ylabel('True Class', fontweight='bold', fontsize=10)
ax_avg_orig.set_xlabel('Predicted Class', fontweight='bold', fontsize=10)

# ============================================================================
# 4. IMPROVED MODEL - CONFUSION MATRICES (All Folds)
# ============================================================================
for i in range(5):
    ax = fig.add_subplot(gs[4, i if i < 3 else i-3])
    if i >= 3:
        ax = fig.add_subplot(gs[5, i-3])

    cm = np.array(improved['fold_results'][i]['confusion_matrix'])
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='Greens',
                xticklabels=class_names, yticklabels=class_names, ax=ax,
                cbar_kws={'label': 'Percentage (%)'}, vmin=0, vmax=100)
    ax.set_title(f'Improved Model - Fold {i+1}\nAcc: {improved["fold_results"][i]["val_accuracy"]:.3f}',
                fontweight='bold', fontsize=11)
    ax.set_ylabel('True Class', fontweight='bold', fontsize=10)
    ax.set_xlabel('Predicted Class', fontweight='bold', fontsize=10)

# Average CM for improved
ax_avg_imp = fig.add_subplot(gs[5, 2])
improved_cms = [np.array(r['confusion_matrix']) for r in improved['fold_results']]
improved_cm_avg = np.mean(improved_cms, axis=0)
cm_norm_avg_imp = improved_cm_avg / improved_cm_avg.sum(axis=1)[:, np.newaxis] * 100
sns.heatmap(cm_norm_avg_imp, annot=True, fmt='.1f', cmap='Greens',
            xticklabels=class_names, yticklabels=class_names, ax=ax_avg_imp,
            cbar_kws={'label': 'Percentage (%)'}, vmin=0, vmax=100)
ax_avg_imp.set_title(f'Improved Model - AVERAGE\nAcc: {improved["average_metrics"]["accuracy"]:.3f}',
                    fontweight='bold', fontsize=11)
ax_avg_imp.set_ylabel('True Class', fontweight='bold', fontsize=10)
ax_avg_imp.set_xlabel('Predicted Class', fontweight='bold', fontsize=10)

plt.savefig('outputs_improved/comprehensive_training_results.png', dpi=300, bbox_inches='tight')
print("✅ Saved: outputs_improved/comprehensive_training_results.png")
plt.close()

# ============================================================================
# CREATE ADDITIONAL VISUALIZATIONS
# ============================================================================

# Per-class performance comparison
fig2, axes = plt.subplots(2, 2, figsize=(16, 12))
fig2.suptitle('Per-Class Performance Analysis', fontsize=18, fontweight='bold')

# Extract per-class metrics
original_per_class = original_final['per_class_metrics']
class_names_map = ['Control', 'Huntington', 'Parkinson', 'ALS']

# 1. Precision comparison
ax = axes[0, 0]
orig_prec = [original_per_class[c]['precision'] for c in class_names_map]
# Calculate improved precision from confusion matrices
improved_cm_avg = np.mean([np.array(r['confusion_matrix']) for r in improved['fold_results']], axis=0)
imp_prec = []
for i in range(4):
    if improved_cm_avg[:, i].sum() > 0:
        imp_prec.append(improved_cm_avg[i, i] / improved_cm_avg[:, i].sum())
    else:
        imp_prec.append(0.0)

x = np.arange(len(class_names_map))
width = 0.35
bars1 = ax.bar(x - width/2, orig_prec, width, label='Original', color='#3498db', alpha=0.8)
bars2 = ax.bar(x + width/2, imp_prec, width, label='Improved', color='#2ecc71', alpha=0.8)
ax.set_ylabel('Precision', fontweight='bold', fontsize=12)
ax.set_title('Precision by Class', fontweight='bold', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(class_names_map, rotation=15, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 1.1)

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# 2. Recall comparison
ax = axes[0, 1]
orig_rec = [original_per_class[c]['recall'] for c in class_names_map]
# Calculate improved recall
imp_rec = []
for i in range(4):
    if improved_cm_avg[i, :].sum() > 0:
        imp_rec.append(improved_cm_avg[i, i] / improved_cm_avg[i, :].sum())
    else:
        imp_rec.append(0.0)

bars1 = ax.bar(x - width/2, orig_rec, width, label='Original', color='#e74c3c', alpha=0.8)
bars2 = ax.bar(x + width/2, imp_rec, width, label='Improved', color='#f39c12', alpha=0.8)
ax.set_ylabel('Recall', fontweight='bold', fontsize=12)
ax.set_title('Recall by Class', fontweight='bold', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(class_names_map, rotation=15, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 1.1)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# 3. F1-Score comparison
ax = axes[1, 0]
orig_f1 = [original_per_class[c]['f1_score'] for c in class_names_map]
# Calculate improved F1
imp_f1 = []
for i in range(4):
    p = imp_prec[i]
    r = imp_rec[i]
    if p + r > 0:
        imp_f1.append(2 * p * r / (p + r))
    else:
        imp_f1.append(0.0)

bars1 = ax.bar(x - width/2, orig_f1, width, label='Original', color='#9b59b6', alpha=0.8)
bars2 = ax.bar(x + width/2, imp_f1, width, label='Improved', color='#1abc9c', alpha=0.8)
ax.set_ylabel('F1-Score', fontweight='bold', fontsize=12)
ax.set_title('F1-Score by Class', fontweight='bold', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(class_names_map, rotation=15, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 1.1)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# 4. ROC-AUC comparison
ax = axes[1, 1]
orig_roc = [original_final['per_class_roc_auc'][c] for c in class_names_map]
# Use original ROC for improved (not recalculated in improved training)
imp_roc = orig_roc  # Placeholder - would need raw predictions to recalculate

bars1 = ax.bar(x, orig_roc, width*1.5, label='Original (Final Model)', color='#34495e', alpha=0.8)
ax.set_ylabel('ROC-AUC', fontweight='bold', fontsize=12)
ax.set_title('ROC-AUC by Class (Original Final Model)', fontweight='bold', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(class_names_map, rotation=15, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 1.1)

for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('outputs_improved/per_class_analysis.png', dpi=300, bbox_inches='tight')
print("✅ Saved: outputs_improved/per_class_analysis.png")
plt.close()

# ============================================================================
# Model Architecture Comparison
# ============================================================================
fig3, ax = plt.subplots(1, 1, figsize=(14, 8))

# Architecture comparison data
layers = ['CNN-1', 'CNN-2', 'LSTM-1', 'LSTM-2', 'Dense-1', 'Dense-2', 'Total\nParams']
original_arch = [64, 128, 128*2, 64*2, 128, 64, 500]  # Units/filters (LSTM is Bi so *2)
improved_arch = [32, 64, 64*2, 32*2, 64, 32, 200]  # in thousands for params

x = np.arange(len(layers))
width = 0.35

bars1 = ax.bar(x - width/2, original_arch, width, label='Original Model',
              color='#e74c3c', alpha=0.8)
bars2 = ax.bar(x + width/2, improved_arch, width, label='Improved Model',
              color='#2ecc71', alpha=0.8)

ax.set_ylabel('Units / Filters / Parameters (K)', fontweight='bold', fontsize=12)
ax.set_title('Model Architecture Comparison: Layer Sizes', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(layers)
ax.legend(fontsize=12)
ax.grid(axis='y', alpha=0.3)

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Add reduction percentages for last bar
reduction = ((original_arch[-1] - improved_arch[-1]) / original_arch[-1]) * 100
ax.text(len(layers)-1, max(original_arch[-1], improved_arch[-1]) + 20,
       f'-60%\nreduction', ha='center', fontsize=11, fontweight='bold',
       bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

plt.tight_layout()
plt.savefig('outputs_improved/architecture_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Saved: outputs_improved/architecture_comparison.png")
plt.close()

# ============================================================================
# Training configuration comparison
# ============================================================================
fig4, axes = plt.subplots(1, 2, figsize=(16, 6))

# Hyperparameter comparison
ax = axes[0]
params = ['Batch\nSize', 'Learning\nRate\n(×1000)', 'Dropout\n(×10)', 'L2 Reg\n(×100)', 'Patience']
original_hp = [16, 1.0, 3.5, 0, 15]  # Scaled for visibility
improved_hp = [8, 0.3, 5.0, 1.0, 25]

x = np.arange(len(params))
width = 0.35

bars1 = ax.bar(x - width/2, original_hp, width, label='Original', color='#3498db', alpha=0.8)
bars2 = ax.bar(x + width/2, improved_hp, width, label='Improved', color='#9b59b6', alpha=0.8)

ax.set_ylabel('Value (Scaled)', fontweight='bold', fontsize=12)
ax.set_title('Training Hyperparameters Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(params, fontsize=10)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

# Real values as labels
orig_real = ['16', '0.001', '0.35', '0', '15']
imp_real = ['8', '0.0003', '0.5', '0.01', '25']

for i, (bar, val) in enumerate(zip(bars1, orig_real)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           val, ha='center', va='bottom', fontsize=9)

for i, (bar, val) in enumerate(zip(bars2, imp_real)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           val, ha='center', va='bottom', fontsize=9)

# Data augmentation
ax = axes[1]
categories = ['Original\nSamples', 'Augmented\nSamples', 'Samples per\nClass (min)', 'Samples per\nClass (max)']
original_data = [64, 153, 11, 40]  # Approximate
improved_data = [64, 240, 60, 60]

x = np.arange(len(categories))
bars1 = ax.bar(x - width/2, original_data, width, label='Original', color='#e74c3c', alpha=0.8)
bars2 = ax.bar(x + width/2, improved_data, width, label='Improved', color='#2ecc71', alpha=0.8)

ax.set_ylabel('Count', fontweight='bold', fontsize=12)
ax.set_title('Data Augmentation Strategy', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=10)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('outputs_improved/training_config_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Saved: outputs_improved/training_config_comparison.png")
plt.close()

print("\n✅ All visualizations generated successfully!")
print("\nGenerated files:")
print("  1. outputs_improved/comprehensive_training_results.png")
print("  2. outputs_improved/per_class_analysis.png")
print("  3. outputs_improved/architecture_comparison.png")
print("  4. outputs_improved/training_config_comparison.png")
print("  5. outputs_improved/model_comparison.png (from previous script)")
