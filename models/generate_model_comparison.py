#!/usr/bin/env python3
"""
Model Comparison - Generate comparison graphs for all 5 models
===============================================================
Compares: MLP (Baseline), Autoencoder, GAN, Transformer, Transfer Learning, LSTM
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(r"C:\Users\BALU\OneDrive\Desktop\dipression detection")
COMPARISON_DIR = BASE_DIR / "results_comparison"
COMPARISON_DIR.mkdir(exist_ok=True)

# ============================================================================
# LOAD ALL MODEL METRICS
# ============================================================================
models = {
    "MLP (Baseline)": BASE_DIR / "results_FINAL" / "metrics.json",
    "Autoencoder": BASE_DIR / "results_autoencoder" / "metrics.json",
    "GAN": BASE_DIR / "results_gan" / "metrics.json",
    "Transformer": BASE_DIR / "results_transformer" / "metrics.json",
    "Transfer Learning": BASE_DIR / "results_transfer_learning" / "metrics.json",
    "LSTM": BASE_DIR / "results_lstm" / "metrics.json",
}

all_metrics = {}
for name, path in models.items():
    if path.exists():
        with open(path) as f:
            all_metrics[name] = json.load(f)
        print(f"[OK] Loaded: {name}")
    else:
        print(f"[SKIP] Not found: {name}")

print(f"\nLoaded {len(all_metrics)} models for comparison")

# ============================================================================
# 1. ACCURACY COMPARISON BAR CHART
# ============================================================================
model_names = list(all_metrics.keys())
accuracies = [all_metrics[m]['accuracy'] * 100 for m in model_names]
colors = ['#3b82f6', '#8b5cf6', '#f59e0b', '#a855f7', '#22c55e', '#ef4444']

fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.bar(model_names, accuracies, color=colors[:len(model_names)], edgecolor='white', linewidth=1.5)
ax.set_ylabel('Accuracy (%)', fontsize=13)
ax.set_title('Model Comparison - Test Accuracy', fontsize=15, fontweight='bold')
ax.set_ylim(0, 100)
ax.grid(True, alpha=0.3, axis='y')

for bar, acc in zip(bars, accuracies):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
            f'{acc:.1f}%', ha='center', fontsize=12, fontweight='bold')

plt.xticks(rotation=15, fontsize=11)
plt.tight_layout()
plt.savefig(COMPARISON_DIR / 'accuracy_comparison.png', dpi=300)
plt.close()
print("[OK] Accuracy comparison saved")

# ============================================================================
# 2. ALL 7 METRICS GROUPED BAR CHART
# ============================================================================
metric_keys = ['accuracy', 'f1_score', 'precision', 'recall', 'specificity', 'auc_roc', 'average_precision']
metric_labels = ['Accuracy', 'F1 Score', 'Precision', 'Recall', 'Specificity', 'AUC-ROC', 'Avg Precision']

x = np.arange(len(metric_labels))
width = 0.13
fig, ax = plt.subplots(figsize=(16, 8))

for i, (name, metrics) in enumerate(all_metrics.items()):
    values = [metrics[k] for k in metric_keys]
    offset = (i - len(all_metrics)/2 + 0.5) * width
    bars = ax.bar(x + offset, values, width, label=name, color=colors[i], alpha=0.85)

ax.set_ylabel('Score', fontsize=13)
ax.set_title('Model Comparison - All 7 Performance Metrics', fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metric_labels, fontsize=11)
ax.legend(fontsize=10, loc='upper right')
ax.set_ylim(0, 1.15)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(COMPARISON_DIR / 'all_metrics_comparison.png', dpi=300)
plt.close()
print("[OK] All metrics comparison saved")

# ============================================================================
# 3. RADAR CHART
# ============================================================================
angles = np.linspace(0, 2 * np.pi, len(metric_keys), endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

for i, (name, metrics) in enumerate(all_metrics.items()):
    values = [metrics[k] for k in metric_keys]
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=name, color=colors[i], alpha=0.8)
    ax.fill(angles, values, alpha=0.1, color=colors[i])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(metric_labels, fontsize=10)
ax.set_ylim(0, 1)
ax.set_title('Model Comparison - Radar Chart', fontsize=15, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
plt.tight_layout()
plt.savefig(COMPARISON_DIR / 'radar_comparison.png', dpi=300)
plt.close()
print("[OK] Radar chart saved")

# ============================================================================
# 4. HEATMAP OF ALL METRICS
# ============================================================================
data = []
for name, metrics in all_metrics.items():
    row = [metrics[k] for k in metric_keys]
    data.append(row)

df = pd.DataFrame(data, index=list(all_metrics.keys()), columns=metric_labels)

fig, ax = plt.subplots(figsize=(14, 7))
sns.heatmap(df, annot=True, fmt='.3f', cmap='YlGnBu', ax=ax,
            linewidths=1, linecolor='white', vmin=0.4, vmax=1.0)
ax.set_title('Model Comparison - Performance Heatmap', fontsize=15, fontweight='bold')
ax.set_ylabel('Model', fontsize=12)
ax.set_xlabel('Metric', fontsize=12)
plt.tight_layout()
plt.savefig(COMPARISON_DIR / 'heatmap_comparison.png', dpi=300)
plt.close()
print("[OK] Heatmap saved")

# ============================================================================
# 5. AUC-ROC COMPARISON
# ============================================================================
auc_values = [all_metrics[m]['auc_roc'] for m in model_names]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(model_names, auc_values, color=colors[:len(model_names)], edgecolor='white', height=0.6)
ax.set_xlabel('AUC-ROC Score', fontsize=13)
ax.set_title('Model Comparison - AUC-ROC Scores', fontsize=15, fontweight='bold')
ax.set_xlim(0, 1)
ax.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Random (0.5)')
ax.grid(True, alpha=0.3, axis='x')

for bar, val in zip(bars, auc_values):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=12, fontweight='bold')

ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(COMPARISON_DIR / 'auc_roc_comparison.png', dpi=300)
plt.close()
print("[OK] AUC-ROC comparison saved")

# ============================================================================
# 6. BEST MODEL SUMMARY
# ============================================================================
# Find best model for each metric
best_models = {}
for key, label in zip(metric_keys, metric_labels):
    best_name = max(all_metrics, key=lambda m: all_metrics[m][key])
    best_val = all_metrics[best_name][key]
    best_models[label] = {'model': best_name, 'value': best_val}

# Save combined comparison metrics
comparison_data = {
    "models": {},
    "best_per_metric": best_models,
    "ranking_by_accuracy": sorted(
        [(name, m['accuracy']) for name, m in all_metrics.items()],
        key=lambda x: x[1], reverse=True
    )
}

for name, metrics in all_metrics.items():
    comparison_data["models"][name] = {
        k: metrics[k] for k in metric_keys
    }
    comparison_data["models"][name]["architecture"] = metrics.get("architecture", "N/A")
    comparison_data["models"][name]["epochs"] = metrics.get("epochs", "N/A")

with open(COMPARISON_DIR / 'comparison_results.json', 'w') as f:
    json.dump(comparison_data, f, indent=2)

# ============================================================================
# PRINT SUMMARY
# ============================================================================
print(f"\n{'='*70}")
print("MODEL COMPARISON SUMMARY")
print(f"{'='*70}")
print(f"\n{'Model':<22} {'Accuracy':>10} {'F1':>8} {'AUC-ROC':>10} {'Epochs':>8}")
print("-" * 60)

for name, metrics in sorted(all_metrics.items(), key=lambda x: x[1]['accuracy'], reverse=True):
    print(f"{name:<22} {metrics['accuracy']*100:>9.2f}% {metrics['f1_score']:>8.4f} {metrics['auc_roc']:>10.4f} {metrics.get('epochs', 'N/A'):>8}")

print(f"\n{'='*70}")
print("BEST MODEL PER METRIC:")
print(f"{'='*70}")
for label, info in best_models.items():
    print(f"  {label:<20}: {info['model']} ({info['value']:.4f})")

print(f"\n[OK] All comparison results saved to: {COMPARISON_DIR}")
