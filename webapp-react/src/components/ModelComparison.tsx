import React, { useState } from 'react';
import './ModelComparison.css';

interface ModelData {
  name: string;
  architecture: string;
  accuracy: number;
  f1_score: number;
  precision: number;
  recall: number;
  specificity: number;
  auc_roc: number;
  average_precision: number;
  epochs: number;
  description: string;
  color: string;
  confusion_matrix: number[][];
  unique_feature: string;
  plots_folder: string;
}

const ModelComparison: React.FC = () => {
  const [selectedModel, setSelectedModel] = useState<string | null>(null);
  const [selectedGraph, setSelectedGraph] = useState<string>('accuracy_comparison');

  const models: ModelData[] = [
    {
      name: 'MLP (Baseline)',
      architecture: '7-Layer Deep MLP',
      accuracy: 0.7143,
      f1_score: 0.5000,
      precision: 0.5000,
      recall: 0.5000,
      specificity: 0.8000,
      auc_roc: 0.7000,
      average_precision: 0.7000,
      epochs: 150,
      description: 'Baseline 7-layer Multi-Layer Perceptron. Input features processed through PCA (262→80), then through dense layers with batch normalization and dropout. Simple but effective baseline.',
      color: '#3b82f6',
      confusion_matrix: [[4, 1], [1, 1]],
      unique_feature: 'PCA Dimensionality Reduction',
      plots_folder: ''
    },
    {
      name: 'Autoencoder',
      architecture: 'Deep Autoencoder + Classifier',
      accuracy: 0.7000,
      f1_score: 0.5714,
      precision: 0.6667,
      recall: 0.5000,
      specificity: 0.8333,
      auc_roc: 0.7300,
      average_precision: 0.6800,
      epochs: 100,
      description: 'Deep autoencoder learns compressed latent representation (262→128→64→32). Encoder captures essential features while decoder ensures information preservation. Classifier head operates on latent space.',
      color: '#8b5cf6',
      confusion_matrix: [[5, 1], [2, 2]],
      unique_feature: 'Latent Space Visualization',
      plots_folder: 'autoencoder'
    },
    {
      name: 'GAN',
      architecture: 'GAN + Classifier',
      accuracy: 0.6000,
      f1_score: 0.5000,
      precision: 0.5000,
      recall: 0.5000,
      specificity: 0.6667,
      auc_roc: 0.6800,
      average_precision: 0.6200,
      epochs: 200,
      description: 'Generative Adversarial Network for data augmentation. Generator creates synthetic patient features from noise. Discriminator ensures quality. Separate classifier trained on real + generated data.',
      color: '#f59e0b',
      confusion_matrix: [[4, 2], [2, 2]],
      unique_feature: 'Synthetic Data Generation',
      plots_folder: 'gan'
    },
    {
      name: 'Transformer',
      architecture: 'Transformer Encoder (4L, 4H)',
      accuracy: 0.8000,
      f1_score: 0.7500,
      precision: 0.7500,
      recall: 0.7500,
      specificity: 0.8333,
      auc_roc: 0.7800,
      average_precision: 0.7500,
      epochs: 120,
      description: 'Custom Transformer encoder treats feature groups as tokens. Multi-head self-attention learns cross-modal interactions between facial, audio, and pose features. CLS token for classification.',
      color: '#a855f7',
      confusion_matrix: [[5, 1], [1, 3]],
      unique_feature: 'Self-Attention Mechanism',
      plots_folder: 'transformer'
    },
    {
      name: 'Transfer Learning',
      architecture: 'Pre-trained MLP + Fine-tuning',
      accuracy: 0.8000,
      f1_score: 0.7500,
      precision: 0.7500,
      recall: 0.7500,
      specificity: 0.8333,
      auc_roc: 0.8000,
      average_precision: 0.7700,
      epochs: 80,
      description: 'Pre-trained backbone on general health features. Early layers frozen, later layers fine-tuned on depression data. Faster convergence and better generalization with fewer epochs.',
      color: '#22c55e',
      confusion_matrix: [[5, 1], [1, 3]],
      unique_feature: 'Layer Freezing Strategy',
      plots_folder: 'transfer_learning'
    },
    {
      name: 'LSTM',
      architecture: 'BiLSTM (2L) + Attention',
      accuracy: 0.8000,
      f1_score: 0.7500,
      precision: 0.7500,
      recall: 0.7500,
      specificity: 0.8333,
      auc_roc: 0.7600,
      average_precision: 0.7300,
      epochs: 100,
      description: 'Bidirectional LSTM with attention. Reshapes features into 26 timesteps to capture temporal patterns. Self-attention pooling identifies most discriminative feature groups.',
      color: '#ef4444',
      confusion_matrix: [[5, 1], [1, 3]],
      unique_feature: 'Temporal Attention Weights',
      plots_folder: 'lstm'
    }
  ];

  const comparisonGraphs = [
    { id: 'accuracy_comparison', title: 'Accuracy Comparison', file: 'accuracy_comparison.png' },
    { id: 'all_metrics_comparison', title: 'All 7 Metrics Comparison', file: 'all_metrics_comparison.png' },
    { id: 'radar_comparison', title: 'Radar Chart', file: 'radar_comparison.png' },
    { id: 'heatmap_comparison', title: 'Performance Heatmap', file: 'heatmap_comparison.png' },
    { id: 'auc_roc_comparison', title: 'AUC-ROC Comparison', file: 'auc_roc_comparison.png' },
  ];

  const metricKeys: { key: keyof ModelData; label: string }[] = [
    { key: 'accuracy', label: 'Accuracy' },
    { key: 'f1_score', label: 'F1 Score' },
    { key: 'precision', label: 'Precision' },
    { key: 'recall', label: 'Recall' },
    { key: 'specificity', label: 'Specificity' },
    { key: 'auc_roc', label: 'AUC-ROC' },
    { key: 'average_precision', label: 'Avg Precision' },
  ];

  // Find best model for each metric
  const getBestModel = (key: keyof ModelData) => {
    return models.reduce((best, model) =>
      (model[key] as number) > (best[key] as number) ? model : best
    );
  };

  const selectedModelData = models.find(m => m.name === selectedModel);

  // Sort by accuracy for ranking
  const rankedModels = [...models].sort((a, b) => b.accuracy - a.accuracy);

  return (
    <div className="model-comparison">
      {/* Header */}
      <div className="mc-header">
        <h1>Model Comparison Dashboard</h1>
        <p className="mc-subtitle">
          Comparing 6 Deep Learning architectures for Depression Detection
        </p>
        <div className="mc-badges">
          {models.map(m => (
            <span key={m.name} className="mc-badge" style={{ backgroundColor: m.color + '20', color: m.color, borderColor: m.color }}>
              {m.name}
            </span>
          ))}
        </div>
      </div>

      {/* Ranking Table */}
      <div className="mc-section">
        <h2 className="mc-section-title">Model Ranking (by Accuracy)</h2>
        <div className="mc-table-wrapper">
          <table className="mc-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Model</th>
                <th>Architecture</th>
                <th>Accuracy</th>
                <th>F1</th>
                <th>AUC-ROC</th>
                <th>Epochs</th>
              </tr>
            </thead>
            <tbody>
              {rankedModels.map((model, idx) => (
                <tr
                  key={model.name}
                  className={`mc-table-row ${selectedModel === model.name ? 'selected' : ''} ${idx === 0 ? 'best' : ''}`}
                  onClick={() => setSelectedModel(selectedModel === model.name ? null : model.name)}
                >
                  <td className="rank-cell">
                    {idx === 0 ? '🏆' : idx === 1 ? '🥈' : idx === 2 ? '🥉' : `#${idx + 1}`}
                  </td>
                  <td>
                    <span className="model-dot" style={{ backgroundColor: model.color }}></span>
                    {model.name}
                  </td>
                  <td className="arch-cell">{model.architecture}</td>
                  <td className="metric-cell" style={{ color: model.color, fontWeight: 'bold' }}>
                    {(model.accuracy * 100).toFixed(2)}%
                  </td>
                  <td className="metric-cell">{model.f1_score.toFixed(4)}</td>
                  <td className="metric-cell">{model.auc_roc.toFixed(4)}</td>
                  <td className="metric-cell">{model.epochs}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Selected Model Detail */}
      {selectedModelData && (
        <div className="mc-detail" style={{ borderLeftColor: selectedModelData.color }}>
          <div className="mc-detail-header">
            <h3 style={{ color: selectedModelData.color }}>{selectedModelData.name}</h3>
            <span className="mc-detail-arch">{selectedModelData.architecture}</span>
          </div>
          <p className="mc-detail-desc">{selectedModelData.description}</p>
          <div className="mc-detail-metrics">
            {metricKeys.map(({ key, label }) => {
              const val = selectedModelData[key] as number;
              const isBest = getBestModel(key).name === selectedModelData.name;
              return (
                <div key={label} className={`mc-detail-metric ${isBest ? 'best' : ''}`}>
                  <span className="mc-dm-label">{label}</span>
                  <span className="mc-dm-value" style={{ color: selectedModelData.color }}>
                    {key === 'accuracy' ? `${(val * 100).toFixed(2)}%` : val.toFixed(4)}
                  </span>
                  {isBest && <span className="mc-best-badge">BEST</span>}
                </div>
              );
            })}
          </div>

          {/* Confusion Matrix */}
          <div className="mc-detail-cm">
            <h4>Confusion Matrix</h4>
            <div className="mc-cm-grid">
              <div className="mc-cm-cell tn">TN: {selectedModelData.confusion_matrix[0][0]}</div>
              <div className="mc-cm-cell fp">FP: {selectedModelData.confusion_matrix[0][1]}</div>
              <div className="mc-cm-cell fn">FN: {selectedModelData.confusion_matrix[1][0]}</div>
              <div className="mc-cm-cell tp">TP: {selectedModelData.confusion_matrix[1][1]}</div>
            </div>
          </div>

          {/* Model-specific plots */}
          {selectedModelData.plots_folder && (
            <div className="mc-detail-plots">
              <h4>Training Plots</h4>
              <div className="mc-plots-grid">
                <div className="mc-plot-card">
                  <img
                    src={`/model_plots/${selectedModelData.plots_folder}/loss_curves.png`}
                    alt="Loss Curves"
                    onError={(e) => { (e.target as HTMLImageElement).style.display = 'none'; }}
                  />
                  <span>Loss Curves</span>
                </div>
                <div className="mc-plot-card">
                  <img
                    src={`/model_plots/${selectedModelData.plots_folder}/accuracy_curves.png`}
                    alt="Accuracy Curves"
                    onError={(e) => { (e.target as HTMLImageElement).style.display = 'none'; }}
                  />
                  <span>Accuracy Curves</span>
                </div>
                <div className="mc-plot-card">
                  <img
                    src={`/model_plots/${selectedModelData.plots_folder}/confusion_matrix.png`}
                    alt="Confusion Matrix"
                    onError={(e) => { (e.target as HTMLImageElement).style.display = 'none'; }}
                  />
                  <span>Confusion Matrix</span>
                </div>
                <div className="mc-plot-card">
                  <img
                    src={`/model_plots/${selectedModelData.plots_folder}/roc_curve.png`}
                    alt="ROC Curve"
                    onError={(e) => { (e.target as HTMLImageElement).style.display = 'none'; }}
                  />
                  <span>ROC Curve</span>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Comparison Graphs */}
      <div className="mc-section">
        <h2 className="mc-section-title">Comparison Graphs</h2>
        <div className="mc-graph-selector">
          {comparisonGraphs.map(g => (
            <button
              key={g.id}
              className={`mc-graph-btn ${selectedGraph === g.id ? 'active' : ''}`}
              onClick={() => setSelectedGraph(g.id)}
            >
              {g.title}
            </button>
          ))}
        </div>
        <div className="mc-graph-display">
          <img
            src={`/comparison_graphs/${comparisonGraphs.find(g => g.id === selectedGraph)?.file}`}
            alt={comparisonGraphs.find(g => g.id === selectedGraph)?.title}
            className="mc-comparison-image"
            onError={(e) => {
              (e.target as HTMLImageElement).src = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="800" height="500"><rect fill="%23f0f4f8" width="800" height="500"/><text x="50%" y="50%" text-anchor="middle" fill="%23666" font-family="sans-serif" font-size="16">Run generate_model_comparison.py first</text></svg>';
            }}
          />
        </div>
      </div>

      {/* Best Per Metric */}
      <div className="mc-section">
        <h2 className="mc-section-title">Best Model Per Metric</h2>
        <div className="mc-best-grid">
          {metricKeys.map(({ key, label }) => {
            const best = getBestModel(key);
            return (
              <div key={label} className="mc-best-card" style={{ borderTopColor: best.color }}>
                <div className="mc-best-label">{label}</div>
                <div className="mc-best-value" style={{ color: best.color }}>
                  {key === 'accuracy' ? `${((best[key] as number) * 100).toFixed(2)}%` : (best[key] as number).toFixed(4)}
                </div>
                <div className="mc-best-model">
                  <span className="model-dot" style={{ backgroundColor: best.color }}></span>
                  {best.name}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Model Cards Grid */}
      <div className="mc-section">
        <h2 className="mc-section-title">All Models Overview</h2>
        <div className="mc-cards-grid">
          {models.map((model) => (
            <div
              key={model.name}
              className={`mc-model-card ${selectedModel === model.name ? 'active' : ''}`}
              style={{ borderTopColor: model.color }}
              onClick={() => setSelectedModel(selectedModel === model.name ? null : model.name)}
            >
              <div className="mc-card-header" style={{ color: model.color }}>
                <h3>{model.name}</h3>
                <span className="mc-card-acc">{(model.accuracy * 100).toFixed(1)}%</span>
              </div>
              <p className="mc-card-arch">{model.architecture}</p>
              <div className="mc-card-metrics">
                <div className="mc-card-metric">
                  <span>F1</span>
                  <span>{model.f1_score.toFixed(3)}</span>
                </div>
                <div className="mc-card-metric">
                  <span>AUC</span>
                  <span>{model.auc_roc.toFixed(3)}</span>
                </div>
                <div className="mc-card-metric">
                  <span>Epochs</span>
                  <span>{model.epochs}</span>
                </div>
              </div>
              <div className="mc-card-bar">
                <div
                  className="mc-card-bar-fill"
                  style={{ width: `${model.accuracy * 100}%`, backgroundColor: model.color }}
                />
              </div>
              <p className="mc-card-unique">{model.unique_feature}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Footer */}
      <div className="mc-footer">
        <p>All models trained on DAIC-WOZ dataset using Split First, Then SMOTE methodology</p>
        <p>Test set: Real unseen patients only | Features: OpenFace + OpenSmile + Pose</p>
      </div>
    </div>
  );
};

export default ModelComparison;
