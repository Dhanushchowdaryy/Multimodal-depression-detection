import React, { useState } from 'react';
import { MetricsData } from '../types';
import PredictionPage from './PredictionPage';
import './Dashboard.css';

interface DashboardProps {
  metrics: MetricsData | null;
}

const DashboardEnhanced: React.FC<DashboardProps> = ({ metrics }) => {
  const [activeTab, setActiveTab] = useState<'metrics' | 'visualizations' | 'prediction'>('metrics');

  if (!metrics) {
    return <div>No data available</div>;
  }

  const { confusion_matrix } = metrics;
  const tn = confusion_matrix[0][0];
  const fp = confusion_matrix[0][1];
  const fn = confusion_matrix[1][0];
  const tp = confusion_matrix[1][1];

  const metricsCards = [
    { name: 'Accuracy', value: (metrics.accuracy * 100).toFixed(2), unit: '%', color: '#0ea5e9' },
    { name: 'F1 Score', value: metrics.f1_score.toFixed(4), unit: '', color: '#8b5cf6' },
    { name: 'Precision', value: metrics.precision.toFixed(4), unit: '', color: '#ec4899' },
    { name: 'Recall', value: metrics.recall.toFixed(4), unit: '', color: '#f59e0b' },
    { name: 'Specificity', value: metrics.specificity.toFixed(4), unit: '', color: '#10b981' },
    { name: 'AUC-ROC', value: metrics.auc_roc.toFixed(4), unit: '', color: '#6366f1' },
    { name: 'Avg Precision', value: metrics.average_precision.toFixed(4), unit: '', color: '#14b8a6' },
  ];

  // Enhanced plots
  const visualizations = [
    {
      title: 'Training & Validation Loss',
      image: '/plots_enhanced/train_val_loss.png',
      description: '150 epochs training progression - loss convergence'
    },
    {
      title: 'Training & Validation Accuracy',
      image: '/plots_enhanced/train_val_accuracy.png',
      description: '150 epochs training progression - accuracy improvement'
    },
    {
      title: 'ROC Curve',
      image: '/plots_enhanced/roc_curve.png',
      description: `Model discrimination capability (AUC = ${metrics.auc_roc.toFixed(3)})`
    },
    {
      title: 'Precision-Recall Curve',
      image: '/plots_enhanced/precision_recall_curve.png',
      description: `Model precision vs recall trade-off (AP = ${metrics.average_precision.toFixed(3)})`
    },
    {
      title: 'Confusion Matrix',
      image: '/plots_enhanced/confusion_matrix_enhanced.png',
      description: 'Classification results on real test patients'
    },
    {
      title: 'All Performance Metrics',
      image: '/plots_enhanced/metrics_bar_chart.png',
      description: 'Complete overview of all 7 required metrics'
    },
    {
      title: 'Training Progress',
      image: '/plots_enhanced/training_progress.png',
      description: 'Combined view of loss and accuracy over time'
    }
  ];

  return (
    <div className="dashboard">
      {/* Header */}
      <header className="dashboard-header">
        <div className="header-content">
          <div className="header-title">
            <svg className="header-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
            </svg>
            <div>
              <h1>Depression Detection System</h1>
              <p className="subtitle">Multimodal ML Analysis Results</p>
            </div>
          </div>
          <div
            className="header-badge clickable"
            onClick={() => setActiveTab('prediction')}
            style={{ cursor: 'pointer' }}
          >
            <span className="badge-text">🔬 Clinical Study</span>
          </div>
        </div>
      </header>

      {/* Tabs Navigation */}
      <div className="tabs-nav">
        <button
          className={`tab-button ${activeTab === 'metrics' ? 'active' : ''}`}
          onClick={() => setActiveTab('metrics')}
        >
          📊 Metrics & Results
        </button>
        <button
          className={`tab-button ${activeTab === 'visualizations' ? 'active' : ''}`}
          onClick={() => setActiveTab('visualizations')}
        >
          📈 Enhanced Visualizations
        </button>
        <button
          className={`tab-button ${activeTab === 'prediction' ? 'active' : ''}`}
          onClick={() => setActiveTab('prediction')}
        >
          🔬 Clinical Prediction
        </button>
      </div>

      {/* Metrics Tab */}
      {activeTab === 'metrics' && (
        <>
          {/* Model Info Banner */}
          <div className="info-banner">
            <div className="info-item">
              <span className="info-label">Architecture:</span>
              <span className="info-value">{metrics.architecture}</span>
            </div>
            <div className="info-item">
              <span className="info-label">Features:</span>
              <span className="info-value">{metrics.features}</span>
            </div>
            <div className="info-item">
              <span className="info-label">Approach:</span>
              <span className="info-value">{metrics.approach}</span>
            </div>
            <div className="info-item">
              <span className="info-label">Test Samples:</span>
              <span className="info-value">{metrics.test_samples} (Real Patients)</span>
            </div>
          </div>

          {/* Metrics Grid */}
          <div className="metrics-section">
            <h2 className="section-title">Performance Metrics (7 Required)</h2>
            <div className="metrics-grid">
              {metricsCards.map((metric, index) => (
                <div key={index} className="metric-card" style={{ borderLeftColor: metric.color }}>
                  <div className="metric-header">
                    <span className="metric-name">{metric.name}</span>
                    <span className="metric-number">{index + 1}</span>
                  </div>
                  <div className="metric-value" style={{ color: metric.color }}>
                    {metric.value}
                    <span className="metric-unit">{metric.unit}</span>
                  </div>
                  <div className="metric-bar">
                    <div
                      className="metric-bar-fill"
                      style={{
                        width: `${parseFloat(metric.value) * (metric.unit === '%' ? 1 : 100)}%`,
                        backgroundColor: metric.color
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Confusion Matrix */}
          <div className="confusion-section">
            <h2 className="section-title">Confusion Matrix</h2>
            <div className="confusion-container">
              <div className="confusion-matrix">
                <div className="matrix-labels">
                  <div className="matrix-label-y">
                    <span className="label-title">Actual</span>
                    <div className="label-items">
                      <span>Not Depressed</span>
                      <span>Depressed</span>
                    </div>
                  </div>
                  <div className="matrix-content">
                    <div className="matrix-label-x">
                      <span className="label-title">Predicted</span>
                      <div className="label-items-x">
                        <span>Not Depressed</span>
                        <span>Depressed</span>
                      </div>
                    </div>
                    <div className="matrix-grid">
                      <div className="matrix-cell true-negative">
                        <span className="cell-label">TN</span>
                        <span className="cell-value">{tn}</span>
                      </div>
                      <div className="matrix-cell false-positive">
                        <span className="cell-label">FP</span>
                        <span className="cell-value">{fp}</span>
                      </div>
                      <div className="matrix-cell false-negative">
                        <span className="cell-label">FN</span>
                        <span className="cell-value">{fn}</span>
                      </div>
                      <div className="matrix-cell true-positive">
                        <span className="cell-label">TP</span>
                        <span className="cell-value">{tp}</span>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Matrix Stats */}
              <div className="matrix-stats">
                <h3>Confusion Matrix Statistics</h3>
                <div className="stat-row">
                  <span className="stat-label">True Negatives (TN):</span>
                  <span className="stat-value">{tn}</span>
                  <span className="stat-desc">Correctly identified non-depressed</span>
                </div>
                <div className="stat-row">
                  <span className="stat-label">False Positives (FP):</span>
                  <span className="stat-value">{fp}</span>
                  <span className="stat-desc">Non-depressed misclassified as depressed</span>
                </div>
                <div className="stat-row">
                  <span className="stat-label">False Negatives (FN):</span>
                  <span className="stat-value">{fn}</span>
                  <span className="stat-desc">Depressed misclassified as non-depressed</span>
                </div>
                <div className="stat-row">
                  <span className="stat-label">True Positives (TP):</span>
                  <span className="stat-value">{tp}</span>
                  <span className="stat-desc">Correctly identified depressed</span>
                </div>
                <div className="stat-row total">
                  <span className="stat-label">Total Test Samples:</span>
                  <span className="stat-value">{tn + fp + fn + tp}</span>
                  <span className="stat-desc">Real unseen patients</span>
                </div>
              </div>
            </div>
          </div>

          {/* Training Info */}
          <div className="training-info">
            <h2 className="section-title">Training Details</h2>
            <div className="training-grid">
              <div className="training-card">
                <svg className="training-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10" />
                </svg>
                <div>
                  <div className="training-value">{metrics.train_samples}</div>
                  <div className="training-label">Training Samples</div>
                  <div className="training-desc">After SMOTE augmentation</div>
                </div>
              </div>
              <div className="training-card">
                <svg className="training-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-6 9l2 2 4-4" />
                </svg>
                <div>
                  <div className="training-value">{metrics.test_samples}</div>
                  <div className="training-label">Test Samples</div>
                  <div className="training-desc">Real unseen patients only</div>
                </div>
              </div>
              <div className="training-card">
                <svg className="training-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
                </svg>
                <div>
                  <div className="training-value">{(metrics.accuracy * 100).toFixed(1)}%</div>
                  <div className="training-label">Model Accuracy</div>
                  <div className="training-desc">On real test patients</div>
                </div>
              </div>
            </div>
          </div>
        </>
      )}

      {/* Visualizations Tab */}
      {activeTab === 'visualizations' && (
        <div className="visualizations-section">
          <div className="visualizations-header">
            <h2 className="section-title">Enhanced Visualizations</h2>
            <p className="visualizations-subtitle">
              Professional publication-ready plots showing model performance and training progression
            </p>
          </div>

          <div className="visualizations-grid">
            {visualizations.map((viz, index) => (
              <div key={index} className="visualization-card">
                <div className="visualization-header">
                  <h3>{viz.title}</h3>
                  <p>{viz.description}</p>
                </div>
                <div className="visualization-image-container">
                  <img
                    src={viz.image}
                    alt={viz.title}
                    className="visualization-image"
                    onError={(e) => {
                      (e.target as HTMLImageElement).src = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300"><rect fill="%23f0f0f0" width="400" height="300"/><text x="50%" y="50%" text-anchor="middle" fill="%23666">Image not available</text></svg>';
                    }}
                  />
                </div>
              </div>
            ))}
          </div>

          {/* Download Section */}
          <div className="download-section">
            <h3>Download All Visualizations</h3>
            <p>All plots are available in high resolution (300 DPI) for publication or presentation use.</p>
            <div className="download-grid">
              {visualizations.map((viz, index) => (
                <a
                  key={index}
                  href={viz.image}
                  download={viz.image.split('/').pop()}
                  className="download-button"
                >
                  📥 {viz.title}
                </a>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Prediction Tab */}
      {activeTab === 'prediction' && <PredictionPage />}

      {/* Footer */}
      <footer className="dashboard-footer">
        <p>Depression Detection Using Multimodal Features (OpenFace, OpenSmile, Pose Tracking)</p>
        <p className="footer-note">
          Results based on {metrics.approach} - Scientifically rigorous evaluation on unseen real patients
        </p>
      </footer>
    </div>
  );
};

export default DashboardEnhanced;
