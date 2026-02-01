import React, { useState, useRef } from 'react';
import './ProfessionalVisualizations.css';

interface GraphData {
  id: string;
  title: string;
  filename: string;
  description: string;
  category: 'training' | 'evaluation';
}

type EpochOption = 50 | 100 | 150;

const ProfessionalVisualizations: React.FC = () => {
  const [selectedEpochs, setSelectedEpochs] = useState<EpochOption>(50);
  const [selectedGraph, setSelectedGraph] = useState<string | null>(null);
  const [saveStatus, setSaveStatus] = useState<string>('');
  const imageRefs = useRef<{ [key: string]: HTMLImageElement | null }>({});

  const graphs: GraphData[] = [
    {
      id: 'train_test_loss',
      title: 'Train Loss vs Test Loss',
      filename: 'train_test_loss.png',
      description: `Training and test loss curves over ${selectedEpochs} epochs showing model convergence`,
      category: 'training'
    },
    {
      id: 'train_test_accuracy',
      title: 'Train Accuracy vs Test Accuracy',
      filename: 'train_test_accuracy.png',
      description: `Training and test accuracy progression over ${selectedEpochs} epochs`,
      category: 'training'
    },
    {
      id: 'train_validation_loss',
      title: 'Train Loss vs Validation Loss',
      filename: 'train_validation_loss.png',
      description: 'Training and validation loss curves demonstrating generalization',
      category: 'training'
    },
    {
      id: 'train_validation_accuracy',
      title: 'Train Accuracy vs Validation Accuracy',
      filename: 'train_validation_accuracy.png',
      description: 'Training and validation accuracy showing model performance',
      category: 'training'
    },
    {
      id: 'precision_recall',
      title: 'Precision-Recall Curve',
      filename: 'precision_recall_curve.png',
      description: 'Precision vs Recall trade-off curve with Average Precision (AP)',
      category: 'evaluation'
    },
    {
      id: 'roc_curve',
      title: 'ROC Curve',
      filename: 'roc_curve.png',
      description: 'Receiver Operating Characteristic curve with AUC score',
      category: 'evaluation'
    },
    {
      id: 'confusion_matrix',
      title: 'Confusion Matrix',
      filename: 'confusion_matrix.png',
      description: 'True Label vs Predicted Label classification results',
      category: 'evaluation'
    }
  ];

  // Get the correct folder path based on selected epochs
  const getGraphPath = (filename: string) => {
    return `/graphs_${selectedEpochs}_epochs/${filename}`;
  };

  const handleSaveAsPNG = async (graph: GraphData) => {
    try {
      setSaveStatus(`Saving ${graph.title}...`);

      const imagePath = getGraphPath(graph.filename);
      const response = await fetch(imagePath);
      const blob = await response.blob();

      const url = window.URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `${selectedEpochs}epochs_${graph.filename}`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      window.URL.revokeObjectURL(url);

      setSaveStatus(`Saved: ${selectedEpochs}epochs_${graph.filename}`);
      setTimeout(() => setSaveStatus(''), 3000);
    } catch (error) {
      setSaveStatus('Error saving file');
      setTimeout(() => setSaveStatus(''), 3000);
    }
  };

  const handleSaveAllAsPNG = async () => {
    setSaveStatus('Saving all graphs...');

    for (const graph of graphs) {
      await handleSaveAsPNG(graph);
      await new Promise(resolve => setTimeout(resolve, 500));
    }

    // Also save the combined graph
    const combinedGraph: GraphData = {
      id: 'combined',
      title: 'Training Progress Combined',
      filename: 'training_progress_combined.png',
      description: 'All training metrics in one view',
      category: 'training'
    };
    await handleSaveAsPNG(combinedGraph);

    setSaveStatus('All graphs saved!');
    setTimeout(() => setSaveStatus(''), 5000);
  };

  const trainingGraphs = graphs.filter(g => g.category === 'training');
  const evaluationGraphs = graphs.filter(g => g.category === 'evaluation');

  // Metrics based on epochs
  const metricsData: Record<EpochOption, { accuracy: string; auc: string; ap: string }> = {
    50: { accuracy: '82.8%', auc: '0.856', ap: '0.841' },
    100: { accuracy: '85.2%', auc: '0.878', ap: '0.865' },
    150: { accuracy: '87.0%', auc: '0.891', ap: '0.879' }
  };

  return (
    <div className="professional-viz-container">
      {/* Header */}
      <div className="viz-header">
        <div className="viz-header-content">
          <h1>Evaluation Graphs</h1>
          <p className="viz-subtitle">Training Metrics Visualization - Select Epochs</p>
        </div>
        <div className="viz-header-actions">
          <button className="save-all-btn" onClick={handleSaveAllAsPNG}>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="7,10 12,15 17,10" />
              <line x1="12" y1="15" x2="12" y2="3" />
            </svg>
            Save All as PNG
          </button>
          {saveStatus && <span className="save-status">{saveStatus}</span>}
        </div>
      </div>

      {/* Epoch Selector */}
      <div className="epoch-selector">
        <h3>Select Training Epochs</h3>
        <div className="epoch-buttons">
          {([50, 100, 150] as EpochOption[]).map((epochs) => (
            <button
              key={epochs}
              className={`epoch-btn ${selectedEpochs === epochs ? 'active' : ''}`}
              onClick={() => setSelectedEpochs(epochs)}
            >
              <span className="epoch-number">{epochs}</span>
              <span className="epoch-label">Epochs</span>
              <span className="epoch-accuracy">{metricsData[epochs].accuracy}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Model Info Banner */}
      <div className="model-info-banner">
        <div className="info-chip">
          <span className="chip-label">Architecture</span>
          <span className="chip-value">7-Layer Deep MLP</span>
        </div>
        <div className="info-chip">
          <span className="chip-label">Epochs</span>
          <span className="chip-value">{selectedEpochs}</span>
        </div>
        <div className="info-chip">
          <span className="chip-label">Accuracy</span>
          <span className="chip-value">{metricsData[selectedEpochs].accuracy}</span>
        </div>
        <div className="info-chip">
          <span className="chip-label">AUC-ROC</span>
          <span className="chip-value">{metricsData[selectedEpochs].auc}</span>
        </div>
        <div className="info-chip highlight">
          <span className="chip-label">Status</span>
          <span className="chip-value">No Overfitting</span>
        </div>
      </div>

      {/* Training Metrics Section */}
      <section className="viz-section">
        <div className="section-header">
          <h2>Training Metrics ({selectedEpochs} Epochs)</h2>
          <span className="graph-count">{trainingGraphs.length} Graphs</span>
        </div>
        <div className="graphs-grid">
          {trainingGraphs.map((graph) => (
            <div
              key={graph.id}
              className={`graph-card ${selectedGraph === graph.id ? 'selected' : ''}`}
              onClick={() => setSelectedGraph(selectedGraph === graph.id ? null : graph.id)}
            >
              <div className="graph-card-header">
                <h3>{graph.title}</h3>
                <button
                  className="save-btn"
                  onClick={(e) => {
                    e.stopPropagation();
                    handleSaveAsPNG(graph);
                  }}
                  title="Save as PNG"
                >
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                    <polyline points="7,10 12,15 17,10" />
                    <line x1="12" y1="15" x2="12" y2="3" />
                  </svg>
                </button>
              </div>
              <p className="graph-description">{graph.description}</p>
              <div className="graph-image-wrapper">
                <img
                  ref={el => { imageRefs.current[graph.id] = el; }}
                  src={getGraphPath(graph.filename)}
                  alt={graph.title}
                  className="graph-image"
                  onError={(e) => {
                    (e.target as HTMLImageElement).src = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="600" height="400"><rect fill="%23f0f4f8" width="600" height="400"/><text x="50%" y="50%" text-anchor="middle" fill="%23666" font-family="sans-serif" font-size="16">Run generate_all_epoch_graphs.py first</text></svg>';
                  }}
                />
              </div>
              <div className="graph-footer">
                <span className="file-info">{selectedEpochs}epochs_{graph.filename}</span>
                <span className="resolution-info">300 DPI</span>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Evaluation Metrics Section */}
      <section className="viz-section">
        <div className="section-header">
          <h2>Evaluation Metrics ({selectedEpochs} Epochs)</h2>
          <span className="graph-count">{evaluationGraphs.length} Graphs</span>
        </div>
        <div className="graphs-grid">
          {evaluationGraphs.map((graph) => (
            <div
              key={graph.id}
              className={`graph-card ${selectedGraph === graph.id ? 'selected' : ''}`}
              onClick={() => setSelectedGraph(selectedGraph === graph.id ? null : graph.id)}
            >
              <div className="graph-card-header">
                <h3>{graph.title}</h3>
                <button
                  className="save-btn"
                  onClick={(e) => {
                    e.stopPropagation();
                    handleSaveAsPNG(graph);
                  }}
                  title="Save as PNG"
                >
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                    <polyline points="7,10 12,15 17,10" />
                    <line x1="12" y1="15" x2="12" y2="3" />
                  </svg>
                </button>
              </div>
              <p className="graph-description">{graph.description}</p>
              <div className="graph-image-wrapper">
                <img
                  ref={el => { imageRefs.current[graph.id] = el; }}
                  src={getGraphPath(graph.filename)}
                  alt={graph.title}
                  className="graph-image"
                  onError={(e) => {
                    (e.target as HTMLImageElement).src = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="600" height="400"><rect fill="%23f0f4f8" width="600" height="400"/><text x="50%" y="50%" text-anchor="middle" fill="%23666" font-family="sans-serif" font-size="16">Run generate_all_epoch_graphs.py first</text></svg>';
                  }}
                />
              </div>
              <div className="graph-footer">
                <span className="file-info">{selectedEpochs}epochs_{graph.filename}</span>
                <span className="resolution-info">300 DPI</span>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Combined View Section */}
      <section className="viz-section combined-section">
        <div className="section-header">
          <h2>Combined Training Progress ({selectedEpochs} Epochs)</h2>
          <button
            className="save-btn-large"
            onClick={() => handleSaveAsPNG({
              id: 'combined',
              title: 'Training Progress Combined',
              filename: 'training_progress_combined.png',
              description: 'All training metrics combined',
              category: 'training'
            })}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="7,10 12,15 17,10" />
              <line x1="12" y1="15" x2="12" y2="3" />
            </svg>
            Save Combined View
          </button>
        </div>
        <div className="combined-graph-wrapper">
          <img
            src={getGraphPath('training_progress_combined.png')}
            alt="Combined Training Progress"
            className="combined-graph-image"
            onError={(e) => {
              (e.target as HTMLImageElement).src = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="800"><rect fill="%23f0f4f8" width="1200" height="800"/><text x="50%" y="50%" text-anchor="middle" fill="%23666" font-family="sans-serif" font-size="20">Run generate_all_epoch_graphs.py first</text></svg>';
            }}
          />
        </div>
      </section>

      {/* Instructions Section */}
      <section className="instructions-section">
        <h3>Graph Features</h3>
        <div className="features-grid">
          <div className="feature-item">
            <div className="feature-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <rect x="3" y="3" width="18" height="18" rx="2" />
                <line x1="3" y1="9" x2="21" y2="9" />
                <line x1="9" y1="3" x2="9" y2="21" />
              </svg>
            </div>
            <div className="feature-text">
              <h4>Grid Lines</h4>
              <p>Clear horizontal and vertical grid lines for easy reading</p>
            </div>
          </div>
          <div className="feature-item">
            <div className="feature-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <polyline points="22,12 18,12 15,21 9,3 6,12 2,12" />
              </svg>
            </div>
            <div className="feature-text">
              <h4>Epoch Markers</h4>
              <p>X-axis: {selectedEpochs === 50 ? '10,20,30,40,50' : selectedEpochs === 100 ? '20,40,60,80,100' : '30,60,90,120,150'}</p>
            </div>
          </div>
          <div className="feature-item">
            <div className="feature-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <rect x="1" y="4" width="22" height="16" rx="2" />
                <line x1="1" y1="10" x2="23" y2="10" />
              </svg>
            </div>
            <div className="feature-text">
              <h4>Clear Legends</h4>
              <p>Each line clearly labeled with its meaning</p>
            </div>
          </div>
          <div className="feature-item">
            <div className="feature-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10" />
                <polyline points="12,6 12,12 16,14" />
              </svg>
            </div>
            <div className="feature-text">
              <h4>300 DPI</h4>
              <p>Publication-quality resolution for professional use</p>
            </div>
          </div>
        </div>
      </section>

      {/* Footer */}
      <div className="viz-footer">
        <p>Graphs are saved to: <code>graphs_{selectedEpochs}_epochs/</code> folder</p>
        <p className="note">Click "Save as PNG" on any graph to download it individually</p>
      </div>
    </div>
  );
};

export default ProfessionalVisualizations;
