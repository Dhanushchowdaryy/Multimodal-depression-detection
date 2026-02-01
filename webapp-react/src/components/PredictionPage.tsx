import React, { useState } from 'react';
import './PredictionPage.css';

interface PredictionResult {
  success: boolean;
  prediction: number;
  label: string;
  probability: number;
  confidence: number;
  message: string;
}

const PredictionPage: React.FC = () => {
  const [predicting, setPredicting] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleDemoPredict = async () => {
    setPredicting(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch('http://localhost:5000/api/demo-predict');
      const data = await response.json();

      if (data.success) {
        setResult(data);
      } else {
        setError(data.error || 'Prediction failed');
      }
    } catch (err) {
      setError('API server not running. Please start: python api_server.py');
    } finally {
      setPredicting(false);
    }
  };

  const handleFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    setPredicting(true);
    setError(null);
    setResult(null);

    try {
      const text = await file.text();
      const features = JSON.parse(text);

      const response = await fetch('http://localhost:5000/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ features })
      });

      const data = await response.json();

      if (data.success) {
        setResult(data);
      } else {
        setError(data.error || 'Prediction failed');
      }
    } catch (err) {
      setError('Error: Make sure API server is running and file format is correct (JSON array of 262 numbers)');
    } finally {
      setPredicting(false);
    }
  };

  return (
    <div className="prediction-page">
      <div className="prediction-header">
        <h1>Clinical Prediction Interface</h1>
        <p className="prediction-subtitle">
          Upload patient features or run demo prediction to test the trained model
        </p>
      </div>

      {/* API Status */}
      <div className="api-status">
        <div className="status-indicator">
          <div className="status-dot"></div>
          <span>API Server Required</span>
        </div>
        <code className="status-command">python api_server.py</code>
      </div>

      {/* Demo Prediction */}
      <div className="prediction-card">
        <div className="card-header">
          <h2>🎲 Demo Prediction</h2>
          <p>Test the model with random features (no data required)</p>
        </div>
        <button
          onClick={handleDemoPredict}
          disabled={predicting}
          className="demo-button"
        >
          {predicting ? 'Predicting...' : 'Run Demo Prediction'}
        </button>
      </div>

      {/* File Upload */}
      <div className="prediction-card">
        <div className="card-header">
          <h2>📁 Upload Patient Features</h2>
          <p>Upload a JSON file with 262 features extracted from patient data</p>
        </div>

        <div className="upload-section">
          <label htmlFor="file-upload" className="upload-button">
            📤 Choose File
          </label>
          <input
            id="file-upload"
            type="file"
            accept=".json"
            onChange={handleFileUpload}
            disabled={predicting}
            style={{ display: 'none' }}
          />
        </div>

        <div className="file-format-info">
          <h3>Expected Format:</h3>
          <pre className="format-example">
{`{
  "features": [f1, f2, f3, ..., f262]
}

OR

{
  "features": {
    "feature1": value1,
    "feature2": value2,
    ...
  }
}`}
          </pre>
        </div>
      </div>

      {/* Results */}
      {error && (
        <div className="result-card error">
          <h3>❌ Error</h3>
          <p>{error}</p>
        </div>
      )}

      {result && (
        <div className={`result-card ${result.prediction === 1 ? 'depressed' : 'not-depressed'}`}>
          <h3>✅ Prediction Result</h3>

          <div className="result-grid">
            <div className="result-item">
              <span className="result-label">Diagnosis:</span>
              <span className="result-value diagnosis">{result.label}</span>
            </div>

            <div className="result-item">
              <span className="result-label">Probability:</span>
              <span className="result-value">{(result.probability * 100).toFixed(2)}%</span>
            </div>

            <div className="result-item">
              <span className="result-label">Confidence:</span>
              <span className="result-value">{(result.confidence * 100).toFixed(2)}%</span>
            </div>
          </div>

          <div className="probability-bar">
            <div
              className="probability-fill"
              style={{
                width: `${result.probability * 100}%`,
                backgroundColor: result.prediction === 1 ? '#ef4444' : '#10b981'
              }}
            >
              {(result.probability * 100).toFixed(1)}%
            </div>
          </div>

          <p className="result-message">{result.message}</p>

          {result.prediction === 1 && (
            <div className="warning-box">
              ⚠️ This prediction suggests possible depression.
              Professional clinical evaluation is recommended.
            </div>
          )}
        </div>
      )}

      {/* Instructions */}
      <div className="instructions-card">
        <h2>📋 How to Use</h2>
        <div className="instructions-grid">
          <div className="instruction-step">
            <div className="step-number">1</div>
            <div className="step-content">
              <h3>Start API Server</h3>
              <p>Run <code>python api_server.py</code> in terminal</p>
            </div>
          </div>

          <div className="instruction-step">
            <div className="step-number">2</div>
            <div className="step-content">
              <h3>Extract Features</h3>
              <p>Use OpenFace, OpenSmile, and Pose tracking to extract 262 features from patient video/audio</p>
            </div>
          </div>

          <div className="instruction-step">
            <div className="step-number">3</div>
            <div className="step-content">
              <h3>Upload & Predict</h3>
              <p>Upload JSON file with features or run demo prediction</p>
            </div>
          </div>

          <div className="instruction-step">
            <div className="step-number">4</div>
            <div className="step-content">
              <h3>Review Results</h3>
              <p>Get depression probability and clinical recommendation</p>
            </div>
          </div>
        </div>
      </div>

      {/* Model Info */}
      <div className="model-info-card">
        <h2>🔬 Model Information</h2>
        <div className="info-grid">
          <div className="info-item">
            <span className="info-label">Architecture:</span>
            <span className="info-value">7-Layer Deep MLP</span>
          </div>
          <div className="info-item">
            <span className="info-label">Input Features:</span>
            <span className="info-value">262 (OpenFace + OpenSmile + Pose)</span>
          </div>
          <div className="info-item">
            <span className="info-label">After PCA:</span>
            <span className="info-value">80 components</span>
          </div>
          <div className="info-item">
            <span className="info-label">Test Accuracy:</span>
            <span className="info-value">71.43%</span>
          </div>
          <div className="info-item">
            <span className="info-label">Training Method:</span>
            <span className="info-value">Split First, Then SMOTE (Correct)</span>
          </div>
          <div className="info-item">
            <span className="info-label">Test Samples:</span>
            <span className="info-value">7 Real Patients</span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default PredictionPage;
