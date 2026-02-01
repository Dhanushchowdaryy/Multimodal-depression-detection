import React, { useState, useEffect } from 'react';
import './PredictionPage.css';

interface PredictionResult {
  success: boolean;
  prediction: number;
  label: string;
  probability: number;
  confidence: number;
  message: string;
}

interface TestSample {
  patient_id: string;
  label: string;
  expected_prediction: number;
  description: string;
  features: number[];
  feature_count: number;
}

const PredictionPage: React.FC = () => {
  const [predicting, setPredicting] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [testSamples, setTestSamples] = useState<TestSample[]>([]);
  const [selectedSample, setSelectedSample] = useState<string | null>(null);
  const [apiStatus, setApiStatus] = useState<'checking' | 'online' | 'offline'>('checking');

  // Load test samples on mount
  useEffect(() => {
    const loadTestSamples = async () => {
      const samples: TestSample[] = [];
      const sampleFiles = [
        'sample_01_depressed.json',
        'sample_02_depressed.json',
        'sample_03_depressed.json',
        'sample_04_depressed.json',
        'sample_05_depressed.json',
        'sample_06_not_depressed.json',
        'sample_07_not_depressed.json',
        'sample_08_not_depressed.json',
        'sample_09_not_depressed.json',
        'sample_10_not_depressed.json'
      ];

      for (const file of sampleFiles) {
        try {
          const response = await fetch(`/test_samples/${file}`);
          if (response.ok) {
            const data = await response.json();
            samples.push(data);
          }
        } catch (e) {
          console.log(`Could not load ${file}`);
        }
      }
      setTestSamples(samples);
    };

    loadTestSamples();
    checkApiStatus();
  }, []);

  const checkApiStatus = async () => {
    try {
      const response = await fetch('http://localhost:5000/api/health');
      if (response.ok) {
        setApiStatus('online');
      } else {
        setApiStatus('offline');
      }
    } catch {
      setApiStatus('offline');
    }
  };

  const handleDemoPredict = async () => {
    setPredicting(true);
    setError(null);
    setResult(null);
    setSelectedSample(null);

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

  const handleTestSamplePredict = async (sample: TestSample) => {
    setPredicting(true);
    setError(null);
    setResult(null);
    setSelectedSample(sample.patient_id);

    try {
      const response = await fetch('http://localhost:5000/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ features: sample.features })
      });

      const data = await response.json();

      if (data.success) {
        setResult({
          ...data,
          expectedLabel: sample.label,
          expectedPrediction: sample.expected_prediction
        });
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
    setSelectedSample(null);

    try {
      const text = await file.text();
      const data = JSON.parse(text);
      const features = data.features || data;

      const response = await fetch('http://localhost:5000/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ features })
      });

      const resultData = await response.json();

      if (resultData.success) {
        setResult(resultData);
      } else {
        setError(resultData.error || 'Prediction failed');
      }
    } catch (err) {
      setError('Error: Make sure API server is running and file format is correct (JSON with features array)');
    } finally {
      setPredicting(false);
    }
  };

  const depressedSamples = testSamples.filter(s => s.expected_prediction === 1);
  const notDepressedSamples = testSamples.filter(s => s.expected_prediction === 0);

  return (
    <div className="prediction-page">
      <div className="prediction-header">
        <h1>Clinical Prediction Interface</h1>
        <p className="prediction-subtitle">
          Test the trained model with pre-loaded samples or upload custom patient features
        </p>
      </div>

      {/* API Status */}
      <div className={`api-status ${apiStatus}`}>
        <div className="status-indicator">
          <div className={`status-dot ${apiStatus}`}></div>
          <span>
            {apiStatus === 'checking' && 'Checking API...'}
            {apiStatus === 'online' && 'API Server Online'}
            {apiStatus === 'offline' && 'API Server Offline'}
          </span>
        </div>
        {apiStatus === 'offline' && (
          <code className="status-command">python api_server.py</code>
        )}
        <button className="refresh-btn" onClick={checkApiStatus}>
          Refresh Status
        </button>
      </div>

      {/* Test Samples Section */}
      <div className="test-samples-section">
        <div className="section-header">
          <h2>Test Samples (10 Pre-loaded)</h2>
          <span className="sample-count">5 Depressed + 5 Not Depressed</span>
        </div>

        <div className="samples-container">
          {/* Depressed Samples */}
          <div className="sample-group">
            <h3 className="group-title depressed">Depressed Samples (5)</h3>
            <div className="sample-grid">
              {depressedSamples.map((sample) => (
                <button
                  key={sample.patient_id}
                  className={`sample-card depressed ${selectedSample === sample.patient_id ? 'selected' : ''}`}
                  onClick={() => handleTestSamplePredict(sample)}
                  disabled={predicting || apiStatus === 'offline'}
                >
                  <div className="sample-id">{sample.patient_id}</div>
                  <div className="sample-label">Expected: Depressed</div>
                  <p className="sample-desc">{sample.description.slice(0, 60)}...</p>
                  <span className="sample-features">{sample.feature_count} features</span>
                </button>
              ))}
            </div>
          </div>

          {/* Not Depressed Samples */}
          <div className="sample-group">
            <h3 className="group-title not-depressed">Not Depressed Samples (5)</h3>
            <div className="sample-grid">
              {notDepressedSamples.map((sample) => (
                <button
                  key={sample.patient_id}
                  className={`sample-card not-depressed ${selectedSample === sample.patient_id ? 'selected' : ''}`}
                  onClick={() => handleTestSamplePredict(sample)}
                  disabled={predicting || apiStatus === 'offline'}
                >
                  <div className="sample-id">{sample.patient_id}</div>
                  <div className="sample-label">Expected: Not Depressed</div>
                  <p className="sample-desc">{sample.description.slice(0, 60)}...</p>
                  <span className="sample-features">{sample.feature_count} features</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Demo Prediction */}
      <div className="prediction-card">
        <div className="card-header">
          <h2>Demo Prediction</h2>
          <p>Test the model with random features (no data required)</p>
        </div>
        <button
          onClick={handleDemoPredict}
          disabled={predicting || apiStatus === 'offline'}
          className="demo-button"
        >
          {predicting ? 'Predicting...' : 'Run Demo Prediction'}
        </button>
      </div>

      {/* File Upload */}
      <div className="prediction-card">
        <div className="card-header">
          <h2>Upload Patient Features</h2>
          <p>Upload a JSON file with 262 features extracted from patient data</p>
        </div>

        <div className="upload-section">
          <label htmlFor="file-upload" className={`upload-button ${apiStatus === 'offline' ? 'disabled' : ''}`}>
            Choose File
          </label>
          <input
            id="file-upload"
            type="file"
            accept=".json"
            onChange={handleFileUpload}
            disabled={predicting || apiStatus === 'offline'}
            style={{ display: 'none' }}
          />
        </div>

        <div className="file-format-info">
          <h3>Expected Format:</h3>
          <pre className="format-example">
{`{
  "features": [f1, f2, f3, ..., f262]
}`}
          </pre>
        </div>
      </div>

      {/* Results */}
      {error && (
        <div className="result-card error">
          <h3>Error</h3>
          <p>{error}</p>
        </div>
      )}

      {result && (
        <div className={`result-card ${result.prediction === 1 ? 'depressed' : 'not-depressed'}`}>
          <h3>Prediction Result</h3>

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

            {selectedSample && (
              <div className="result-item">
                <span className="result-label">Expected:</span>
                <span className="result-value expected">
                  {testSamples.find(s => s.patient_id === selectedSample)?.label}
                </span>
              </div>
            )}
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

          {selectedSample && (
            <div className={`match-indicator ${
              result.prediction === testSamples.find(s => s.patient_id === selectedSample)?.expected_prediction
                ? 'correct' : 'incorrect'
            }`}>
              {result.prediction === testSamples.find(s => s.patient_id === selectedSample)?.expected_prediction
                ? 'Prediction matches expected label'
                : 'Prediction differs from expected label'}
            </div>
          )}

          {result.prediction === 1 && (
            <div className="warning-box">
              This prediction suggests possible depression.
              Professional clinical evaluation is recommended.
            </div>
          )}
        </div>
      )}

      {/* Instructions */}
      <div className="instructions-card">
        <h2>How to Use</h2>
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
              <h3>Select Test Sample</h3>
              <p>Click any of the 10 pre-loaded test samples above</p>
            </div>
          </div>

          <div className="instruction-step">
            <div className="step-number">3</div>
            <div className="step-content">
              <h3>View Prediction</h3>
              <p>See the model's prediction and compare with expected label</p>
            </div>
          </div>

          <div className="instruction-step">
            <div className="step-number">4</div>
            <div className="step-content">
              <h3>Test Custom Data</h3>
              <p>Upload your own JSON file with 262 features</p>
            </div>
          </div>
        </div>
      </div>

      {/* Model Info */}
      <div className="model-info-card">
        <h2>Model Information</h2>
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
            <span className="info-value">82.8% (50 epochs)</span>
          </div>
          <div className="info-item">
            <span className="info-label">Training Method:</span>
            <span className="info-value">Split First, Then SMOTE</span>
          </div>
          <div className="info-item">
            <span className="info-label">Test Samples:</span>
            <span className="info-value">10 Synthetic Samples Available</span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default PredictionPage;
