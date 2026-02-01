#!/usr/bin/env python3
"""
Flask API Server for Depression Detection Predictions
Provides REST API for making predictions on new patient data
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
from predict import DepressionPredictor
import traceback

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Initialize predictor
print("Initializing Depression Detection API...")
predictor = DepressionPredictor(model_dir="results_FINAL")
print("[OK] API Ready!")

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'device': str(predictor.device),
        'expected_features': 262
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Make prediction on new patient data.

    Expected JSON:
    {
        "features": [f1, f2, f3, ..., f262]  # 262 float values
    }

    OR

    {
        "features": {
            "feature1": value1,
            "feature2": value2,
            ...
        }
    }

    Returns:
    {
        "success": true,
        "prediction": 0 or 1,
        "label": "Not Depressed" or "Depressed",
        "probability": 0.76,
        "confidence": 0.76,
        "message": "..."
    }
    """
    try:
        data = request.get_json()

        if not data or 'features' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing "features" in request body'
            }), 400

        features = data['features']

        # Make prediction
        result = predictor.predict(features)

        # Format response
        response = {
            'success': True,
            'prediction': int(result['prediction']),
            'label': result['label'],
            'probability': float(result['probability']),
            'confidence': float(result['confidence']),
            'message': f"Patient is {'likely experiencing depression' if result['prediction'] == 1 else 'not showing signs of depression'}"
        }

        return jsonify(response)

    except ValueError as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': 'Internal server error',
            'details': str(e)
        }), 500

@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    """
    Make predictions on multiple samples.

    Expected JSON:
    {
        "samples": [
            {"features": [...]},
            {"features": [...]},
            ...
        ]
    }
    """
    try:
        data = request.get_json()

        if not data or 'samples' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing "samples" in request body'
            }), 400

        samples = data['samples']
        features_list = [s['features'] for s in samples]

        # Make batch prediction
        results = predictor.predict_batch(features_list)

        # Format response
        response = {
            'success': True,
            'count': len(results),
            'predictions': [
                {
                    'prediction': int(r['prediction']),
                    'label': r['label'],
                    'probability': float(r['probability']),
                    'confidence': float(r['confidence'])
                }
                for r in results
            ]
        }

        return jsonify(response)

    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': 'Internal server error',
            'details': str(e)
        }), 500

@app.route('/api/demo-predict', methods=['GET'])
def demo_predict():
    """
    Demo prediction with random features.
    Useful for testing without real data.
    """
    try:
        # Generate random features
        features = np.random.randn(262).tolist()

        # Make prediction
        result = predictor.predict(features)

        response = {
            'success': True,
            'demo': True,
            'prediction': int(result['prediction']),
            'label': result['label'],
            'probability': float(result['probability']),
            'confidence': float(result['confidence']),
            'message': 'This is a demo prediction with random features',
            'note': 'Use POST /api/predict with real features for actual predictions'
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/info', methods=['GET'])
def model_info():
    """Get model information."""
    return jsonify({
        'model_architecture': '7-Layer Deep MLP',
        'input_features': 262,
        'pca_components': 80,
        'parameters': 117025,
        'training_epochs': 150,
        'training_samples': 1000,
        'test_samples': 7,
        'test_accuracy': 0.7143,
        'approach': 'Split First, Then SMOTE (Correct)',
        'features': 'OpenFace + OpenSmile + Pose'
    })

if __name__ == '__main__':
    print("\n" + "="*70)
    print("DEPRESSION DETECTION API SERVER")
    print("="*70)
    print("\nEndpoints:")
    print("  GET  /api/health          - Health check")
    print("  GET  /api/info            - Model information")
    print("  GET  /api/demo-predict    - Demo prediction (random data)")
    print("  POST /api/predict         - Make prediction")
    print("  POST /api/predict-batch   - Batch predictions")
    print("\nStarting server on http://localhost:5000")
    print("="*70 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
