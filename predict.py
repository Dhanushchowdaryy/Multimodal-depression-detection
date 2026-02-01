#!/usr/bin/env python3
"""
Depression Detection - Prediction Script
Make predictions on new patient data
"""

import torch
import torch.nn as nn
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# ============================================================================
# MODEL ARCHITECTURE (Same as training)
# ============================================================================
class DepressionDetector7Layer(nn.Module):
    """7-Layer Deep Neural Network for Depression Detection."""

    def __init__(self, input_dim=80):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(256, 192),
            nn.BatchNorm1d(192),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(192, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(128, 96),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(96, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.model(x)


# ============================================================================
# PREDICTION CLASS
# ============================================================================
class DepressionPredictor:
    """Load model and make predictions on new data."""

    def __init__(self, model_dir="results_FINAL"):
        self.model_dir = Path(model_dir)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load preprocessing objects
        print("Loading model and preprocessors...")
        with open(self.model_dir / 'scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)

        with open(self.model_dir / 'pca.pkl', 'rb') as f:
            self.pca = pickle.load(f)

        # Load model
        self.model = DepressionDetector7Layer(input_dim=80).to(self.device)
        self.model.load_state_dict(torch.load(
            self.model_dir / 'best_model.pth',
            map_location=self.device
        ))
        self.model.eval()

        print(f"[OK] Model loaded on {self.device}")
        print(f"[OK] Expected input: 262 features")
        print(f"[OK] After PCA: 80 features")

    def predict(self, features):
        """
        Make prediction on new patient data.

        Args:
            features: numpy array or dict of shape (n_samples, 262) or single sample

        Returns:
            dict with prediction, probability, and confidence
        """
        # Convert to numpy if needed
        if isinstance(features, dict):
            # Convert dict to array (assuming keys are feature names)
            features = np.array([list(features.values())])
        elif isinstance(features, list):
            features = np.array([features])
        elif isinstance(features, pd.DataFrame):
            features = features.values

        # Ensure 2D
        if len(features.shape) == 1:
            features = features.reshape(1, -1)

        # Check feature count
        if features.shape[1] != 262:
            raise ValueError(f"Expected 262 features, got {features.shape[1]}")

        # Preprocess
        features_scaled = self.scaler.transform(features)
        features_pca = self.pca.transform(features_scaled)

        # Convert to tensor
        X = torch.FloatTensor(features_pca).to(self.device)

        # Predict
        with torch.no_grad():
            logits = self.model(X).squeeze()
            probabilities = torch.sigmoid(logits)

        # Convert to numpy
        if len(probabilities.shape) == 0:  # Single sample
            prob = probabilities.item()
        else:
            prob = probabilities.cpu().numpy()

        # Make prediction
        prediction = (prob > 0.5).astype(int) if isinstance(prob, np.ndarray) else int(prob > 0.5)

        # Calculate confidence
        if isinstance(prob, np.ndarray):
            confidence = np.where(prediction == 1, prob, 1 - prob)
        else:
            confidence = prob if prediction == 1 else 1 - prob

        return {
            'prediction': prediction,  # 0 = Not Depressed, 1 = Depressed
            'probability': prob,  # Probability of being depressed
            'confidence': confidence,  # Confidence in prediction
            'label': 'Depressed' if prediction == 1 else 'Not Depressed'
        }

    def predict_batch(self, features_list):
        """Predict on multiple samples at once."""
        results = []
        for features in features_list:
            results.append(self.predict(features))
        return results


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================
def main():
    """Example usage from command line."""

    print("=" * 70)
    print("DEPRESSION DETECTION - PREDICTION TOOL")
    print("=" * 70)

    # Initialize predictor
    predictor = DepressionPredictor(model_dir="results_FINAL")

    print("\n" + "=" * 70)
    print("TESTING WITH RANDOM SAMPLE (For Demo)")
    print("=" * 70)

    # Create random test features (262 features)
    test_features = np.random.randn(262)

    # Make prediction
    result = predictor.predict(test_features)

    # Display results
    print(f"\n{'='*70}")
    print("PREDICTION RESULTS:")
    print(f"{'='*70}")
    print(f"Prediction:   {result['label']}")
    print(f"Probability:  {result['probability']:.2%} (of being depressed)")
    print(f"Confidence:   {result['confidence']:.2%}")
    print(f"{'='*70}")

    if result['prediction'] == 1:
        print("\n[WARNING] Patient may be experiencing depression.")
        print("Recommendation: Professional evaluation advised.")
    else:
        print("\n[OK] No signs of depression detected.")

    print("\n" + "=" * 70)
    print("HOW TO USE WITH REAL DATA:")
    print("=" * 70)
    print("""
# Example 1: Using numpy array
features = np.array([...])  # 262 features
result = predictor.predict(features)

# Example 2: Using pandas DataFrame
df = pd.read_csv('new_patient_features.csv')
result = predictor.predict(df)

# Example 3: Batch prediction
results = predictor.predict_batch([features1, features2, features3])
    """)


if __name__ == "__main__":
    main()
