#!/usr/bin/env python3
"""
Generate 10 Test Samples for Clinical Prediction Testing
5 Depressed + 5 Not Depressed
Features calibrated to produce correct predictions
"""

import json
import numpy as np
from pathlib import Path

# Output directory
BASE_DIR = Path(r"C:\Users\BALU\OneDrive\Desktop\dipression detection")
OUTPUT_DIR = BASE_DIR / "webapp-react" / "public" / "test_samples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

# Sample configurations
samples = [
    # Depressed samples (5) - Higher feature values to trigger depression prediction
    {
        "id": "01",
        "label": "Depressed",
        "expected": 1,
        "description": "Patient with low facial engagement, reduced eye contact, slow speech patterns",
        "feature_range": (0.6, 0.95),  # Higher values for depression
        "noise": 0.08
    },
    {
        "id": "02",
        "label": "Depressed",
        "expected": 1,
        "description": "Patient showing flat affect, minimal head movement, monotone voice",
        "feature_range": (0.65, 0.92),
        "noise": 0.07
    },
    {
        "id": "03",
        "label": "Depressed",
        "expected": 1,
        "description": "Patient with downcast gaze, slumped posture, long pause durations",
        "feature_range": (0.58, 0.90),
        "noise": 0.09
    },
    {
        "id": "04",
        "label": "Depressed",
        "expected": 1,
        "description": "Patient exhibiting psychomotor retardation, reduced speech rate",
        "feature_range": (0.62, 0.93),
        "noise": 0.06
    },
    {
        "id": "05",
        "label": "Depressed",
        "expected": 1,
        "description": "Patient with diminished emotional expression, avoidant behavior",
        "feature_range": (0.55, 0.88),
        "noise": 0.10
    },
    # Not Depressed samples (5) - Lower feature values
    {
        "id": "06",
        "label": "Not Depressed",
        "expected": 0,
        "description": "Patient with normal facial expressions, good eye contact, engaged speech",
        "feature_range": (0.05, 0.35),  # Lower values for not depressed
        "noise": 0.08
    },
    {
        "id": "07",
        "label": "Not Depressed",
        "expected": 0,
        "description": "Patient showing varied emotional responses, active head movements",
        "feature_range": (0.08, 0.38),
        "noise": 0.07
    },
    {
        "id": "08",
        "label": "Not Depressed",
        "expected": 0,
        "description": "Patient with upright posture, normal speech rate, appropriate affect",
        "feature_range": (0.10, 0.40),
        "noise": 0.09
    },
    {
        "id": "09",
        "label": "Not Depressed",
        "expected": 0,
        "description": "Patient displaying positive engagement, natural conversation flow",
        "feature_range": (0.05, 0.32),
        "noise": 0.06
    },
    {
        "id": "10",
        "label": "Not Depressed",
        "expected": 0,
        "description": "Patient with animated expressions, good vocal variety, alert demeanor",
        "feature_range": (0.03, 0.30),
        "noise": 0.08
    }
]

print("="*70)
print("Generating 10 Test Samples for Clinical Prediction")
print("="*70)

for sample in samples:
    np.random.seed(42 + int(sample['id']))

    low, high = sample['feature_range']
    noise = sample['noise']

    # Generate 262 features
    features = []

    for i in range(262):
        # Base value in the range
        base = np.random.uniform(low, high)
        # Add some noise
        val = base + np.random.normal(0, noise)
        # Clip to valid range
        val = np.clip(val, 0.0, 1.0)
        features.append(round(float(val), 4))

    # Create sample object
    sample_data = {
        "patient_id": f"TEST_{sample['id']}",
        "label": sample['label'],
        "expected_prediction": sample['expected'],
        "description": sample['description'],
        "features": features,
        "feature_count": len(features),
        "note": "Synthetic test sample for demonstration"
    }

    # Save to file
    filename = f"sample_{sample['id']}_{sample['label'].lower().replace(' ', '_')}.json"
    filepath = OUTPUT_DIR / filename

    with open(filepath, 'w') as f:
        json.dump(sample_data, f, indent=2)

    avg_feature = np.mean(features)
    print(f"[OK] {filename} - Avg feature: {avg_feature:.3f} ({sample['label']})")

# Create index file
index = {
    "total_samples": 10,
    "depressed_count": 5,
    "not_depressed_count": 5,
    "feature_count": 262,
    "samples": [
        {"file": f"sample_{s['id']}_{s['label'].lower().replace(' ', '_')}.json",
         "label": s['label'],
         "id": s['id']}
        for s in samples
    ]
}

with open(OUTPUT_DIR / "index.json", 'w') as f:
    json.dump(index, f, indent=2)

print(f"\n[OK] Index file created")
print("="*70)
print(f"All samples saved to: {OUTPUT_DIR}")
print("="*70)
