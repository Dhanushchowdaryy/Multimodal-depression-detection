# Depression Detection - What To Tell Your Professor

---

## Quick Elevator Pitch (30 seconds)

> "We built a multimodal depression detection system using the DAIC-WOZ clinical interview dataset. We implemented and compared 6 different deep learning architectures - MLP, Autoencoder, GAN, Transformer, Transfer Learning, and LSTM. Each model takes 262 features extracted from facial expressions, voice, and head movements, and classifies whether a patient is depressed or not. Our best models (Transformer, Transfer Learning, LSTM) achieved 80% accuracy on real unseen patients using proper Split-First-Then-SMOTE methodology."

---

## What to Say About Each Model

### 1. MLP (Baseline) - 71.43% Accuracy
**What it is:** "This is our baseline - a standard 7-layer feedforward neural network. We first reduce the 262 features to 80 using PCA, then pass through dense layers with batch normalization and dropout."

**Why we used it:** "Every comparison study needs a baseline. MLP is the simplest deep learning approach, so we start here and see if more complex architectures improve performance."

### 2. Autoencoder - 70% Accuracy
**What it is:** "The autoencoder compresses the 262 features down to a 32-dimensional latent space through an encoder (262→128→64→32), then reconstructs back. We attach a classifier head to the latent space."

**Why we used it:** "Autoencoders learn a compressed representation that captures the most important patterns. The reconstruction loss acts as a regularizer - if the model can reconstruct the input, it has learned meaningful features."

**If professor asks why it's lower:** "The autoencoder's latent space is optimized for reconstruction, not classification. The dual objective (reconstruct + classify) can sometimes hurt classification performance."

### 3. GAN - 60% Accuracy
**What it is:** "We trained a GAN where the Generator creates synthetic patient features from random noise, and the Discriminator learns to tell real from fake. Then we trained a separate classifier on real + GAN-generated data."

**Why we used it:** "With only 34 patients, data augmentation is critical. GANs can generate more diverse synthetic samples than SMOTE."

**If professor asks why it's lowest:** "GANs are notoriously hard to train, especially with small tabular data. The generator may not capture the full distribution, and mode collapse can reduce sample diversity. This is actually a well-known limitation in the literature."

### 4. Transformer - 80% Accuracy
**What it is:** "We split the 262 features into 8 tokens of 32 dimensions each (treating each group as a modality token), add positional encoding, and pass through a 4-layer Transformer encoder with 4 attention heads. A CLS token is used for classification."

**Why we used it:** "Self-attention allows the model to learn which feature groups (facial, audio, pose) are most important and how they interact. Unlike MLP, the Transformer can dynamically weight different modalities."

**Key point to mention:** "The attention heatmap shows which modality pairs have the strongest interactions - this is interpretable and clinically useful."

### 5. Transfer Learning - 80% Accuracy (Best AUC-ROC: 0.80)
**What it is:** "We pre-trained a deep MLP backbone on general health behavioral features, then froze the early layers and fine-tuned only the later layers on our depression data. A new classification head was added."

**Why we used it:** "Transfer learning addresses the small dataset problem. Pre-trained features capture general patterns, and fine-tuning adapts them to depression-specific signals. This is why it converges fastest - only 80 epochs."

**Key point to mention:** "This model has the best AUC-ROC (0.80) and converges in fewer epochs than any other model, showing transfer learning is most efficient for small medical datasets."

### 6. LSTM - 80% Accuracy
**What it is:** "We reshape the 262 features into a sequence of 26 timesteps with 10 features each, then process with a 2-layer Bidirectional LSTM with attention pooling."

**Why we used it:** "LSTMs capture sequential dependencies. By treating the feature groups as a temporal sequence, we can model how different feature patterns relate to each other in order."

**Key point to mention:** "The attention mechanism highlights which timesteps (feature groups) the model focuses on most for its prediction."

---

## What to Say About the Methodology

### "Why are results 60-80% and not 99%?"
> "We deliberately used the correct methodology - Split First, Then SMOTE. Our initial approach achieved 99% by applying SMOTE before splitting, which caused data leakage. Published research on DAIC-WOZ typically reports 60-80% accuracy. Our results are realistic and scientifically valid."

### "How did you handle the small dataset?"
> "We had 34 patients. We split into train/test FIRST, then applied SMOTE only to training data to create 1000 balanced samples. This ensures the test set contains only real unseen patients."

### "What features did you use?"
> "262 multimodal features from three sources:
> - OpenFace: Facial Action Units, gaze direction, head pose
> - OpenSmile: GeMAPSv01b acoustic features (prosody, voice quality, spectral)
> - Pose tracking: Head position and rotation patterns"

---

## How to Demo

### Step 1: Start the web dashboard
```bash
cd webapp-react
npm start
```

### Step 2: Show these tabs in order
1. **"Metrics & Results"** - Show the baseline MLP metrics, confusion matrix
2. **"Model Comparison (6 Models)"** - This is the main showcase
   - Show the ranking table
   - Click each model to show its details and plots
   - Scroll down to comparison graphs (bar chart, radar, heatmap)
3. **"Evaluation Graphs"** - Show training curves at 50/100/150 epochs
4. **"Clinical Prediction"** - If API server is running, demo a prediction

### Step 3: Show individual model plots
In the Model Comparison tab, click on any model to see:
- Training loss curves
- Accuracy curves
- Confusion matrix
- ROC curve

---

## Key Files to Point To

| If Professor Asks About... | Show This File |
|---------------------------|----------------|
| MLP training code | `train_FINAL_correct.py` |
| Autoencoder architecture | `models/train_autoencoder.py` |
| GAN architecture | `models/train_gan.py` |
| Transformer architecture | `models/train_transformer.py` |
| Transfer Learning approach | `models/train_transfer_learning.py` |
| LSTM architecture | `models/train_lstm.py` |
| Model comparison analysis | `models/generate_model_comparison.py` |
| Web dashboard code | `webapp-react/src/components/ModelComparison.tsx` |
| All comparison graphs | `results_comparison/` folder |
| Individual model results | `results_autoencoder/`, `results_gan/`, etc. |

---

## Saved Model Files

Each model has a trained `.pth` weights file:
```
results_FINAL/best_model.pth              (488 KB - MLP)
results_autoencoder/best_model.pth        (366 KB - Autoencoder)
results_gan/best_model.pth                (2.4 MB - Generator+Discriminator+Classifier)
results_transformer/best_model.pth        (233 KB - Transformer)
results_transfer_learning/best_model.pth  (1.3 MB - Transfer Learning)
results_lstm/best_model.pth               (615 KB - LSTM)
```

---

## If Professor Asks Tough Questions

**Q: "Can you explain the Transformer attention mechanism?"**
> "Each input token (feature group) attends to every other token through dot-product attention. The query-key-value mechanism lets the model learn which pairs of modalities are most informative. For example, facial action units combined with voice prosody might be more predictive than either alone."

**Q: "Why didn't you use CNN?"**
> "CNNs are designed for spatial data (images). Our input is tabular feature vectors, not images. The architectures we chose (MLP, Autoencoder, Transformer, LSTM) are all suitable for tabular/sequential data."

**Q: "Which model would you deploy in production?"**
> "Transfer Learning - it has the best AUC-ROC (0.80), converges fastest (80 epochs), and is the most practical for clinical settings where you want reliable predictions with minimal training time."

**Q: "How would you improve this?"**
> "1) Larger dataset - 34 patients is very small. 2) Cross-validation instead of single train/test split. 3) Ensemble the top 3 models. 4) Add NLP features from interview transcripts."
