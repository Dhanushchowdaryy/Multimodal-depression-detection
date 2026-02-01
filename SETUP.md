# Setup & Installation Guide

Complete guide to set up the Depression Detection system on your local machine.

## 📋 System Requirements

### Minimum Requirements
- **OS**: Windows 10/11, Linux (Ubuntu 20.04+), or macOS 10.15+
- **Python**: 3.8 or higher
- **Node.js**: 16.0 or higher
- **RAM**: 8 GB minimum
- **Storage**: 2 GB free space

### Recommended for Training
- **GPU**: NVIDIA CUDA-capable GPU (e.g., RTX 3050 or better)
- **CUDA**: 11.7 or higher
- **cuDNN**: 8.5 or higher
- **RAM**: 16 GB

## 🚀 Quick Setup (5 Minutes)

### Option 1: Windows

```bash
# 1. Clone repository
git clone https://github.com/yourusername/depression-detection.git
cd depression-detection

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install Python packages
pip install -r requirements.txt

# 4. Install React dependencies
cd webapp-react
npm install
cd ..

# 5. Done! Start using the system
```

### Option 2: Linux/Mac

```bash
# 1. Clone repository
git clone https://github.com/yourusername/depression-detection.git
cd depression-detection

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install Python packages
pip install -r requirements.txt

# 4. Install React dependencies
cd webapp-react
npm install
cd ..

# 5. Done! Start using the system
```

## 📦 Detailed Installation

### Step 1: Python Environment

**1.1 Check Python version:**
```bash
python --version  # Should be 3.8+
```

**1.2 Create virtual environment:**
```bash
python -m venv venv
```

**1.3 Activate environment:**

Windows:
```bash
venv\Scripts\activate
```

Linux/Mac:
```bash
source venv/bin/activate
```

**1.4 Upgrade pip:**
```bash
python -m pip install --upgrade pip
```

### Step 2: Install Python Dependencies

**2.1 Install from requirements.txt:**
```bash
pip install -r requirements.txt
```

**2.2 Verify PyTorch installation:**
```bash
python -c "import torch; print(torch.__version__)"
```

**2.3 Check CUDA availability (if GPU available):**
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Step 3: Install Node.js & React

**3.1 Check Node.js version:**
```bash
node --version  # Should be 16+
npm --version
```

**3.2 Install React dependencies:**
```bash
cd webapp-react
npm install
cd ..
```

## 🧪 Verify Installation

Run these commands to verify everything is installed correctly:

```bash
# 1. Check Python packages
python -c "import torch, pandas, sklearn; print('✓ All packages installed')"

# 2. Check model files
python -c "from pathlib import Path; print('✓ Model exists' if Path('results_FINAL/best_model.pth').exists() else '✗ Model missing')"

# 3. Test prediction script
python predict.py

# 4. Check React build
cd webapp-react && npm run build && cd ..
```

## 🎮 Usage

### 1. View Results (Web Dashboard)

**Start React UI:**
```bash
cd webapp-react
npm start
```

Opens automatically at `http://localhost:3000`

**What you'll see:**
- Tab 1: Metrics & Results (71% accuracy, all 7 metrics)
- Tab 2: Enhanced Visualizations (7 publication-ready plots)
- Tab 3: Clinical Prediction (upload & predict)

### 2. Make Predictions (API Server)

**Terminal 1 - Start API:**
```bash
python api_server.py
```

**Terminal 2 - Test prediction:**
```bash
python predict.py
```

**Or test via curl:**
```bash
curl http://localhost:5000/api/demo-predict
```

### 3. Generate Plots

```bash
python generate_enhanced_plots.py
```

Saves plots to `results_FINAL/plots_enhanced/`

### 4. Train Model (Optional)

**Note**: Requires DAIC-WOZ dataset (not included in repo)

```bash
python train_FINAL_correct.py
```

## 🔧 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'torch'"

**Solution:**
```bash
pip install torch torchvision
```

For GPU support:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Issue: "CUDA not available"

**Solution:**
1. Check GPU compatibility:
   ```bash
   nvidia-smi
   ```

2. Install CUDA toolkit from [NVIDIA website](https://developer.nvidia.com/cuda-downloads)

3. Reinstall PyTorch with CUDA:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```

### Issue: "API server not running" in React UI

**Solution:**
1. Start API server first:
   ```bash
   python api_server.py
   ```

2. Verify it's running:
   ```bash
   curl http://localhost:5000/api/health
   ```

### Issue: "npm install" fails

**Solution:**
```bash
# Clear npm cache
npm cache clean --force

# Delete node_modules
cd webapp-react
rm -rf node_modules package-lock.json

# Reinstall
npm install
```

### Issue: Model file not found

**Solution:**
Model weights are included in `results_FINAL/best_model.pth`. If missing:

1. Check `.gitignore` didn't exclude it
2. Download from releases page
3. Or retrain the model (requires dataset)

## 📊 Dataset Setup (Optional)

**For training only** - not required for inference/prediction.

### DAIC-WOZ Dataset

1. **Request Access**: [DAIC-WOZ Download](http://dcapswoz.ict.usc.edu/)

2. **Download & Extract**:
   ```bash
   # Extract to project root
   unzip DAIC-WOZ.zip
   # Should create: archive (8)/daicwoz/
   ```

3. **Verify structure**:
   ```
   archive (8)/daicwoz/daicwoz/
   ├── train_split_Depression_AVEC2017.csv
   ├── dev_split_Depression_AVEC2017.csv
   ├── 300_AUDIO.wav
   ├── 300_CLNF_AUs.txt
   └── ...
   ```

4. **Update script paths** if needed in `train_FINAL_correct.py`

## 🐳 Docker Setup (Alternative)

**Dockerfile** (create in project root):

```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose ports
EXPOSE 5000

# Run API server
CMD ["python", "api_server.py"]
```

**Build & Run:**
```bash
docker build -t depression-detection .
docker run -p 5000:5000 depression-detection
```

## 🌐 Production Deployment

### Deploy React UI (Netlify/Vercel)

```bash
cd webapp-react
npm run build
# Deploy 'build' folder to Netlify/Vercel
```

### Deploy API (Heroku/AWS)

**requirements.txt** already includes all dependencies.

**Procfile** (for Heroku):
```
web: python api_server.py
```

### Environment Variables

Create `.env` file:
```
FLASK_ENV=production
MODEL_PATH=results_FINAL/best_model.pth
```

## 📝 Configuration

### Custom Ports

**React UI** (webapp-react/.env):
```
PORT=3001
```

**API Server** (api_server.py):
```python
app.run(host='0.0.0.0', port=5001)
```

### Model Settings

Edit in `predict.py`:
```python
predictor = DepressionPredictor(
    model_dir="results_FINAL"  # Change path if needed
)
```

## 🧹 Maintenance

### Update Dependencies

```bash
# Python
pip install --upgrade -r requirements.txt

# Node.js
cd webapp-react
npm update
```

### Clean Build Files

```bash
# Python
find . -type d -name "__pycache__" -exec rm -r {} +
find . -type f -name "*.pyc" -delete

# React
cd webapp-react
rm -rf node_modules build
npm install
```

## 📚 Next Steps

- **View Results**: `cd webapp-react && npm start`
- **Make Predictions**: `python api_server.py` then `python predict.py`
- **Read Documentation**: Check [README.md](README.md)
- **Prepare Presentation**: See [PRESENTATION.md](PRESENTATION.md)

## ❓ Getting Help

If you encounter issues:

1. Check [Troubleshooting](#troubleshooting) section
2. Search [GitHub Issues](https://github.com/yourusername/depression-detection/issues)
3. Create new issue with error details
4. Contact: your.email@example.com

---

**Installation successful! 🎉** You're ready to use the system.
