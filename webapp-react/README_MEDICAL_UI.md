# Depression Detection System - Medical Dashboard

Professional web interface for displaying multimodal depression detection results.

## Features

- 7 Performance Metrics Display
- Interactive Confusion Matrix
- Medical Theme Design
- Responsive Layout
- Real-time Data Loading

## Quick Start

1. Install dependencies:
   npm install

2. Copy model results:
   setup_results.bat

3. Start development server:
   npm start

App opens at http://localhost:3000

## Tech Stack

- React 19 + TypeScript
- Medical-themed CSS
- Responsive design

## Model Details

- Architecture: 7-Layer Deep MLP
- Features: OpenFace + OpenSmile + Pose
- Approach: Split First, Then SMOTE (Correct)
- Training: 150 epochs on GPU
