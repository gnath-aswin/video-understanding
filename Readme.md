# 🎥 Video Action Recognition & Prediction
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)
![Optuna](https://img.shields.io/badge/Optuna-HPO-green.svg)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-blue.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

### ResNet18 + GRU 

## Overview

This project implements a scalable and reproducible **video action recognition pipeline** on the IKEA ASM dataset.

The system uses:

-  **ResNet18** (pretrained) for spatial feature extraction  
-  **GRU** for temporal modeling  
-  Dual-head classification architecture  
-  **Optuna** for hyperparameter optimization  
-  **MLflow** for structured experiment tracking  

The goal is to build a clean, modular, research-grade training framework for video understanding.

---

## Architecture
``` 
Input Video Clip (T frames)
        │
        ▼
Frame-wise ResNet18 (shared weights)
        │
        ▼
Feature Sequence (T × 512)
        │
        ▼
GRU (Temporal Modeling)
        │
        ▼
Hidden Representation
        │
        ▼
Two Classification Heads
        │
        ▼
Action Predictions (two heads: current_action and next_action)
```