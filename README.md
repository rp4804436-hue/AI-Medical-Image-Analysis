# AI-Powered Medical Image Analysis System 🏥

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python: 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)
![TensorFlow: 2.16+](https://img.shields.io/badge/Framework-TensorFlow-orange.svg)

## 🌟 Project Overview
This project is a **Computer-Aided Diagnosis (CAD)** system designed to detect **Pneumonia** from Chest X-ray images. By utilizing Deep Learning and Transfer Learning, the system acts as a "second pair of eyes" for radiologists, helping to prioritize urgent cases and reduce diagnostic errors.

> **Proof of Work:** This system was trained on 4,173 clinical images and validated against 1,043 unseen images to ensure reliability in a simulated hospital environment.

---

## 🚀 Key Features
- **Transfer Learning:** Built using the **MobileNetV2** architecture for high-speed, lightweight inference (optimized for CPU/Edge devices).
- **Robust Preprocessing:** Implemented real-time data augmentation (rotation, zoom, horizontal flips) to simulate clinical variability and prevent overfitting.
- **Modular Design:** Separate pipelines for data loading, model building, and real-time prediction.
- **Doctor-Centric Output:** Provides a binary diagnosis with a **Confidence Score (%)** to assist in clinical decision-making.

---

## 📊 Performance Metrics
The model was trained for 5 epochs using oneDNN optimizations. The near-identical training and validation accuracy indicates excellent model generalization.

| Metric | Result |
| :--- | :--- |
| **Training Accuracy** | **95.33%** |
| **Validation Accuracy** | **95.30%** |
| **Training Loss** | **0.1186** |
| **Validation Loss** | **0.1129** |
| **Model Architecture** | MobileNetV2 (Pre-trained on ImageNet) |
| **Inference Speed** | **~577ms** (on CPU) |

---

## 🛠️ Tech Stack
- **Language:** Python 3.12
- **Deep Learning:** TensorFlow / Keras
- **Computer Vision:** OpenCV
- **Data Analysis:** NumPy, Matplotlib
- **Environment:** VS Code / Virtualenv

---

## 📂 Folder Structure
```text
AI-Medical-Image-Analysis/
├── data/               # Clinical Dataset (ignored by git)
├── src/                # Modular Python Source Code
│   ├── data_loader.py  # Image augmentation logic
│   ├── model_builder.py# CNN architecture
│   └── evaluator.py    # Performance plotting
├── models/             # Saved trained models (.h5)
├── outputs/            # Accuracy/Loss graphs (performance_metrics.png)
├── main.py             # Training pipeline entry point
└── predict.py          # Real-time inference script