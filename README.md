# ⚙️ AI-Based Predictive Maintenance System

**Machine Lifespan Prediction Using Vibration Data Analysis**

An intelligent predictive maintenance system that monitors industrial machine health using vibration sensor data, detects faults, and predicts Remaining Useful Life (RUL).

## 🏗️ Architecture

```
Vibration Data → Preprocessing → Feature Extraction → ML/DL Models → Dashboard
                                       │
                    ┌──────────────────┼──────────────────┐
                    ▼                  ▼                  ▼
              Random Forest          SVM           LSTM Network
            (Fault Detection)  (Fault Detection)  (RUL Prediction)
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models
```bash
python train.py
```
This will:
- Generate synthetic bearing vibration data (4 bearings, 700 snapshots each)
- Extract 14 time & frequency domain features
- Train Random Forest and SVM classifiers
- Train LSTM neural network for RUL prediction
- Save models, plots, and evaluation metrics

### 3. Launch Dashboard
```bash
streamlit run app.py
```

## 📊 Features Extracted

| Category | Features |
|----------|----------|
| Time-Domain | RMS, Peak, Crest Factor, Kurtosis, Skewness, Variance, Peak-to-Peak, Shape Factor, Impulse Factor |
| Frequency-Domain | Dominant Frequency, Spectral Centroid, Spectral Spread, Spectral Energy, Band Energy Ratio |

## 🤖 Models

| Model | Task | Details |
|-------|------|---------|
| Random Forest | Fault Classification | 100 trees, balanced classes |
| SVM (RBF) | Fault Classification | GridSearchCV-tuned |
| LSTM | RUL Prediction | 2-layer LSTM (64→32 units) |

## 📁 Project Structure

```
Motor_rul/
├── config.py                # Global configuration
├── train.py                 # Training pipeline
├── app.py                   # Streamlit dashboard
├── requirements.txt         # Dependencies
├── src/
│   ├── data_generator.py    # Synthetic data generation
│   ├── data_loader.py       # Data I/O utilities
│   ├── preprocessing.py     # Signal preprocessing
│   ├── feature_extraction.py# Feature engineering
│   ├── fault_detection.py   # RF & SVM classifiers
│   ├── rul_prediction.py    # LSTM RUL model
│   └── utils.py             # Plotting utilities
├── data/                    # Generated datasets
└── models/                  # Saved trained models
```

## 🛠️ Tech Stack

- **Python** — Core language
- **NumPy / Pandas / SciPy** — Data processing & signal analysis
- **Scikit-learn** — Classical ML models
- **TensorFlow / Keras** — LSTM deep learning
- **Plotly / Matplotlib / Seaborn** — Visualization
- **Streamlit** — Interactive dashboard
