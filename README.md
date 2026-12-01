# ✈️ Jet Engine Failure Predictor

### Predictive Maintenance Using CNN, LSTM and NASA C-MAPSS Dataset

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Status](https://img.shields.io/badge/Project-In%20Progress-yellow)

## 📸 Project Dashboard

![Jet Engine Failure Predictor Dashboard](assets/dashboard.png)

## 📌 About the Project

The **Jet Engine Failure Predictor** is a machine learning project designed to predict the Remaining Useful Life (RUL) of aircraft engines using sensor data.

It uses NASA's C-MAPSS turbofan engine degradation dataset and deep learning models such as Convolutional Neural Networks (CNN) and Long Short-Term Memory (LSTM).

The project provides an interactive Streamlit dashboard to monitor engine health, visualize sensor readings, and estimate remaining useful life.

## 🎯 Objectives

- Predict the Remaining Useful Life (RUL) of jet engines.
- Monitor engine sensor data.
- Identify possible engine degradation.
- Compare CNN and LSTM model performance.
- Visualize a 3D turbofan engine.
- Support predictive maintenance decisions.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- TensorFlow / Keras
- CNN and LSTM
- Scikit-learn
- Streamlit
- Plotly
- NASA C-MAPSS Dataset

## ✨ Key Features

- Engine health monitoring
- Remaining Useful Life prediction
- CNN and LSTM model comparison
- Interactive sensor visualization
- 3D turbofan engine visualization
- Streamlit dashboard
- CSV report download

## 📂 Project Structure

```text
Jet Engine Failure Predictor/
│
├── assets/
│   └── dashboard.png
│
├── dashboard/
│   ├── app.py
│   └── engine_3d.py
│
├── data/
│   └── processed/
│
├── models/
│   ├── cnn_rul_model.keras
│   ├── lstm_rul_model.keras
│   └── sensor_scaler.pkl
│
├── reports/
│   └── model_comparison.csv
│
├── src/
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/manikantpatil/Jet-Engine-Failure-Predictor.git
```

### 2. Open the project folder

```bash
cd Jet-Engine-Failure-Predictor
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit dashboard

```bash
python -m streamlit run dashboard/app.py
```

## 📊 Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset**

Dataset source:

https://www.nasa.gov/intelligent-systems-division/

## 🧠 Machine Learning Models

- CNN – Convolutional Neural Network
- LSTM – Long Short-Term Memory

The models use engine sensor sequences to estimate Remaining Useful Life.

## 🚀 Future Improvements

- Real-time engine sensor integration
- Improved prediction accuracy
- Cloud deployment
- Advanced maintenance alerts
- More interactive 3D engine visualization

## 👨‍💻 Author

**Manikant Patil**

AI & ML Engineering Student

GitHub: https://github.com/manikantpatil

---

⭐ If you find this project interesting, consider giving it a star!
