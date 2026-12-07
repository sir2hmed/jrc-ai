# Multi-Zone Power Consumption Forecasting (Tetouan City)

**Comparative Analysis and Optimization of Machine Learning and Deep Learning Models for Short-Term Electricity Demand Forecasting**

**Author:** Ahmed Almutairi  
**Affiliation:** Joint Research Center for AI (JRCAI) — SDAIA | KFUPM (Co-op Training Project)

---

## 📌 Project Overview

Accurate short-term electricity load forecasting is critical for modern power grid stability, real-time dispatch, and peak demand management. This project develops an end-to-end, leak-free time-series forecasting pipeline using the **Power Consumption of Tetouan City** dataset (52,416 observations recorded at 10-minute intervals throughout 2017).

Using a 2-hour historical lookback window (`SEQ_LEN = 12`) of meteorological conditions and power readings, the pipeline evaluates **7 classical Machine Learning and Deep Learning models** across two operational forecasting horizons (**10-minute ahead** and **1-hour ahead**) and two spatial strategies (**Separate per-zone** vs. **Joint All-Together**).

---

## 📂 Repository Structure

```text
├── notebooks/
│   ├── 01_EDA_and_Preprocessing.ipynb        # Data auditing, visualization, and feature engineering
│   ├── 02_Classical_ML_Baselines.ipynb       # Chronological split, sliding windows, and ML baselines
│   ├── 03_Deep_Learning_Baselines.ipynb      # PyTorch neural architectures (MLP, GRU, LSTM)
│   └── 04_Optuna_Optimization.ipynb          # Bayesian hyperparameter tuning & final evaluation
├── presentation/
│   └── Final Power_3.pptx                    # Final project defense presentation (15 slides)
└── README.md
```

---

## 📓 Notebooks Breakdown

### 1. `01_EDA_and_Preprocessing.ipynb` — Exploratory Data Analysis & Auditing
* **Dataset Audit:** Verifies all 52,416 10-minute interval records from January 1 to December 30, 2017, confirming zero missing values or timestamp gaps.
* **Feature Exploration:** Analyzes 5 weather inputs (`Temperature`, `Humidity`, `Wind Speed`, `general diffuse flows`, `diffuse flows`) alongside electricity demand (in kW) across three urban distribution zones: **Zone 1 (Quads)**, **Zone 2 (Smir)**, and **Zone 3 (Boussafou)**.
* **Temporal Analysis:** Visualizes 24-hour rolling trends, summer peak loads, and daily consumption cycles.

### 2. `02_Classical_ML_Baselines.ipynb` — Leak-Free Pipeline & Classical ML
* **Strict Chronological Split:** Divides data sequentially into **70% Train / 15% Validation / 15% Test** without shuffling to prevent time-series data leakage.
* **Preprocessing:** Fits `StandardScaler` exclusively on the training split and engineers cyclical time features (`hour_sin`, `hour_cos`, `day_of_week`).
* **Models Evaluated:** Persistence Baseline, Linear Regression, Decision Tree, Random Forest, and XGBoost across flattened 2D sliding windows (`SEQ_LEN = 12`).

### 3. `03_Deep_Learning_Baselines.ipynb` — Recurrent & Feedforward Neural Networks
* **Sequence Modeling:** Feeds 3D sequential tensors (`[samples, 12, features]`) into PyTorch neural architectures under identical split and scaling rules.
* **Models Evaluated:** Multi-Layer Perceptron (**MLP**), Gated Recurrent Unit (**GRU**), and Long Short-Term Memory (**LSTM**).
* **Spatial Comparison:** Benchmarks independent per-zone models (`Separate`) against unified multi-output models (`All-Together`).

### 4. `04_Optuna_Optimization.ipynb` — Hyperparameter Tuning & Grand Leaderboard
* **Bayesian Optimization:** Uses **Optuna** strictly on the validation set to optimize weight initialization (`Normal`), activation (`LeakyReLU`), optimizer (`Adam`), dropout (`0.10`), batch size (`128`), learning rate (`0.001`), and scheduler (`CosineAnnealingLR`).
* **Final Test Evaluation:** Evaluates the winning **Optuna-tuned ResidualLSTM (All-Together)** model once on the unseen test set and compiles the final cross-stage leaderboard.

---

## 📊 Presentation (`Final Power_3.pptx`)

The repository includes the final 15-slide presentation deck summarizing:
* Problem formulation, dataset characteristics, and leak-free preprocessing methodology.
* Benchmark comparisons across all 4 experimental scenarios (`10m` vs. `1h` $\times$ `Separate` vs. `All-Together`).
* Actual vs. predicted time-series tracking and full test-set parity plots ($R^2 > 0.99$ at 10 minutes).
* Optuna tuning configuration and final test-set performance gains.

---

## 🏆 Key Results (Unseen Test Set)

| Stage / Model | 10m RMSE | 10m MAE | 10m $R^2$ | 1h RMSE | 1h MAE | 1h $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Persistence Baseline** | 449.73 kW | 293.11 kW | 0.992 | 2,044.92 kW | 1,446.74 kW | 0.830 |
| **Best ML: Linear Regression** | 408.24 kW | 264.33 kW | 0.993 | 1,876.29 kW | 1,451.71 kW | 0.843 |
| **Best DL Baseline (GRU)** | 323.62 kW | 210.28 kW | 0.995 | 1,317.28 kW | 924.94 kW | 0.925 |
| **Optuna LSTM (Separate)** | 334.44 kW | 222.95 kW | 0.995 | 1,357.13 kW | 952.01 kW | 0.927 |
| **Optuna LSTM (All-Together)** | **320.27 kW** | **213.18 kW** | **0.995** | **1,286.64 kW** | **923.18 kW** | **0.928** |

### Main Takeaways
* **Deep Learning Outperforms Classical ML:** Recurrent architectures reduced 1-hour forecasting RMSE by **37.1%** compared to the Persistence Baseline and **31.4%** compared to the best classical ML model.
* **Joint Multi-Zone Modeling Wins:** Predicting all three zones simultaneously (`All-Together`) achieved the highest overall accuracy while deploying a single unified model.

---

## 🛠️ Tech Stack

* **Data Processing & Visualization:** `Python`, `Pandas`, `NumPy`, `Matplotlib`, `Seaborn`
* **Machine Learning:** `Scikit-learn`, `XGBoost`
* **Deep Learning & Optimization:** `PyTorch`, `Optuna`

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/tetouan-power-forecasting.git
   cd tetouan-power-forecasting
   ```
2. Install required dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn xgboost torch optuna
   ```
3. Download the [Power Consumption of Tetouan City Dataset (UCI)](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city) and run the notebooks sequentially from `01` to `04` (all notebooks use `RANDOM_STATE = 42` for full reproducibility).
