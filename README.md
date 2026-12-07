# AI Professional Training Program — Co-op Repository

> **SDAIA–KFUPM Joint Research Center for Artificial Intelligence (JRC-AI)**
> **Trainee:** Ahmed Saleh Almutairi
> **Program:** Cooperative Training in Artificial Intelligence
> **Training Period:** June 2026 – December 2026

## Overview

This repository documents my cooperative training journey in Artificial Intelligence at the SDAIA–KFUPM Joint Research Center for Artificial Intelligence (JRC-AI). It serves as a structured portfolio for the notebooks, code, experiments, reports, and capstone projects completed throughout the program.

---

## Training Objectives

- Build a strong foundation in AI, Data Science, and Machine Learning.
- Strengthen scientific research, analytical, and problem-solving skills.
- Prepare, analyze, and model real-world datasets using Python.
- Evaluate models rigorously while preventing overfitting and data leakage.
- Maintain reproducible experiments and clear technical documentation using Git and GitHub.

---

## Repository Progress

| Phase | Focus Area | Status |
|---|---|---|
| [Phase 1](./phase%201) | Research, Python & Data Science Foundations | ✅ Completed |
| [Phase 2](./Phase%202) | Data Preparation, Classical ML & Model Evaluation | ✅ Completed |
| [Phase 3](./Phase%203) | Deep Learning with PyTorch | ✅ Completed |
| [Phase 4](./Phase%204) | Advanced AI & Capstone Project (Tetouan Power Forecasting) | ✅ Completed |

---

## Training Phases

### Phase 1 — Research, Python & Data Science Foundations
Built the core technical and research workflow:
- **Environment & Version Control:** Python, VS Code, Jupyter Notebook, Conda, Git, and GitHub.
- **Scientific Research:** Paper analysis, reproducibility, ethics, and technical writing (Google Scholar, IEEE Xplore, ACM, arXiv).
- **Python & Data Science:** Core Python programming, EDA, data cleaning, and visualization with NumPy, Pandas, and Matplotlib.

### Phase 2 — Machine Learning Foundations
Covered the end-to-end classical ML pipeline (`Data → Preprocessing → Exploration → Features → Training → Evaluation → Interpretation`) across three tasks:
- **Task 1 — Data Preparation:** Cleaning, encoding, scaling, feature engineering, and EDA.
- **Task 2 — Classical Machine Learning:** Regression, classification, and clustering (Linear/Logistic Regression, Decision Trees, Random Forest, SVM, KNN, Naive Bayes, K-Means).
- **Task 3 — Model Evaluation:** Train/validation/test splits, classification & regression metrics (Accuracy, Precision, Recall, F1, ROC-AUC, MAE, MSE, R²), generalization, and data leakage prevention.

### Phase 3 — Deep Learning with PyTorch
Transitioned to neural networks and deep learning workflows using PyTorch, covering tensor operations, multi-layer perceptrons, and recurrent architectures.

### Phase 4 — Advanced AI & Capstone Project
Developed and defended the capstone project: **Comparative Analysis and Optimization of Machine Learning and Deep Learning Models for Multi-Zone Power Consumption Forecasting (Tetouan City)**.
- **End-to-End Pipeline:** Processed 52,416 high-resolution 10-minute records with zero data leakage (chronological 70/15/15 split, training-only `StandardScaler`, sliding-window lookback).
- **Model Benchmarking:** Compared classical ML (Linear Regression, Random Forest, XGBoost) against deep learning baselines (MLP, GRU, LSTM).
- **Optuna Optimization:** Conducted Bayesian hyperparameter tuning to optimize the joint multi-output **ResidualLSTM** model.
- **Key Results:** Reduced 1-hour ahead RMSE by **37.1%** over the persistence baseline ($1,286.64\text{ kW}$, $R^2 = 0.928$) and achieved near-perfect 10-minute ultra-short-term tracking ($320.27\text{ kW}$, $R^2 = 0.995$).
- **Deliverables:** Structured modular notebooks (`01` through `04`) and the final committee presentation deck (`Final Power_3.pptx`).

---

## Tools & Technologies

- **Programming & Data:** Python, NumPy, Pandas, Matplotlib, Seaborn
- **Machine Learning & DL:** Scikit-learn, PyTorch, Optuna, SciPy, Joblib
- **Development & Version Control:** VS Code, Jupyter Notebook, Conda, Git, GitHub
- **Research:** Google Scholar, IEEE Xplore, ACM Digital Library, arXiv

---

## Learning Progression

```text
Research Foundations → Python & Data Science → Data Preparation → Classical ML & Evaluation → Deep Learning → Capstone Multi-Zone Forecasting Project
