
# MediBridge AI

## Machine Learning Based Emergency Risk Prediction and Hospital Coordination System

**Predicting Demand. Planning Ahead.**

An academic machine learning project designed to analyse road accident patterns, predict emergency demand categories and support data-driven hospital resource planning in Haryana.

## Live Project

- [Interactive Website](https://medibridge-safety-flow.base44.app)
- [Backend API](https://medibridge-ai-8x3a.onrender.com)
- [API Documentation](https://medibridge-ai-8x3a.onrender.com/docs)
- [Analytics Dashboard](https://medibridge-ai-8x3a.onrender.com/analytics)

## Problem Statement

Uncertainty in road accident demand makes emergency resource planning challenging. MediBridge AI explores how machine learning can identify historical accident patterns and support informed emergency preparedness.

## Project Objectives

- Classify emergency demand into Low, Medium and High categories.
- Estimate monthly accident counts using regression.
- Group districts based on accident characteristics.
- Reduce feature dimensionality using PCA.
- Develop an interactive research dashboard.
- Demonstrate hospital coordination and resource planning.

## Dataset

| Parameter | Details |
|---|---|
| Region | Haryana, India |
| Districts | 22 |
| Period | 2018–2025 |
| Original Records | 24,000 |
| Original Features | 19 |
| Monthly Aggregated Records | 2,112 |
| Processed Records | 1,848 |
| Training Records | 1,584 |
| Testing Records | 264 |
| Dataset Type | Synthetic |

## Project Methodology

1. Data generation and collection
2. Data preprocessing
3. Monthly district-wise aggregation
4. Exploratory data analysis
5. Feature engineering
6. Model training and evaluation
7. Regression analysis
8. K-Means clustering
9. Principal Component Analysis
10. Backend and frontend deployment

## Machine Learning Algorithms

### Supervised Learning — Classification

Six classification algorithms were evaluated:

- K-Nearest Neighbours
- Support Vector Machine
- Decision Tree
- Random Forest
- Logistic Regression
- Gaussian Naive Bayes

Logistic Regression was selected as the final classification model.

### Classification Performance

| Metric | Result |
|---|---:|
| Validation Accuracy | 65.61% |
| Test Accuracy | 66.67% |
| Weighted Precision | 67.40% |
| Weighted Recall | 66.67% |
| Weighted F1 Score | 66.53% |

### Supervised Learning — Regression

Simple Linear Regression and Multiple Linear Regression were implemented to estimate monthly accident counts.

| Model | R² Score | MAE | RMSE |
|---|---:|---:|---:|
| Simple Linear Regression | 0.5810 | 2.2566 | 2.8369 |
| Multiple Linear Regression | 0.6875 | 1.9173 | 2.4501 |

Multiple Linear Regression demonstrated better performance on the evaluated dataset.

### Unsupervised Learning — K-Means Clustering

Districts were grouped according to:

- Average accident count
- Accident variability
- Average severe accident ratio

The resulting clusters help explore similarities in district-level accident patterns.

### Principal Component Analysis

PCA was implemented to reduce dimensionality, explore relationships between features and visualise accident patterns in a lower-dimensional feature space.

## Feature Engineering

The classification model uses:

- Previous Month Count
- Last Three Months Average
- Previous Year Count
- Historical Average
- Severe Accident Ratio

## System Architecture

Synthetic Dataset
        ↓
Data Preprocessing
        ↓
Feature Engineering
        ↓
Machine Learning Models
        ↓
FastAPI Backend
        ↓
Interactive Web Application
        ↓
Research and Planning Insights

## Website Features

- Interactive home page
- Emergency demand prediction
- District-wise analytics
- Regression analysis
- K-Means clustering
- PCA visualisation
- Model performance comparison
- Dataset and methodology
- Research insights
- Hospital coordination demonstration

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualisation | Matplotlib, Seaborn |
| Development Environment | Google Colab |
| Model Storage | Joblib |
| Backend | FastAPI |
| Frontend | Base44 |
| Backend Deployment | Render |
| Version Control | GitHub |

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Backend health status |
| GET | /districts | Available districts |
| POST | /predict | Historical feature-based prediction |
| POST | /predict/features | Prediction using supplied features |
| GET | /analytics | Analytics dashboard |
| GET | /analytics-data/{filename} | Exported research data |

## Future Scope

- Integration with verified real-world accident datasets
- Real-time traffic and weather information
- Time-series forecasting
- Hospital availability integration
- Geographic risk visualisation
- Improved model accuracy and external validation

## Project Team

- Kali Jindal
- Kashish Dagar
- Lipika Yadav

**Project Mentor:** Dr. Manoj Kumar  
Associate Professor

**Institution:** Manav Rachna University  
**Programme:** B.Tech CSE (Artificial Intelligence and Machine Learning)  
**Semester:** III  
**Section:** AIML 3A  
**Academic Year:** 2026

## Disclaimer

MediBridge AI is an academic research prototype developed using synthetic accident data. Its predictions and analytics are intended for educational and research purposes only.

The system is not validated for real-world emergency dispatch, clinical decisions or operational hospital resource allocation.

---

**MediBridge AI | Predicting Demand. Planning Ahead.**
