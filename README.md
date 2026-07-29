# Stroke Prediction Data Science Pipeline

## Project Overview

This project implements a complete end-to-end Data Science Pipeline for predicting the likelihood of stroke using machine learning techniques. The project follows a modular Object-Oriented Programming (OOP) architecture and professional software engineering practices. The pipeline covers data loading, preprocessing, exploratory data analysis (EDA), model training, evaluation, model saving, and inference.

---

## Dataset Information

- **Dataset:** Stroke Prediction Dataset
- **Source:** Kaggle
- **Training Dataset:** train.csv
- **Testing Dataset:** test.csv
- **Target Variable:** stroke

---

## Project Features

- Modular OOP Architecture
- Data Loading
- Data Understanding
- Data Cleaning
- Data Preprocessing
- Exploratory Data Analysis (EDA)
- Model Training
- Model Evaluation
- Model Comparison
- Model Saving
- Prediction / Inference
- Automatic Figure Generation

---

## Project Structure

```text
project/
│
├── dataset/
│   ├── RAW data/
│   └── processed/
│
├── models/
│
├── outputs/
│   ├── figures/
│   ├── reports/
│   ├── metrics/
│   └── predictions.csv
│
├── SRC/
│   ├── config.py
│   ├── data_loader.py
│   ├── data_understanding.py
│   ├── data_cleaning.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── model_training.py
│   ├── evaluation.py
│   ├── save_model.py
│   └── inference.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

---

## Installation

Clone the repository:

```bash
git clone <repository_url>
```

Move into the project directory:

```bash
cd <repository_name>
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment:

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## How to Run

Run the project using:

```bash
python main.py
```

---

## Machine Learning Models

The following models were implemented:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

The best-performing model is automatically selected after evaluation.

---

## Outputs

The project generates:

- Data analysis reports
- EDA visualizations
- Trained model
- Prediction results
- Evaluation metrics

---

## Results

The pipeline successfully performs:

- Data Cleaning
- Data Preprocessing
- Exploratory Data Analysis
- Model Training
- Model Evaluation
- Best Model Selection
- Model Saving
- Predictions on the test dataset

---

## Author

**Muhammad Ali Haider Rana**

Alphatron AI Research Internship Program 2026 Batch 2