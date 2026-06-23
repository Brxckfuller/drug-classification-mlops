# Drug Classification MLOps Pipeline

End-to-end machine learning pipeline for predicting drug prescriptions based on patient characteristics using Python, scikit-learn, Streamlit, GitHub Actions, and automated testing.

## Overview

This project demonstrates a production-style machine learning workflow:

- Data ingestion and preprocessing
- Model training with Random Forest
- Automated evaluation and reporting
- Unit testing with Pytest
- Interactive prediction interface using Streamlit
- CI/CD automation with GitHub Actions
- Model artifact management

## Dataset

Drug Classification Dataset

Features:

- Age
- Sex
- Blood Pressure
- Cholesterol
- Sodium-to-Potassium Ratio

Target:

- Drug Type
  - DrugY
  - drugA
  - drugB
  - drugC
  - drugX

## Project Structure

drug-classification-mlops/

├── .github/workflows/
│   └── ci.yml
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── drug200.csv
│
├── models/
│   └── model.joblib
│
├── reports/
│   ├── accuracy.txt
│   └── confusion_matrix.png
│
├── src/
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── tests/
│   └── test_predict.py
│
├── requirements.txt
├── Makefile
└── README.md

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd drug-classification-mlops
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train Model

```bash
make train
```

This trains a Random Forest classifier and saves the model artifact.

## Evaluate Model

```bash
make evaluate
```

Outputs:

- Accuracy report
- Confusion matrix visualization

## Run Tests

```bash
make test
```

## Launch Web App

```bash
streamlit run app/streamlit_app.py
```

## Technologies

- Python
- Pandas
- Scikit-learn
- Joblib
- Pytest
- Streamlit
- GitHub Actions

## Results

Current model accuracy:

97.5%

## Future Improvements

- Model versioning with MLflow
- Docker containerization
- Cloud deployment
- Automated retraining pipeline
- Data validation with Great Expectations
