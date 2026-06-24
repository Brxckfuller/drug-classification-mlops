# Drug Classification MLOps Pipeline

This project predicts the most appropriate drug for a patient using basic clinical information such as age, sex, blood pressure, cholesterol level, and sodium-to-potassium ratio.

The project was built to practise machine learning engineering and MLOps concepts including model training, testing, evaluation, CI/CD automation, and deployment through a simple web application.

---

## Project Overview

The workflow consists of:

- Data loading and preprocessing
- Model training using Random Forest
- Automated model evaluation
- Unit testing with Pytest
- Continuous Integration with GitHub Actions
- Interactive prediction interface with Streamlit

---

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Joblib
- Pytest
- Streamlit
- Matplotlib
- GitHub Actions

---

## Repository Structure

```text
drug-classification-mlops/
│
├── .github/
│   └── workflows/
│       └── ci.yml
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
│   ├── __init__.py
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
```

---

## Model Performance

Current model performance:

```text
Accuracy: 97.5%
```

The evaluation pipeline automatically generates:

- Accuracy report
- Confusion matrix
- Performance metrics

Outputs are stored in the `reports/` directory.

---

## Running the Project

### Clone the repository

```bash
git clone https://github.com/Brxckfuller/drug-classification-mlops.git

cd drug-classification-mlops
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train the model

```bash
make train
```

### Run tests

```bash
make test
```

### Evaluate the model

```bash
make evaluate
```

### Launch the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

---

## Continuous Integration

GitHub Actions automatically runs the pipeline whenever code is pushed to the repository.

The workflow performs the following steps:

1. Install dependencies
2. Train the model
3. Run automated tests
4. Evaluate model performance

This ensures that every change is validated before being merged into the main codebase.

---

## Streamlit Application

The web application allows users to enter:

- Age
- Sex
- Blood Pressure
- Cholesterol Level
- Sodium-to-Potassium Ratio

The trained model then predicts the most appropriate drug classification in real time.

---

## Example Prediction

Input:

```text
Age: 45
Sex: M
Blood Pressure: HIGH
Cholesterol: HIGH
Na_to_K Ratio: 15.5
```

Output:

```text
Predicted Drug: DrugY
```

---

## Testing

Unit tests are implemented using Pytest.

Run the test suite with:

```bash
make test
```

Current status:

```text
1 test passed
```
---

## Author

Brock Fuller

Master of Artificial Intelligence – RMIT University
