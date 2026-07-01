# Drug Classification Model

This project predicts an appropriate drug class from patient clinical information such as age, sex, blood pressure, cholesterol level and sodium-to-potassium ratio.

The project was built to practise the complete machine learning workflow, including preprocessing, model training, evaluation, testing and deployment through a simple Streamlit application.

---

## Features

- Trains a Random Forest classifier on patient clinical data
- Saves the trained model using Joblib
- Generates evaluation metrics and a confusion matrix
- Provides predictions through a Streamlit web application
- Includes automated tests with Pytest
- Uses GitHub Actions for continuous integration

---

## Technologies

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib
- Pytest
- GitHub Actions

---

## Project Structure

```text
drug-classification-mlops/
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
```

---

## Model Performance

Current model accuracy:

```
Accuracy: 97.5%
```

The evaluation pipeline generates:

- Accuracy report
- Confusion matrix
- Performance metrics

Outputs are saved in the `reports/` directory.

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

### Evaluate the model

```bash
make evaluate
```

### Run the test suite

```bash
make test
```

### Launch the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

---

## Continuous Integration

GitHub Actions automatically runs the project workflow whenever code is pushed to the repository.

The workflow:

- installs project dependencies
- trains the model
- runs automated tests
- evaluates model performance

---

## Streamlit Application

The web application allows users to enter:

- Age
- Sex
- Blood Pressure
- Cholesterol Level
- Sodium-to-Potassium Ratio

The trained model predicts the most likely drug class from the supplied patient information.

---

## Example Prediction

**Input**

```
Age: 45
Sex: M
Blood Pressure: HIGH
Cholesterol: HIGH
Na_to_K Ratio: 15.5
```

**Prediction**

```
Predicted Drug: DrugY
```

---

## Testing

Automated tests are written using Pytest.

Run the tests with:

```bash
make test
```

Current status:

```
1 test passed
```

---

## Author

Brock Fuller

Master of Artificial Intelligence — RMIT University
