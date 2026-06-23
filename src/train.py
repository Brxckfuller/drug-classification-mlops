import pandas as pd
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Load data

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "drug200.csv"

df = pd.read_csv(DATA_PATH)

X = df.drop("Drug", axis=1)
y = df["Drug"]

categorical_features = ["Sex", "BP", "Cholesterol"]
numeric_features = ["Age", "Na_to_K"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

model.fit(X, y)

MODEL_PATH = BASE_DIR / "models" / "model.joblib"
MODEL_PATH.parent.mkdir(exist_ok=True)

joblib.dump(model, MODEL_PATH)

print(f"Model saved to {MODEL_PATH}")