from pathlib import Path
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "model.joblib"

model = joblib.load(MODEL_PATH)


def predict_drug(age, sex, bp, cholesterol, na_to_k):
    input_data = pd.DataFrame([
        {
            "Age": age,
            "Sex": sex,
            "BP": bp,
            "Cholesterol": cholesterol,
            "Na_to_K": na_to_k,
        }
    ])

    prediction = model.predict(input_data)[0]
    return prediction


if __name__ == "__main__":
    result = predict_drug(
        age=45,
        sex="M",
        bp="HIGH",
        cholesterol="HIGH",
        na_to_k=15.5,
    )

    print(f"Predicted drug: {result}")