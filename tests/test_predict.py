from src.predict import predict_drug


def test_predict_drug_returns_valid_class():
    prediction = predict_drug(
        age=45,
        sex="M",
        bp="HIGH",
        cholesterol="HIGH",
        na_to_k=15.5,
    )

    valid_classes = ["DrugY", "drugA", "drugB", "drugC", "drugX"]

    assert prediction in valid_classes