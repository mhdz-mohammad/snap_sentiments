from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse


MODEL_PATH = Path("models/baselines/tfidf_sgd_logistic.joblib")
X_TEST_PATH = Path("data/features/tfidf/test_tfidf.npz")
Y_TEST_PATH = Path("data/features/y_test.npy")
TEST_DF_PATH = Path("data/processed/test.csv")

OUTPUT_DIR = Path("results/phase4")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_prediction_confidence(model, X):
    """
    For SGDClassifier with loss='log_loss', predict_proba is available.
    If another model is used later and predict_proba is not available,
    this function falls back to decision_function.
    """

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        confidence = proba.max(axis=1)
        return confidence

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)

        if scores.ndim == 1:
            confidence = np.abs(scores)
        else:
            confidence = np.max(np.abs(scores), axis=1)

        return confidence

    return np.full(X.shape[0], np.nan)


def main():
    model = joblib.load(MODEL_PATH)
    X_test = sparse.load_npz(X_TEST_PATH)
    y_test = np.load(Y_TEST_PATH)

    test_df = pd.read_csv(TEST_DF_PATH)

    y_pred = model.predict(X_test)
    confidence = get_prediction_confidence(model, X_test)

    analysis_df = test_df.copy()
    analysis_df["true_target"] = y_test
    analysis_df["predicted_target"] = y_pred
    analysis_df["confidence"] = confidence
    analysis_df["is_correct"] = analysis_df["true_target"] == analysis_df["predicted_target"]

    # Useful readable labels
    target_to_name = {
        0: "HAPPY / positive",
        1: "SAD / negative",
    }

    analysis_df["true_class"] = analysis_df["true_target"].map(target_to_name)
    analysis_df["predicted_class"] = analysis_df["predicted_target"].map(target_to_name)

    correct_df = analysis_df[analysis_df["is_correct"]].copy()
    wrong_df = analysis_df[~analysis_df["is_correct"]].copy()

    # High-confidence correct predictions
    correct_examples = (
        correct_df
        .sort_values("confidence", ascending=False)
        .groupby("true_target", group_keys=False)
        .head(5)
    )

    # High-confidence wrong predictions are interesting because the model was confidently wrong
    wrong_examples = (
        wrong_df
        .sort_values("confidence", ascending=False)
        .groupby(["true_target", "predicted_target"], group_keys=False)
        .head(5)
    )

    # Save full prediction analysis
    analysis_df.to_csv(
        OUTPUT_DIR / "best_model_all_test_predictions.csv",
        index=False,
        encoding="utf-8"
    )

    # Save selected examples
    correct_examples.to_csv(
        OUTPUT_DIR / "best_model_correct_examples.csv",
        index=False,
        encoding="utf-8"
    )

    wrong_examples.to_csv(
        OUTPUT_DIR / "best_model_wrong_examples.csv",
        index=False,
        encoding="utf-8"
    )

    print("Total test samples:", len(analysis_df))
    print("Correct predictions:", len(correct_df))
    print("Wrong predictions:", len(wrong_df))

    print("\nCorrect examples:")
    print(
        correct_examples[
            ["comment", "true_class", "predicted_class", "confidence"]
        ].head(10)
    )

    print("\nWrong examples:")
    print(
        wrong_examples[
            ["comment", "true_class", "predicted_class", "confidence"]
        ].head(10)
    )

    print("\nSaved files:")
    print(OUTPUT_DIR / "best_model_all_test_predictions.csv")
    print(OUTPUT_DIR / "best_model_correct_examples.csv")
    print(OUTPUT_DIR / "best_model_wrong_examples.csv")


if __name__ == "__main__":
    main()