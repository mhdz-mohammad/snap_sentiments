from pathlib import Path
import time
import json

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from sklearn.linear_model import LogisticRegression, SGDClassifier, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB, GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)


FEATURE_DIR = Path("../data/features")
MODEL_DIR = Path("../models/baselines")
RESULTS_DIR = Path("../results/phase3")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_labels():
    y_train = np.load(FEATURE_DIR / "y_train.npy")
    y_val = np.load(FEATURE_DIR / "y_val.npy")
    y_test = np.load(FEATURE_DIR / "y_test.npy")

    return y_train, y_val, y_test


def load_feature_set(feature_name):
    if feature_name in ["count", "tfidf"]:
        X_train = sparse.load_npz(FEATURE_DIR / feature_name / f"train_{feature_name}.npz")
        X_val = sparse.load_npz(FEATURE_DIR / feature_name / f"val_{feature_name}.npz")
        X_test = sparse.load_npz(FEATURE_DIR / feature_name / f"test_{feature_name}.npz")

    elif feature_name == "word2vec":
        X_train = np.load(FEATURE_DIR / feature_name / "train_word2vec.npy")
        X_val = np.load(FEATURE_DIR / feature_name / "val_word2vec.npy")
        X_test = np.load(FEATURE_DIR / feature_name / "test_word2vec.npy")

    else:
        raise ValueError(f"Unknown feature set: {feature_name}")

    return X_train, X_val, X_test


def get_models(feature_name):
    """
    Return five strong classical baseline models.

    For CountVectorizer and TF-IDF, features are sparse and non-negative.
    For Word2Vec, features are dense and may contain negative values.
    """

    models = {
        "logistic_regression": LogisticRegression(
            C=2.0,
            max_iter=3000,
            solver="liblinear",
            random_state=42,
        ),

        "linear_svm": LinearSVC(
            C=1.0,
            max_iter=5000,
            random_state=42,
        ),

        "sgd_logistic": SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-5,
            max_iter=2000,
            tol=1e-4,
            random_state=42,
            n_jobs=-1,
        ),

        "ridge_classifier": RidgeClassifier(
            alpha=1.0,
        ),
    }

    if feature_name in ["count", "tfidf"]:
        models["naive_bayes"] = ComplementNB(
            alpha=0.5
        )

    elif feature_name == "word2vec":
        models["naive_bayes"] = GaussianNB()

    return models


def evaluate_model(model, X, y, split_name):
    start_time = time.time()
    y_pred = model.predict(X)
    prediction_time = time.time() - start_time

    accuracy = accuracy_score(y, y_pred)

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y,
        y_pred,
        average="macro",
        zero_division=0,
    )

    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    report = classification_report(
        y,
        y_pred,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(y, y_pred)

    metrics = {
        f"{split_name}_accuracy": accuracy,
        f"{split_name}_precision_macro": precision_macro,
        f"{split_name}_recall_macro": recall_macro,
        f"{split_name}_f1_macro": f1_macro,
        f"{split_name}_precision_weighted": precision_weighted,
        f"{split_name}_recall_weighted": recall_weighted,
        f"{split_name}_f1_weighted": f1_weighted,
        f"{split_name}_prediction_time_sec": prediction_time,
    }

    return metrics, report, cm


def train_one_model(feature_name, model_name, model, X_train, y_train, X_val, y_val, X_test, y_test):
    print(f"\nTraining: {feature_name} + {model_name}")

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    print(f"Training time: {training_time:.2f} seconds")

    val_metrics, val_report, val_cm = evaluate_model(
        model,
        X_val,
        y_val,
        "val",
    )

    test_metrics, test_report, test_cm = evaluate_model(
        model,
        X_test,
        y_test,
        "test",
    )

    result_row = {
        "feature_type": feature_name,
        "model_name": model_name,
        "training_time_sec": training_time,
        **val_metrics,
        **test_metrics,
    }

    model_path = MODEL_DIR / f"{feature_name}_{model_name}.joblib"
    joblib.dump(model, model_path)

    result_row["model_path"] = str(model_path)

    experiment_name = f"{feature_name}_{model_name}"

    np.save(RESULTS_DIR / f"{experiment_name}_val_confusion_matrix.npy", val_cm)
    np.save(RESULTS_DIR / f"{experiment_name}_test_confusion_matrix.npy", test_cm)

    with open(RESULTS_DIR / f"{experiment_name}_val_report.json", "w", encoding="utf-8") as f:
        json.dump(val_report, f, ensure_ascii=False, indent=4)

    with open(RESULTS_DIR / f"{experiment_name}_test_report.json", "w", encoding="utf-8") as f:
        json.dump(test_report, f, ensure_ascii=False, indent=4)

    print(f"Validation accuracy: {val_metrics['val_accuracy']:.4f}")
    print(f"Validation macro-F1: {val_metrics['val_f1_macro']:.4f}")
    print(f"Test accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"Test macro-F1: {test_metrics['test_f1_macro']:.4f}")

    return result_row


def main():
    y_train, y_val, y_test = load_labels()

    all_results = []

    feature_sets = ["count", "tfidf", "word2vec"]

    for feature_name in feature_sets:
        print("\n" + "=" * 70)
        print(f"Feature set: {feature_name}")
        print("=" * 70)

        X_train, X_val, X_test = load_feature_set(feature_name)

        print("Train shape:", X_train.shape)
        print("Val shape:", X_val.shape)
        print("Test shape:", X_test.shape)

        models = get_models(feature_name)

        for model_name, model in models.items():
            result_row = train_one_model(
                feature_name=feature_name,
                model_name=model_name,
                model=model,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
            )

            all_results.append(result_row)

    results_df = pd.DataFrame(all_results)

    results_df = results_df.sort_values(
        by="val_f1_macro",
        ascending=False,
    )

    results_path = RESULTS_DIR / "phase3_baseline_results.csv"
    results_df.to_csv(results_path, index=False, encoding="utf-8")

    print("\n" + "=" * 70)
    print("Final Phase 3 results sorted by validation macro-F1")
    print("=" * 70)

    display_columns = [
        "feature_type",
        "model_name",
        "val_accuracy",
        "val_f1_macro",
        "test_accuracy",
        "test_f1_macro",
        "training_time_sec",
    ]

    print(results_df[display_columns])

    print(f"\nSaved results to: {results_path}")


if __name__ == "__main__":
    main()