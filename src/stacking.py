from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


FEATURE_DIR = Path("../data/features")
PROCESSED_DIR = Path("../data/processed")
BASELINE_MODEL_DIR = Path("../models/baselines")
STACKING_MODEL_DIR = Path("../models/stacking")
RESULTS_DIR = Path("../results/phase5")

STACKING_MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


BASE_MODELS = [
    {
        "name": "tfidf_sgd_logistic",
        "feature_type": "tfidf",
        "model_path": BASELINE_MODEL_DIR / "tfidf_sgd_logistic.joblib",
    },
    {
        "name": "tfidf_logistic_regression",
        "feature_type": "tfidf",
        "model_path": BASELINE_MODEL_DIR / "tfidf_logistic_regression.joblib",
    },
    {
        "name": "count_naive_bayes",
        "feature_type": "count",
        "model_path": BASELINE_MODEL_DIR / "count_naive_bayes.joblib",
    },
    {
        "name": "word2vec_logistic_regression",
        "feature_type": "word2vec",
        "model_path": BASELINE_MODEL_DIR / "word2vec_logistic_regression.joblib",
    },
]


def load_labels():
    y_val = np.load(FEATURE_DIR / "y_val.npy")
    y_test = np.load(FEATURE_DIR / "y_test.npy")
    return y_val, y_test


def load_processed_data():
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    return val_df, test_df


def load_features(feature_type):
    if feature_type == "count":
        X_val = sparse.load_npz(FEATURE_DIR / "count" / "val_count.npz")
        X_test = sparse.load_npz(FEATURE_DIR / "count" / "test_count.npz")

    elif feature_type == "tfidf":
        X_val = sparse.load_npz(FEATURE_DIR / "tfidf" / "val_tfidf.npz")
        X_test = sparse.load_npz(FEATURE_DIR / "tfidf" / "test_tfidf.npz")

    elif feature_type == "word2vec":
        X_val = np.load(FEATURE_DIR / "word2vec" / "val_word2vec.npy")
        X_test = np.load(FEATURE_DIR / "word2vec" / "test_word2vec.npy")

    else:
        raise ValueError(f"Unknown feature type: {feature_type}")

    return X_val, X_test


def get_positive_class_score(model, X):
    """
    Return score/probability for class 1.

    All selected base models support predict_proba.
    This helper also supports decision_function just in case.
    """

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)

        # Find column index for class 1
        class_list = list(model.classes_)
        positive_index = class_list.index(1)

        return probabilities[:, positive_index]

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)

        # Convert scores to a probability-like range using sigmoid
        return 1.0 / (1.0 + np.exp(-scores))

    raise ValueError("Model does not support predict_proba or decision_function.")


def build_meta_features():
    """
    Create validation and test meta-features from base model predictions.
    """

    meta_val_columns = []
    meta_test_columns = []
    column_names = []

    for model_info in BASE_MODELS:
        name = model_info["name"]
        feature_type = model_info["feature_type"]
        model_path = model_info["model_path"]

        print(f"\nLoading base model: {name}")
        print(f"Model path: {model_path}")

        if not model_path.exists():
            raise FileNotFoundError(f"Base model was not found: {model_path}")

        model = joblib.load(model_path)

        X_val, X_test = load_features(feature_type)

        val_score = get_positive_class_score(model, X_val)
        test_score = get_positive_class_score(model, X_test)

        meta_val_columns.append(val_score)
        meta_test_columns.append(test_score)
        column_names.append(name)

        print(f"{name} validation score shape: {val_score.shape}")
        print(f"{name} test score shape: {test_score.shape}")

    X_meta_val = np.column_stack(meta_val_columns)
    X_meta_test = np.column_stack(meta_test_columns)

    return X_meta_val, X_meta_test, column_names


def infer_target_names(df):
    """
    Infer class names from processed dataframe.

    Your dataset probably uses:
        HAPPY -> positive -> 0
        SAD   -> negative -> 1

    But this function reads the mapping from the saved processed data.
    """

    mapping_df = (
        df[["target", "sentiment"]]
        .drop_duplicates()
        .sort_values("target")
    )

    labels = mapping_df["target"].to_list()
    target_names = mapping_df["sentiment"].to_list()

    return labels, target_names


def evaluate_predictions(y_true, y_pred, y_score, labels, target_names):
    accuracy = accuracy_score(y_true, y_pred)

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    metrics = {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
    }

    return metrics, report, cm


def save_confusion_matrix_plot(cm, labels, target_names):
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=target_names,
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    display.plot(ax=ax, values_format="d")
    ax.set_title("Stacking Model - Test Confusion Matrix")
    plt.tight_layout()

    output_path = RESULTS_DIR / "stacking_confusion_matrix.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved confusion matrix plot to: {output_path}")


def save_predictions(test_df, y_test, y_pred, y_score, X_meta_test, meta_column_names):
    predictions_df = test_df.copy()

    predictions_df["true_target"] = y_test
    predictions_df["predicted_target"] = y_pred
    predictions_df["stacking_probability_class_1"] = y_score

    for idx, column_name in enumerate(meta_column_names):
        predictions_df[f"{column_name}_prob_class_1"] = X_meta_test[:, idx]

    predictions_df["is_correct"] = (
        predictions_df["true_target"] == predictions_df["predicted_target"]
    )

    output_path = RESULTS_DIR / "stacking_test_predictions.csv"
    predictions_df.to_csv(output_path, index=False, encoding="utf-8")

    wrong_output_path = RESULTS_DIR / "stacking_wrong_predictions.csv"
    predictions_df[~predictions_df["is_correct"]].to_csv(
        wrong_output_path,
        index=False,
        encoding="utf-8",
    )

    print(f"Saved test predictions to: {output_path}")
    print(f"Saved wrong predictions to: {wrong_output_path}")


def save_baseline_comparison(stacking_metrics):
    baseline_path = Path("../results/phase3/phase3_baseline_results.csv")

    if not baseline_path.exists():
        print("Phase 3 baseline results file was not found. Skipping comparison.")
        return

    baseline_df = pd.read_csv(baseline_path)

    best_baseline = baseline_df.sort_values(
        "val_f1_macro",
        ascending=False,
    ).iloc[0]

    comparison_df = pd.DataFrame([
        {
            "system": "best_baseline",
            "feature_type": best_baseline["feature_type"],
            "model_name": best_baseline["model_name"],
            "test_accuracy": best_baseline["test_accuracy"],
            "test_f1_macro": best_baseline["test_f1_macro"],
        },
        {
            "system": "stacking",
            "feature_type": "mixed",
            "model_name": "meta_logistic_regression",
            "test_accuracy": stacking_metrics["accuracy"],
            "test_f1_macro": stacking_metrics["f1_macro"],
        },
    ])

    comparison_path = RESULTS_DIR / "baseline_vs_stacking.csv"
    comparison_df.to_csv(comparison_path, index=False, encoding="utf-8")

    print(f"Saved baseline comparison to: {comparison_path}")
    print("\nBaseline vs Stacking:")
    print(comparison_df)


def main():
    y_val, y_test = load_labels()
    val_df, test_df = load_processed_data()

    labels, target_names = infer_target_names(test_df)

    print("Target labels:", labels)
    print("Target names:", target_names)

    print("\nBuilding meta-features...")
    X_meta_val, X_meta_test, meta_column_names = build_meta_features()

    print("\nMeta-feature columns:")
    print(meta_column_names)

    print("\nX_meta_val shape:", X_meta_val.shape)
    print("X_meta_test shape:", X_meta_test.shape)

    meta_model = LogisticRegression(
        C=1.0,
        solver="liblinear",
        max_iter=1000,
        random_state=42,
    )

    print("\nTraining stacking meta-model...")
    meta_model.fit(X_meta_val, y_val)

    meta_model_path = STACKING_MODEL_DIR / "meta_logistic_regression.joblib"
    joblib.dump(meta_model, meta_model_path)

    print(f"Saved meta-model to: {meta_model_path}")

    y_test_pred = meta_model.predict(X_meta_test)

    positive_index = list(meta_model.classes_).index(1)
    y_test_score = meta_model.predict_proba(X_meta_test)[:, positive_index]

    test_metrics, test_report, test_cm = evaluate_predictions(
        y_true=y_test,
        y_pred=y_test_pred,
        y_score=y_test_score,
        labels=labels,
        target_names=target_names,
    )

    print("\nStacking test metrics:")
    for key, value in test_metrics.items():
        print(f"{key}: {value:.6f}")

    print("\nStacking test confusion matrix:")
    print(test_cm)

    results_df = pd.DataFrame([
        {
            "model": "stacking_meta_logistic_regression",
            **test_metrics,
        }
    ])

    results_path = RESULTS_DIR / "stacking_results.csv"
    results_df.to_csv(results_path, index=False, encoding="utf-8")

    report_path = RESULTS_DIR / "stacking_classification_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(test_report, f, ensure_ascii=False, indent=4)

    cm_path = RESULTS_DIR / "stacking_confusion_matrix.npy"
    np.save(cm_path, test_cm)

    save_confusion_matrix_plot(
        cm=test_cm,
        labels=labels,
        target_names=target_names,
    )

    save_predictions(
        test_df=test_df,
        y_test=y_test,
        y_pred=y_test_pred,
        y_score=y_test_score,
        X_meta_test=X_meta_test,
        meta_column_names=meta_column_names,
    )

    save_baseline_comparison(test_metrics)

    print("\nSaved files:")
    print(results_path)
    print(report_path)
    print(cm_path)
    print(RESULTS_DIR / "stacking_confusion_matrix.png")
    print(RESULTS_DIR / "stacking_test_predictions.csv")
    print(RESULTS_DIR / "stacking_wrong_predictions.csv")
    print(STACKING_MODEL_DIR / "meta_logistic_regression.joblib")


if __name__ == "__main__":
    main()