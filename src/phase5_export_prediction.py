from pathlib import Path

import numpy as np
import pandas as pd


# =========================
# Configuration
# =========================

PREDICTIONS_PATH = Path("results/phase5/stacking_test_predictions.csv")
OUTPUT_DIR = Path("results/phase5/example_tables")

N_PER_GROUP = 4
MAX_COMMENT_LENGTH = 110

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Utility functions
# =========================

def latex_escape(text):
    """
    Escape LaTeX special characters while preserving Persian text.
    """
    text = str(text)

    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


def shorten_text(text, max_len=110):
    """
    Shorten long comments for LaTeX tables.
    """
    text = str(text).replace("\n", " ").replace("\r", " ")
    text = " ".join(text.split())

    if len(text) <= max_len:
        return text

    return text[:max_len] + "..."


def make_bool_column(series):
    """
    Convert possible string/bool values to real boolean values.
    """
    if series.dtype == bool:
        return series

    return series.astype(str).str.lower().map({
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    })


def build_target_mapping(df):
    """
    Build target-to-sentiment mapping.

    Expected:
        0 -> positive
        1 -> negative

    But this function tries to infer it from the dataframe first.
    """
    if {"target", "sentiment"}.issubset(df.columns):
        mapping = (
            df[["target", "sentiment"]]
            .drop_duplicates()
            .sort_values("target")
            .set_index("target")["sentiment"]
            .to_dict()
        )

        if len(mapping) == 2:
            return mapping

    return {
        0: "positive",
        1: "negative",
    }


def prepare_prediction_dataframe(path):
    df = pd.read_csv(path)

    required_columns = {
        "comment",
        "true_target",
        "predicted_target",
        "stacking_probability_class_1",
        "is_correct",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns in predictions file: {missing_columns}")

    df["true_target"] = df["true_target"].astype(int)
    df["predicted_target"] = df["predicted_target"].astype(int)
    df["is_correct"] = make_bool_column(df["is_correct"])

    target_to_sentiment = build_target_mapping(df)

    df["true_sentiment"] = df["true_target"].map(target_to_sentiment)
    df["predicted_sentiment"] = df["predicted_target"].map(target_to_sentiment)

    df["prediction_confidence"] = np.where(
        df["predicted_target"] == 1,
        df["stacking_probability_class_1"],
        1.0 - df["stacking_probability_class_1"],
    )

    df["error_type"] = "correct"

    df.loc[
        (df["true_target"] == 0) & (df["predicted_target"] == 1),
        "error_type"
    ] = "positive_predicted_as_negative"

    df.loc[
        (df["true_target"] == 1) & (df["predicted_target"] == 0),
        "error_type"
    ] = "negative_predicted_as_positive"

    return df


def select_examples(df):
    correct_positive = (
        df[
            (df["is_correct"] == True)
            & (df["true_sentiment"] == "positive")
        ]
        .sort_values("prediction_confidence", ascending=False)
        .head(N_PER_GROUP)
        .copy()
    )

    correct_negative = (
        df[
            (df["is_correct"] == True)
            & (df["true_sentiment"] == "negative")
        ]
        .sort_values("prediction_confidence", ascending=False)
        .head(N_PER_GROUP)
        .copy()
    )

    wrong_positive_to_negative = (
        df[df["error_type"] == "positive_predicted_as_negative"]
        .sort_values("prediction_confidence", ascending=False)
        .head(N_PER_GROUP)
        .copy()
    )

    wrong_negative_to_positive = (
        df[df["error_type"] == "negative_predicted_as_positive"]
        .sort_values("prediction_confidence", ascending=False)
        .head(N_PER_GROUP)
        .copy()
    )

    correct_positive["example_type"] = r"\lr{Correct Positive}"
    correct_negative["example_type"] = r"\lr{Correct Negative}"

    wrong_positive_to_negative["example_type"] = r"\lr{Positive $\rightarrow$ Negative}"
    wrong_negative_to_positive["example_type"] = r"\lr{Negative $\rightarrow$ Positive}"

    correct_examples = pd.concat(
        [correct_positive, correct_negative],
        ignore_index=True,
    )

    wrong_examples = pd.concat(
        [wrong_positive_to_negative, wrong_negative_to_positive],
        ignore_index=True,
    )

    return correct_examples, wrong_examples


def dataframe_to_latex_table(df, output_path):
    """
    Export dataframe as a LaTeX table without caption and label.
    """

    lines = []

    lines.append(r"\begin{center}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{p{0.48\textwidth}ccc}")
    lines.append(r"\hline")
    lines.append(
        r"\textbf{نظر} & "
        r"\textbf{برچسب واقعی} & "
        r"\textbf{برچسب پیش‌بینی‌شده} & "
        r"\textbf{اطمینان} \\"
    )
    lines.append(r"\hline")

    for _, row in df.iterrows():
        comment = latex_escape(shorten_text(row["comment"], MAX_COMMENT_LENGTH))

        true_label = latex_escape(row["true_sentiment"])
        predicted_label = latex_escape(row["predicted_sentiment"])
        confidence = float(row["prediction_confidence"])

        line = (
            f"{comment} & "
            rf"\lr{{{true_label}}} & "
            rf"\lr{{{predicted_label}}} & "
            f"{confidence:.3f} \\\\"
        )

        lines.append(line)

    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{center}")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def dataframe_to_latex_table_with_type(df, output_path):
    """
    Export dataframe as a LaTeX table without caption and label.
    This version includes example type as the first column.
    """

    lines = []

    lines.append(r"\begin{center}")
    lines.append(r"\scriptsize")
    lines.append(r"\begin{tabular}{p{0.23\textwidth}p{0.43\textwidth}ccc}")
    lines.append(r"\hline")
    lines.append(
        r"\textbf{نوع نمونه} & "
        r"\textbf{نظر} & "
        r"\textbf{واقعی} & "
        r"\textbf{پیش‌بینی} & "
        r"\textbf{اطمینان} \\"
    )
    lines.append(r"\hline")

    for _, row in df.iterrows():
        example_type = row["example_type"]
        comment = latex_escape(shorten_text(row["comment"], MAX_COMMENT_LENGTH))

        true_label = latex_escape(row["true_sentiment"])
        predicted_label = latex_escape(row["predicted_sentiment"])
        confidence = float(row["prediction_confidence"])

        line = (
            f"{example_type} & "
            f"{comment} & "
            rf"\lr{{{true_label}}} & "
            rf"\lr{{{predicted_label}}} & "
            f"{confidence:.3f} \\\\"
        )

        lines.append(line)

    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{center}")

    output_path.write_text("\n".join(lines), encoding="utf-8")


# =========================
# Main execution
# =========================

df = prepare_prediction_dataframe(PREDICTIONS_PATH)

correct_examples, wrong_examples = select_examples(df)

correct_output_path = OUTPUT_DIR / "correct_predictions_table.tex"
wrong_output_path = OUTPUT_DIR / "wrong_predictions_table.tex"

dataframe_to_latex_table_with_type(correct_examples, correct_output_path)
dataframe_to_latex_table_with_type(wrong_examples, wrong_output_path)

print("Saved LaTeX tables:")
print(correct_output_path)
print(wrong_output_path)

print("\nCorrect examples:")
print(correct_examples[
    [
        "comment",
        "true_sentiment",
        "predicted_sentiment",
        "prediction_confidence",
        "example_type",
    ]
])

print("\nWrong examples:")
print(wrong_examples[
    [
        "comment",
        "true_sentiment",
        "predicted_sentiment",
        "prediction_confidence",
        "example_type",
    ]
])