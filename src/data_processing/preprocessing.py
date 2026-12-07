from pathlib import Path
import re

import pandas as pd
from hazm import Normalizer, word_tokenize
from sklearn.model_selection import train_test_split


RAW_PATH = Path("data/raw/Snappfood_Sentiment_Analysis.csv")
PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")

normalizer = Normalizer()


def load_snappfood_dataset(path: str | Path) -> pd.DataFrame:
    """
    Load and repair the Snappfood dataset.
    """

    df = pd.read_csv(
        path,
        sep="\t",
        encoding="utf-8",
        engine="python"
    )

    if "Unnamed: 0" in df.columns:
        shifted_mask = (
            df["Unnamed: 0"].notna()
            & df["comment"].isin(["HAPPY", "SAD"])
            & df["label"].astype(str).isin(["0", "1"])
            & df["label_id"].isna()
        )

        print(f"Shifted rows found: {shifted_mask.sum()}")

        df.loc[shifted_mask, "label_id"] = df.loc[shifted_mask, "label"].astype(float)
        df.loc[shifted_mask, "label"] = df.loc[shifted_mask, "comment"].astype(str)
        df.loc[shifted_mask, "comment"] = df.loc[shifted_mask, "Unnamed: 0"].astype(str)

        df = df.drop(columns=["Unnamed: 0"])

    df = df[["comment", "label", "label_id"]].copy()

    df["comment"] = df["comment"].astype(str)
    df["label"] = df["label"].astype(str)
    df["label_id"] = df["label_id"].astype(int)

    return df


def clean_text(text: str) -> str:
    """
    Light Persian text preprocessing.

    We intentionally avoid aggressive sentiment-destroying steps.
    For example, we do not remove all punctuation or repeated letters yet.
    """

    text = str(text)

    text = normalizer.normalize(text)

    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    text = re.sub(r"\S+@\S+", " ", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Replace Persian and English digits with a shared token
    text = re.sub(r"[0-9۰-۹]+", " NUM ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize(text: str) -> str:
    """
    Tokenize text and store tokens as a space-separated string.
    This is easier to save in CSV and later use for Word2Vec.
    """

    tokens = word_tokenize(text)
    return " ".join(tokens)


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean, validate, and prepare the final dataframe.
    Tokenization is postponed to Phase 2.
    """

    # Remove empty comments
    df = df.dropna(subset=["comment", "label", "label_id"]).copy()
    df = df[df["comment"].str.strip().str.len() > 0].copy()

    # Keep only valid labels
    df = df[df["label"].isin(["HAPPY", "SAD"])].copy()
    df = df[df["label_id"].isin([0, 1])].copy()

    # Add explicit readable sentiment names
    df["sentiment"] = df["label"].map({
        "HAPPY": "positive",
        "SAD": "negative"
    })

    # Keep dataset label_id as target
    df["target"] = df["label_id"]

    print("Cleaning text...")
    df["clean_text"] = df["comment"].apply(clean_text)

    # Remove rows that became empty after cleaning
    df = df[df["clean_text"].str.len() > 0].copy()

    # Remove exact duplicate comments with same target
    before_duplicates = len(df)
    df = df.drop_duplicates(subset=["clean_text", "target"]).copy()
    after_duplicates = len(df)

    print(f"Removed duplicate rows: {before_duplicates - after_duplicates}")

    # Remove comments that appear with conflicting labels
    conflict_counts = df.groupby("clean_text")["target"].nunique()
    conflicting_texts = conflict_counts[conflict_counts > 1].index

    print(f"Conflicting duplicated texts: {len(conflicting_texts)}")

    df = df[~df["clean_text"].isin(conflicting_texts)].copy()

    # Length features
    df["char_len"] = df["clean_text"].str.len()
    df["token_len"] = df["clean_text"].str.split().apply(len)

    df = df.reset_index(drop=True)

    return df

def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42
):
    """
    Create stratified train, validation, and test sets.
    """

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["target"]
    )

    adjusted_val_size = val_size / (1.0 - test_size)

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=adjusted_val_size,
        random_state=random_state,
        stratify=train_val_df["target"]
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )


def make_report(df: pd.DataFrame, split_name: str) -> dict:
    return {
        "split": split_name,
        "rows": len(df),
        "positive_rows": (df["sentiment"] == "positive").sum(),
        "negative_rows": (df["sentiment"] == "negative").sum(),
        "target_0_rows": (df["target"] == 0).sum(),
        "target_1_rows": (df["target"] == 1).sum(),
        "avg_char_len": df["char_len"].mean(),
        "avg_token_len": df["token_len"].mean(),
        "min_token_len": df["token_len"].min(),
        "max_token_len": df["token_len"].max(),
    }


def validate_final_data(df: pd.DataFrame) -> None:
    print("\nFinal dataset validation")
    print("-" * 30)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    print("\nTarget distribution:")
    print(df["target"].value_counts())

    print("\nSample rows:")
    print(df[["comment", "clean_text", "sentiment", "target"]].head())


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_snappfood_dataset(RAW_PATH)
    df = prepare_dataset(df)

    validate_final_data(df)

    train_df, val_df, test_df = split_dataset(df)

    report = pd.DataFrame([
        make_report(df, "full"),
        make_report(train_df, "train"),
        make_report(val_df, "val"),
        make_report(test_df, "test"),
    ])

    df.to_csv(PROCESSED_DIR / "cleaned_full.csv", index=False, encoding="utf-8")
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False, encoding="utf-8")
    report.to_csv(RESULTS_DIR / "phase1_dataset_report.csv", index=False, encoding="utf-8")

    print("\nSaved files:")
    print(PROCESSED_DIR / "cleaned_full.csv")
    print(PROCESSED_DIR / "train.csv")
    print(PROCESSED_DIR / "val.csv")
    print(PROCESSED_DIR / "test.csv")
    print(RESULTS_DIR / "phase1_dataset_report.csv")


if __name__ == "__main__":
    main()
