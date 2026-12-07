from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from gensim.models import Word2Vec
from tqdm import tqdm


PROCESSED_DIR = Path("../data/processed")
FEATURE_DIR = Path("../data/features")
MODEL_DIR = Path("../models/vectorizers")
RESULTS_DIR = Path("../results")


def load_splits():
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    for df in [train_df, val_df, test_df]:
        df["clean_text"] = df["clean_text"].fillna("").astype(str)

    X_train_text = train_df["clean_text"]
    X_val_text = val_df["clean_text"]
    X_test_text = test_df["clean_text"]

    y_train = train_df["target"].to_numpy()
    y_val = val_df["target"].to_numpy()
    y_test = test_df["target"].to_numpy()

    return train_df, val_df, test_df, X_train_text, X_val_text, X_test_text, y_train, y_val, y_test


def create_count_features(X_train_text, X_val_text, X_test_text):
    vectorizer = CountVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.90,
        max_features=50000,
        token_pattern=r"(?u)\b\w+\b"
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)

    return vectorizer, X_train, X_val, X_test


def create_tfidf_features(X_train_text, X_val_text, X_test_text):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.90,
        max_features=50000,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b"
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)

    return vectorizer, X_train, X_val, X_test


def simple_tokenize(text: str):
    """
    Fast tokenization for Word2Vec.

    Since clean_text is already normalized, simple whitespace splitting is a
    reasonable first baseline. If needed, we can later replace this with Hazm.
    """
    return str(text).split()


def train_word2vec(train_texts):
    train_tokens = [simple_tokenize(text) for text in tqdm(train_texts, desc="Tokenizing train text")]

    model = Word2Vec(
        sentences=train_tokens,
        vector_size=100,
        window=5,
        min_count=2,
        workers=4,
        sg=1,
        epochs=10,
        seed=42
    )

    return model, train_tokens


def text_to_avg_vector(text, model, vector_size):
    tokens = simple_tokenize(text)

    vectors = [
        model.wv[token]
        for token in tokens
        if token in model.wv
    ]

    if len(vectors) == 0:
        return np.zeros(vector_size, dtype=np.float32)

    return np.mean(vectors, axis=0).astype(np.float32)


def create_word2vec_features(model, X_train_text, X_val_text, X_test_text):
    vector_size = model.vector_size

    X_train = np.vstack([
        text_to_avg_vector(text, model, vector_size)
        for text in tqdm(X_train_text, desc="Creating train Word2Vec features")
    ])

    X_val = np.vstack([
        text_to_avg_vector(text, model, vector_size)
        for text in tqdm(X_val_text, desc="Creating val Word2Vec features")
    ])

    X_test = np.vstack([
        text_to_avg_vector(text, model, vector_size)
        for text in tqdm(X_test_text, desc="Creating test Word2Vec features")
    ])

    return X_train, X_val, X_test


def save_sparse_features(name, X_train, X_val, X_test):
    output_dir = FEATURE_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(output_dir / f"train_{name}.npz", X_train)
    sparse.save_npz(output_dir / f"val_{name}.npz", X_val)
    sparse.save_npz(output_dir / f"test_{name}.npz", X_test)


def save_dense_features(name, X_train, X_val, X_test):
    output_dir = FEATURE_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / f"train_{name}.npy", X_train)
    np.save(output_dir / f"val_{name}.npy", X_val)
    np.save(output_dir / f"test_{name}.npy", X_test)


def make_feature_report(rows):
    report = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(RESULTS_DIR / "phase2_feature_report.csv", index=False)
    return report


def main():
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    (
        train_df,
        val_df,
        test_df,
        X_train_text,
        X_val_text,
        X_test_text,
        y_train,
        y_val,
        y_test,
    ) = load_splits()

    np.save(FEATURE_DIR / "y_train.npy", y_train)
    np.save(FEATURE_DIR / "y_val.npy", y_val)
    np.save(FEATURE_DIR / "y_test.npy", y_test)

    report_rows = []

    print("\nCreating CountVectorizer features...")
    count_vectorizer, X_train_count, X_val_count, X_test_count = create_count_features(
        X_train_text,
        X_val_text,
        X_test_text
    )

    save_sparse_features("count", X_train_count, X_val_count, X_test_count)
    joblib.dump(count_vectorizer, MODEL_DIR / "count_vectorizer.joblib")

    report_rows.append({
        "feature_type": "CountVectorizer",
        "train_shape": X_train_count.shape,
        "val_shape": X_val_count.shape,
        "test_shape": X_test_count.shape,
        "vocabulary_size": len(count_vectorizer.vocabulary_),
        "feature_format": "sparse"
    })

    print("\nCreating TF-IDF features...")
    tfidf_vectorizer, X_train_tfidf, X_val_tfidf, X_test_tfidf = create_tfidf_features(
        X_train_text,
        X_val_text,
        X_test_text
    )

    save_sparse_features("tfidf", X_train_tfidf, X_val_tfidf, X_test_tfidf)
    joblib.dump(tfidf_vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")

    report_rows.append({
        "feature_type": "TF-IDF",
        "train_shape": X_train_tfidf.shape,
        "val_shape": X_val_tfidf.shape,
        "test_shape": X_test_tfidf.shape,
        "vocabulary_size": len(tfidf_vectorizer.vocabulary_),
        "feature_format": "sparse"
    })

    print("\nTraining Word2Vec model...")
    word2vec_model, _ = train_word2vec(X_train_text)
    word2vec_model.save(str(MODEL_DIR / "word2vec.model"))

    print("\nCreating Word2Vec document features...")
    X_train_w2v, X_val_w2v, X_test_w2v = create_word2vec_features(
        word2vec_model,
        X_train_text,
        X_val_text,
        X_test_text
    )

    save_dense_features("word2vec", X_train_w2v, X_val_w2v, X_test_w2v)

    report_rows.append({
        "feature_type": "Word2Vec-average",
        "train_shape": X_train_w2v.shape,
        "val_shape": X_val_w2v.shape,
        "test_shape": X_test_w2v.shape,
        "vocabulary_size": len(word2vec_model.wv),
        "feature_format": "dense"
    })

    report = make_feature_report(report_rows)

    print("\nPhase 2 feature report:")
    print(report)

    print("\nSaved all Phase 2 features successfully.")


if __name__ == "__main__":
    main()
