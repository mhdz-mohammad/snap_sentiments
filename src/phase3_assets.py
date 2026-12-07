from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


RESULTS_DIR = Path("results/phase3")
REPORT_DIR = Path("report/phase3_assets")
TABLE_DIR = REPORT_DIR / "tables"
FIGURE_DIR = REPORT_DIR / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def export_results_table():
    results = pd.read_csv(RESULTS_DIR / "phase3_baseline_results.csv")

    display_cols = [
        "feature_type",
        "model_name",
        "val_accuracy",
        "val_precision_macro",
        "val_recall_macro",
        "val_f1_macro",
        "test_accuracy",
        "test_precision_macro",
        "test_recall_macro",
        "test_f1_macro",
    ]

    table = results[display_cols].copy()

    rename_map = {
        "feature_type": "Vectorization",
        "model_name": "Model",
        "val_accuracy": "Val Acc.",
        "val_precision_macro": "Val Prec.",
        "val_recall_macro": "Val Recall",
        "val_f1_macro": "Val F1",
        "test_accuracy": "Test Acc.",
        "test_precision_macro": "Test Prec.",
        "test_recall_macro": "Test Recall",
        "test_f1_macro": "Test F1",
    }

    table = table.rename(columns=rename_map)

    numeric_cols = table.select_dtypes(include="number").columns
    table[numeric_cols] = table[numeric_cols].round(4)

    latex = table.to_latex(
        index=False,
        escape=True,
        longtable=True,
        caption=None,
        label=None,
    )

    output_path = TABLE_DIR / "phase3_full_results_table.tex"
    output_path.write_text(latex, encoding="utf-8")

    print(f"Saved: {output_path}")


def export_confusion_matrices():
    results = pd.read_csv(RESULTS_DIR / "phase3_baseline_results.csv")

    for _, row in results.iterrows():
        feature_type = row["feature_type"]
        model_name = row["model_name"]

        experiment_name = f"{feature_type}_{model_name}"

        cm_path = RESULTS_DIR / f"{experiment_name}_test_confusion_matrix.npy"

        if not cm_path.exists():
            print(f"Missing: {cm_path}")
            continue

        cm = np.load(cm_path)

        fig, ax = plt.subplots(figsize=(5, 4))

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["HAPPY/0", "SAD/1"]
        )

        disp.plot(ax=ax, values_format="d", colorbar=False)
        ax.set_title(f"{feature_type} + {model_name}")

        plt.tight_layout()

        output_path = FIGURE_DIR / f"{experiment_name}_confusion_matrix.png"
        plt.savefig(output_path, dpi=300)
        plt.close()

        print(f"Saved: {output_path}")


def main():
    export_results_table()
    export_confusion_matrices()


if __name__ == "__main__":
    main()