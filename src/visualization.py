"""
visualization.py
----------------
All plotting utilities for the Email Spam Detection project.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pyspark.sql import DataFrame


# ---------------------------------------------------------------------------
# EDA plots
# ---------------------------------------------------------------------------

def plot_class_distribution(emails_df: DataFrame) -> None:
    """Bar chart of Ham vs Spam message counts."""
    class_dist = emails_df.groupBy("label").count().toPandas()

    plt.figure(figsize=(4, 4))
    sns.barplot(x="label", y="count", data=class_dist)
    plt.title("Class Distribution (Ham vs Spam)")
    plt.tight_layout()
    plt.show()


def plot_message_length_distribution(emails_df: DataFrame, sample_fraction: float = 0.2, seed: int = 42) -> None:
    """
    Histogram of message character lengths, coloured by class.

    Samples a fraction of the dataset for performance on large corpora.
    """
    sample_df = emails_df.sample(fraction=sample_fraction, seed=seed)
    msg_len_pd = sample_df.select("msg_len", "label").toPandas()

    plt.figure(figsize=(6, 4))
    sns.histplot(msg_len_pd, x="msg_len", hue="label", bins=40)
    plt.title("Message Length Distribution (Sampled)")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Evaluation plots
# ---------------------------------------------------------------------------

def plot_confusion_matrix(preds: DataFrame, title: str) -> None:
    """
    Render a 2×2 confusion matrix heatmap for a predictions DataFrame.

    Args:
        preds: Spark predictions DataFrame with 'label_index' and 'prediction'.
        title: Chart title (usually the model name).
    """
    cm = preds.groupBy("label_index", "prediction").count().toPandas()
    mat = np.zeros((2, 2))
    for _, row in cm.iterrows():
        mat[int(row["label_index"])][int(row["prediction"])] = row["count"]

    plt.figure(figsize=(4, 4))
    sns.heatmap(mat, annot=True, fmt="g", cmap="Blues",
                xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()


def plot_all_confusion_matrices(predictions: dict) -> None:
    """Plot confusion matrices for every model in the predictions dict."""
    for name, preds in predictions.items():
        plot_confusion_matrix(preds, name)


def plot_roc_curves(predictions: dict) -> None:
    """
    Overlay ROC curves for all models on a single axes.

    Args:
        predictions: Dict of model name → Spark predictions DataFrame.
    """
    from sklearn.metrics import roc_curve

    plt.figure(figsize=(6, 5))

    for name, preds in predictions.items():
        pdf = (
            preds
            .select("label_index", "probability")
            .rdd
            .map(lambda x: (x[0], float(x[1][1])))
            .toDF(["y", "score"])
            .toPandas()
        )
        fpr, tpr, _ = roc_curve(pdf["y"], pdf["score"])
        plt.plot(fpr, tpr, label=name)

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_metrics_comparison(results: pd.DataFrame) -> None:
    """
    Grouped bar chart comparing key metrics across all models.

    Args:
        results: Pandas DataFrame returned by analysis.evaluate_all().
    """
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    melted = results.melt(id_vars="Model", value_vars=metrics,
                          var_name="Metric", value_name="Score")

    plt.figure(figsize=(10, 5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model")
    plt.ylim(0, 1.05)
    plt.title("Model Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()
