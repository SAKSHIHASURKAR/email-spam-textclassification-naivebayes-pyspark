"""
analysis.py
-----------
Builds, trains, and evaluates three Naive Bayes variants:
  - Multinomial NB
  - Complement  NB
  - Bernoulli   NB
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import NaiveBayes
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import (
    CountVectorizer,
    IDF,
    RegexTokenizer,
    StopWordsRemover,
    StringIndexer,
)
from pyspark.sql import DataFrame


# ---------------------------------------------------------------------------
# Shared feature-engineering stages
# ---------------------------------------------------------------------------

def _base_stages(binary: bool = False, vocab_size: int = 10_000):
    """Return the common preprocessing + vectorisation pipeline stages."""
    label_indexer = StringIndexer(inputCol="label", outputCol="label_index")

    tokenizer = RegexTokenizer(
        inputCol="message",
        outputCol="tokens",
        pattern="\\W+",
        toLowercase=True,
    )

    stopwords = StopWordsRemover(inputCol="tokens", outputCol="filtered")

    if binary:
        vectorizer = CountVectorizer(
            inputCol="filtered",
            outputCol="bin_tf",
            binary=True,
            vocabSize=vocab_size,
        )
        # Bernoulli NB uses raw binary counts — no IDF step
        return [label_indexer, tokenizer, stopwords, vectorizer], "bin_tf"
    else:
        vectorizer = CountVectorizer(
            inputCol="filtered",
            outputCol="tf",
            vocabSize=vocab_size,
        )
        idf = IDF(inputCol="tf", outputCol="features")
        return [label_indexer, tokenizer, stopwords, vectorizer, idf], "features"


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

def build_multinomial_pipeline(smoothing: float = 1.0) -> Pipeline:
    """TF-IDF features + Multinomial Naive Bayes."""
    stages, features_col = _base_stages(binary=False)
    mnb = NaiveBayes(
        modelType="multinomial",
        smoothing=smoothing,
        labelCol="label_index",
        featuresCol=features_col,
    )
    return Pipeline(stages=stages + [mnb])


def build_complement_pipeline(smoothing: float = 1.0) -> Pipeline:
    """TF-IDF features + Complement Naive Bayes."""
    stages, features_col = _base_stages(binary=False)
    cnb = NaiveBayes(
        modelType="complement",
        smoothing=smoothing,
        labelCol="label_index",
        featuresCol=features_col,
    )
    return Pipeline(stages=stages + [cnb])


def build_bernoulli_pipeline() -> Pipeline:
    """Binary (presence/absence) features + Bernoulli Naive Bayes."""
    stages, features_col = _base_stages(binary=True)
    bnb = NaiveBayes(
        modelType="bernoulli",
        labelCol="label_index",
        featuresCol=features_col,
    )
    return Pipeline(stages=stages + [bnb])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_all_models(train_df: DataFrame) -> dict:
    """
    Train all three NB variants and return their fitted pipeline models.

    Args:
        train_df: Training Spark DataFrame.

    Returns:
        Dict mapping model name → fitted PipelineModel.
    """
    pipelines = {
        "Multinomial NB": build_multinomial_pipeline(),
        "Complement NB":  build_complement_pipeline(),
        "Bernoulli NB":   build_bernoulli_pipeline(),
    }
    models = {}
    for name, pipeline in pipelines.items():
        print(f"Training {name}…")
        models[name] = pipeline.fit(train_df)
    return models


def predict_all(models: dict, test_df: DataFrame) -> dict:
    """
    Run inference with every fitted model.

    Args:
        models: Dict of name → fitted PipelineModel.
        test_df: Test Spark DataFrame.

    Returns:
        Dict mapping model name → predictions DataFrame.
    """
    return {name: model.transform(test_df) for name, model in models.items()}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(preds: DataFrame, name: str) -> dict:
    """
    Compute Accuracy, Precision, Recall, F1, and ROC-AUC for one model.

    Args:
        preds: Predictions DataFrame from a fitted PipelineModel.
        name:  Display name for the model.

    Returns:
        Dict of metric name → value.
    """
    mc_eval = MulticlassClassificationEvaluator(
        labelCol="label_index",
        predictionCol="prediction",
    )
    bin_eval = BinaryClassificationEvaluator(
        labelCol="label_index",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )

    return {
        "Model":     name,
        "Accuracy":  mc_eval.setMetricName("accuracy").evaluate(preds),
        "Precision": mc_eval.setMetricName("weightedPrecision").evaluate(preds),
        "Recall":    mc_eval.setMetricName("weightedRecall").evaluate(preds),
        "F1-Score":  mc_eval.setMetricName("f1").evaluate(preds),
        "ROC-AUC":   bin_eval.evaluate(preds),
    }


def evaluate_all(predictions: dict) -> pd.DataFrame:
    """
    Evaluate all models and return a summary DataFrame.

    Args:
        predictions: Dict of model name → predictions DataFrame.

    Returns:
        Pandas DataFrame with one row per model.
    """
    rows = [evaluate_model(preds, name) for name, preds in predictions.items()]
    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    return results


def get_best_model(results: pd.DataFrame, predictions: dict, metric: str = "F1-Score"):
    """
    Identify the best-performing model by a given metric.

    Args:
        results:     DataFrame returned by evaluate_all().
        predictions: Dict of model name → predictions DataFrame.
        metric:      Column name to rank by (default 'F1-Score').

    Returns:
        Tuple of (model_name, best_predictions_df).
    """
    best_row = results.sort_values(metric, ascending=False).iloc[0]
    name = best_row["Model"]
    print(f"\nBest Model : {name}")
    print(f"{metric}  : {best_row[metric]:.4f}")
    print(f"ROC-AUC   : {best_row['ROC-AUC']:.3f}")
    return name, predictions[name]


def show_misclassified(best_preds: DataFrame, limit: int = 10):
    """
    Print messages that the best model got wrong.

    Args:
        best_preds: Predictions DataFrame from the best model.
        limit:      Number of examples to display.
    """
    from pyspark.sql import functions as F

    misclassified = best_preds.filter(F.col("label_index") != F.col("prediction"))
    print("Total misclassified:", misclassified.count())
    misclassified.select("label", "prediction", "message").show(limit, truncate=80)
