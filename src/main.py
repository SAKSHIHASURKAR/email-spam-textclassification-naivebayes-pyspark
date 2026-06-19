"""
main.py
-------
Entry point for the Email Spam Detection pipeline.

Usage:
    python src/main.py --data /path/to/emails.csv
"""

import argparse
import warnings

warnings.filterwarnings("ignore")

from data_loader import create_spark_session, load_raw_data, split_data
from data_cleaning import add_message_length, reconstruct_email_text
from analysis import (
    evaluate_all,
    get_best_model,
    predict_all,
    show_misclassified,
    train_all_models,
)
from visualization import (
    plot_all_confusion_matrices,
    plot_class_distribution,
    plot_message_length_distribution,
    plot_metrics_comparison,
    plot_roc_curves,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Email Spam Detection — Naive Bayes")
    parser.add_argument(
        "--data",
        type=str,
        default="/content/emails.csv",
        help="Path to the emails.csv dataset",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------ #
    # 1. Spark session                                                     #
    # ------------------------------------------------------------------ #
    spark = create_spark_session()

    # ------------------------------------------------------------------ #
    # 2. Load & clean data                                                 #
    # ------------------------------------------------------------------ #
    raw_df    = load_raw_data(spark, args.data)
    emails_df = reconstruct_email_text(raw_df)
    emails_df = add_message_length(emails_df)

    # ------------------------------------------------------------------ #
    # 3. EDA / visualisation                                               #
    # ------------------------------------------------------------------ #
    plot_class_distribution(emails_df)
    plot_message_length_distribution(emails_df)

    # ------------------------------------------------------------------ #
    # 4. Train / test split                                                #
    # ------------------------------------------------------------------ #
    train_df, test_df = split_data(emails_df)

    # ------------------------------------------------------------------ #
    # 5. Train all NB variants                                             #
    # ------------------------------------------------------------------ #
    models      = train_all_models(train_df)
    predictions = predict_all(models, test_df)

    # ------------------------------------------------------------------ #
    # 6. Evaluate                                                          #
    # ------------------------------------------------------------------ #
    results = evaluate_all(predictions)

    # ------------------------------------------------------------------ #
    # 7. Visualise results                                                 #
    # ------------------------------------------------------------------ #
    plot_all_confusion_matrices(predictions)
    plot_roc_curves(predictions)
    plot_metrics_comparison(results)

    # ------------------------------------------------------------------ #
    # 8. Best model + error analysis                                       #
    # ------------------------------------------------------------------ #
    _, best_preds = get_best_model(results, predictions)
    show_misclassified(best_preds)

    spark.stop()


if __name__ == "__main__":
    main()
