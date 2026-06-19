"""
data_loader.py
--------------
Handles loading and initial preparation of the emails dataset using PySpark.
"""

from pyspark.sql import SparkSession


def create_spark_session(app_name: str = "Email_Spam_NaiveBayes") -> SparkSession:
    """Create and return a configured SparkSession."""
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .getOrCreate()
    )
    return spark


def load_raw_data(spark: SparkSession, filepath: str):
    """
    Load the raw emails CSV file into a Spark DataFrame.

    Args:
        spark: Active SparkSession.
        filepath: Path to the emails.csv file.

    Returns:
        Spark DataFrame with cleaned column names.
    """
    raw_df = spark.read.csv(filepath, header=True, inferSchema=True)

    # Sanitise column names (remove spaces and dots)
    clean_cols = [c.replace(" ", "_").replace(".", "_") for c in raw_df.columns]
    raw_df = raw_df.toDF(*clean_cols)

    print(f"Total rows   : {raw_df.count()}")
    print(f"Total columns: {len(raw_df.columns)}")
    print("Label column :", raw_df.columns[-1])

    raw_df.select(raw_df.columns[:4] + [raw_df.columns[-1]]).show(5)
    return raw_df


def split_data(emails_df, train_ratio: float = 0.8, seed: int = 42):
    """
    Split the processed DataFrame into training and test sets.

    Args:
        emails_df: Processed Spark DataFrame with 'message' and 'label' columns.
        train_ratio: Fraction of data used for training (default 0.8).
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_df, test_df).
    """
    train_df, test_df = emails_df.randomSplit([train_ratio, 1 - train_ratio], seed=seed)
    print("Training samples:", train_df.count())
    print("Testing samples :", test_df.count())
    return train_df, test_df
