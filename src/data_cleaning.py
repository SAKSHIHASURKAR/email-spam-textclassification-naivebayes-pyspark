"""
data_cleaning.py
----------------
Transforms the raw word-frequency email DataFrame into a text + label format
suitable for NLP pipelines.
"""

from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import StringType


def reconstruct_email_text(raw_df: DataFrame) -> DataFrame:
    """
    Reconstruct a human-readable email message string from word-frequency columns.

    The raw dataset stores each word as a column with its occurrence count.
    This function concatenates words (repeated up to 5×) into a single
    'message' string, and maps the numeric label to 'spam' / 'ham'.

    Args:
        raw_df: Raw Spark DataFrame loaded from emails.csv.

    Returns:
        Spark DataFrame with columns ['message', 'label'].
    """
    word_columns = raw_df.columns[1:-1]   # exclude Email_No / ID + label
    label_column = raw_df.columns[-1]

    def _reconstruct(row):
        words = []
        for w in word_columns:
            cnt = row[w]
            if cnt and cnt > 0:
                words.extend([w] * min(int(cnt), 5))
        return " ".join(words)

    reconstruct_udf = F.udf(_reconstruct, StringType())

    emails_df = (
        raw_df
        .withColumn("message", reconstruct_udf(F.struct(*word_columns)))
        .withColumn(
            "label",
            F.when(F.col(label_column) == 1, "spam").otherwise("ham"),
        )
        .select("message", "label")
    )

    emails_df.show(5, truncate=80)
    return emails_df


def add_message_length(emails_df: DataFrame) -> DataFrame:
    """
    Append a 'msg_len' column containing the character length of each message.

    Args:
        emails_df: DataFrame with a 'message' column.

    Returns:
        DataFrame with an additional 'msg_len' integer column.
    """
    return emails_df.withColumn("msg_len", F.length("message"))
