
from pathlib import Path
import html
import re
import os
import sys

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    count,
    avg,
    round,
    desc
)
from pyspark.sql.types import (
    DoubleType,
    StringType,
    StructType,
    StructField
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

CURATED_DIR = PROJECT_DIR / "data" / "curated"
SENTIMENT_DIR = PROJECT_DIR / "data" / "sentiment"

CITIES = ["New York", "London"]


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

def create_spark_session():

    # Get the exact Python executable from the active virtual environment
    python_executable = sys.executable

    print("\nPYTHON CONFIGURATION:")
    print(f"Python executable: {python_executable}")

    # Configure Python for Spark's driver and workers
    os.environ["PYSPARK_PYTHON"] = python_executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_executable

    spark = (
        SparkSession.builder
        .appName("Full Hospitality Sentiment Analysis")
        .master("local[1]")

        # Explicit Python configuration
        # Quote the executable path to handle spaces in folder names
        .config("spark.pyspark.python", f'"{python_executable}"')
        .config("spark.pyspark.driver.python", f'"{python_executable}"')

        # Conservative processing settings
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.default.parallelism", "2")

        # Arrow configuration
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "250")

        # Parquet compression
        .config("spark.sql.parquet.compression.codec", "snappy")

        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


# ============================================================
# 3. CLEAN REVIEW TEXT
# ============================================================

def clean_review_text(text):

    if text is None:
        return ""

    # Decode HTML entities such as &amp;
    text = html.unescape(str(text))

    # Remove HTML tags such as <br/>
    text = re.sub(r"<[^>]+>", " ", text)

    # Replace repeated whitespace and line breaks
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# 4. APPLY VADER IN BATCHES
# ============================================================

def analyze_batches(iterator):

    # Create one analyzer for each batch-processing worker
    analyzer = SentimentIntensityAnalyzer()

    for batch in iterator:

        # Clean review text
        cleaned_texts = [
            clean_review_text(text)
            for text in batch["review_text"]
        ]

        # Calculate VADER sentiment scores
        scores = [
            analyzer.polarity_scores(text)
            for text in cleaned_texts
        ]

        # Add cleaned review text
        batch["cleaned_review_text"] = cleaned_texts

        # Add individual sentiment scores
        batch["positive_score"] = [
            score["pos"] for score in scores
        ]

        batch["neutral_score"] = [
            score["neu"] for score in scores
        ]

        batch["negative_score"] = [
            score["neg"] for score in scores
        ]

        batch["compound_score"] = [
            score["compound"] for score in scores
        ]

        # Classify sentiment using compound score
        batch["sentiment"] = [
            (
                "Positive" if score["compound"] >= 0.05
                else "Negative" if score["compound"] <= -0.05
                else "Neutral"
            )
            for score in scores
        ]

        yield batch


# ============================================================
# 5. PROCESS ONE CITY
# ============================================================

def analyze_city(spark, city):

    print("\n" + "=" * 70)
    print(f"FULL SENTIMENT ANALYSIS: {city.upper()}")
    print("=" * 70)

    input_path = (
        CURATED_DIR / city / "reviews_with_listings"
    )

    output_path = (
        SENTIMENT_DIR / city / "reviews_with_sentiment"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Curated data not found: {input_path}"
        )

    # A. READ CURATED DATA

    print("\nReading curated reviews...")

    df = spark.read.parquet(str(input_path))

    print(f"Input review count: {df.count():,}")

    # Check that the required text column exists
    if "review_text" not in df.columns:
        raise ValueError(
            "The curated dataset does not contain review_text."
        )

    # B. PREPARE OUTPUT SCHEMA

    # Keep all original columns and add six new columns
    output_schema = StructType(
        list(df.schema.fields) + [
            StructField("cleaned_review_text", StringType(), True),
            StructField("positive_score", DoubleType(), True),
            StructField("neutral_score", DoubleType(), True),
            StructField("negative_score", DoubleType(), True),
            StructField("compound_score", DoubleType(), True),
            StructField("sentiment", StringType(), True)
        ]
    )

    # C. APPLY VADER USING PANDAS BATCHES

    print("\nCleaning review text and calculating VADER scores...")
    print("Processing data in batches...")

    sentiment_df = df.mapInPandas(
        analyze_batches,
        schema=output_schema
    )

    # D. SAVE RESULTS

    print("\nSaving sentiment results...")

    (
        sentiment_df.write
        .mode("overwrite")
        .option("compression", "snappy")
        .parquet(str(output_path))
    )

    print(f"Saved to: {output_path}")

    # E. READ SAVED RESULTS

    print("\nVerifying saved sentiment data...")

    saved_df = spark.read.parquet(str(output_path))

    total_reviews = saved_df.count()

    print(f"Verified reviews: {total_reviews:,}")

    # F. SENTIMENT DISTRIBUTION

    print("\nSENTIMENT DISTRIBUTION:")

    sentiment_summary = (
        saved_df
        .groupBy("sentiment")
        .agg(
            count("*").alias("total_reviews")
        )
        .orderBy(desc("total_reviews"))
    )

    sentiment_summary.show(truncate=False)

    # G. AVERAGE COMPOUND SCORE

    print("\nAVERAGE SENTIMENT SCORE:")

    average_sentiment = (
        saved_df
        .agg(
            round(
                avg("compound_score"), 4
            ).alias("average_compound_score")
        )
    )

    average_sentiment.show(truncate=False)

    # H. SAMPLE RESULTS

    print("\nSAMPLE SENTIMENT RESULTS:")

    saved_df.select(
        "city",
        "cleaned_review_text",
        "positive_score",
        "neutral_score",
        "negative_score",
        "compound_score",
        "sentiment"
    ).show(5, truncate=80)

    print(f"\n{city.upper()} SENTIMENT ANALYSIS COMPLETED!")


# ============================================================
# 6. MAIN FUNCTION
# ============================================================

def main():

    spark = create_spark_session()

    try:

        for city in CITIES:
            analyze_city(spark, city)

        print("\n" + "=" * 70)
        print("FULL SENTIMENT ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 70)

    except Exception as error:

        print("\nSENTIMENT ANALYSIS FAILED!")
        print(f"Error: {error}")

        raise

    finally:

        spark.stop()


# ============================================================
# 7. RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()
