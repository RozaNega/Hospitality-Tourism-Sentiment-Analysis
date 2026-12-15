
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

CURATED_DIR = PROJECT_DIR / "data" / "curated"

CITIES = ["New York", "London"]

SAMPLE_SIZE = 10


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

def create_spark_session():

    spark = (
        SparkSession.builder
        .appName("Hospitality Tourism Sentiment Analysis")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


# ============================================================
# 3. CLASSIFY SENTIMENT
# ============================================================

def classify_sentiment(compound_score):

    if compound_score >= 0.05:
        return "Positive"

    elif compound_score <= -0.05:
        return "Negative"

    else:
        return "Neutral"


# ============================================================
# 4. TEST SENTIMENT ON A SMALL SAMPLE
# ============================================================

def test_sentiment(spark, city, analyzer):

    print("\n" + "=" * 70)
    print(f"VADER SENTIMENT TEST: {city.upper()}")
    print("=" * 70)

    data_path = CURATED_DIR / city / "reviews_with_listings"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Curated dataset not found: {data_path}"
        )

    # Read curated data
    df = spark.read.parquet(str(data_path))

    # Select reviews with valid text
    reviews = (
        df.filter(
            col("review_text").isNotNull()
            & (trim(col("review_text")) != "")
        )
        .select("review_id", "review_text")
        .limit(SAMPLE_SIZE)
    )

    # Collect only 10 reviews for testing
    sample_reviews = reviews.collect()

    print(f"\nTesting {len(sample_reviews)} reviews.")

    # Analyze each review
    for index, review in enumerate(sample_reviews, start=1):

        text = review["review_text"]

        scores = analyzer.polarity_scores(text)

        sentiment = classify_sentiment(
            scores["compound"]
        )

        print("\n" + "-" * 60)
        print(f"Review {index}")
        print("-" * 60)

        print("Review text:")
        print(text)

        print("\nSentiment scores:")
        print(f"Positive: {scores['pos']}")
        print(f"Neutral:  {scores['neu']}")
        print(f"Negative: {scores['neg']}")
        print(f"Compound: {scores['compound']}")

        print(f"\nSentiment classification: {sentiment}")


# ============================================================
# 5. MAIN FUNCTION
# ============================================================

def main():

    spark = create_spark_session()

    analyzer = SentimentIntensityAnalyzer()

    try:

        for city in CITIES:

            test_sentiment(
                spark,
                city,
                analyzer
            )

        print("\n" + "=" * 70)
        print("VADER SENTIMENT TEST COMPLETED SUCCESSFULLY!")
        print("=" * 70)

    except Exception as error:

        print("\nSENTIMENT TEST FAILED!")
        print(f"Error: {error}")

        raise

    finally:

        spark.stop()


# ============================================================
# 6. RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()
