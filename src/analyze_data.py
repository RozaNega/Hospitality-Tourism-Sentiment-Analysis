from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    avg,
    year,
    to_date,
    length,
    desc,
    round,
    min,
    max
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

CURATED_DIR = PROJECT_DIR / "data" / "curated"

CITIES = ["New York", "London"]


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

def create_spark_session():

    spark = (
        SparkSession.builder
        .appName("Hospitality Tourism Exploratory Data Analysis")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


# ============================================================
# 3. ANALYZE ONE CITY
# ============================================================

def analyze_city(spark, city):

    print("\n" + "=" * 70)
    print(f"EXPLORATORY DATA ANALYSIS: {city.upper()}")
    print("=" * 70)

    data_path = CURATED_DIR / city / "reviews_with_listings"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Curated dataset not found: {data_path}"
        )

    df = spark.read.parquet(str(data_path))

    # --------------------------------------------------------
    # A. TOTAL NUMBER OF REVIEWS
    # --------------------------------------------------------

    print("\n1. TOTAL NUMBER OF REVIEWS")

    total_reviews = df.count()

    print(f"Total reviews: {total_reviews:,}")

    # --------------------------------------------------------
    # B. REVIEWS BY YEAR
    # --------------------------------------------------------

    print("\n2. REVIEWS BY YEAR")

    reviews_by_year = (
        df.withColumn(
            "review_year",
            year(to_date(col("review_date")))
        )
        .groupBy("review_year")
        .agg(count("*").alias("total_reviews"))
        .orderBy("review_year")
    )

    reviews_by_year.show(30, truncate=False)

    # --------------------------------------------------------
    # C. REVIEWS BY ROOM TYPE
    # --------------------------------------------------------

    print("\n3. REVIEWS BY ROOM TYPE")

    reviews_by_room = (
        df.groupBy("room_type")
        .agg(count("*").alias("total_reviews"))
        .orderBy(desc("total_reviews"))
    )

    reviews_by_room.show(20, truncate=False)

    # --------------------------------------------------------
    # D. MOST REVIEWED PROPERTY TYPES
    # --------------------------------------------------------

    print("\n4. MOST REVIEWED PROPERTY TYPES")

    reviews_by_property = (
        df.groupBy("property_type")
        .agg(count("*").alias("total_reviews"))
        .orderBy(desc("total_reviews"))
    )

    reviews_by_property.show(15, truncate=False)

    # --------------------------------------------------------
    # E. MOST REVIEWED NEIGHBOURHOODS
    # --------------------------------------------------------

    print("\n5. TOP 10 MOST REVIEWED NEIGHBOURHOODS")

    reviews_by_neighbourhood = (
        df.filter(col("neighbourhood_cleansed").isNotNull())
        .groupBy("neighbourhood_cleansed")
        .agg(count("*").alias("total_reviews"))
        .orderBy(desc("total_reviews"))
    )

    reviews_by_neighbourhood.show(10, truncate=False)

    # --------------------------------------------------------
    # F. REVIEW TEXT LENGTH
    # --------------------------------------------------------

    print("\n6. REVIEW TEXT LENGTH")

    text_statistics = (
        df.withColumn(
            "text_length",
            length(col("review_text"))
        )
        .agg(
            round(avg("text_length"), 2).alias("average_length"),
            min("text_length").alias("minimum_length"),
            max("text_length").alias("maximum_length")
        )
    )

    text_statistics.show(truncate=False)

    # --------------------------------------------------------
    # G. LISTING PRICE STATISTICS
    # --------------------------------------------------------

    print("\n7. LISTING PRICE STATISTICS")

    print("Currency:", "USD" if city == "New York" else "GBP")

    price_statistics = (
        df.select("listing_id", "price_amount")
        .dropDuplicates(["listing_id"])
        .filter(col("price_amount").isNotNull())
        .agg(
            round(avg("price_amount"), 2).alias("average_price"),
            round(min("price_amount"), 2).alias("minimum_price"),
            round(max("price_amount"), 2).alias("maximum_price")
        )
    )

    price_statistics.show(truncate=False)

    # --------------------------------------------------------
    # H. LISTING RATING STATISTICS
    # --------------------------------------------------------

    print("\n8. LISTING RATING STATISTICS")

    # Each listing may have many reviews.
    # Remove repeated listing IDs before calculating ratings.

    rating_statistics = (
        df.select("listing_id", "review_scores_rating")
        .dropDuplicates(["listing_id"])
        .filter(col("review_scores_rating").isNotNull())
        .agg(
            round(
                avg("review_scores_rating"), 2
            ).alias("average_listing_rating"),
            count("*").alias("listings_with_rating")
        )
    )

    rating_statistics.show(truncate=False)

    print(f"\n{city.upper()} ANALYSIS COMPLETED!")


# ============================================================
# 4. MAIN FUNCTION
# ============================================================

def main():

    spark = create_spark_session()

    try:

        for city in CITIES:
            analyze_city(spark, city)

        print("\n" + "=" * 70)
        print("EXPLORATORY DATA ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 70)

    except Exception as error:

        print("\nANALYSIS FAILED!")
        print(f"Error: {error}")

        raise

    finally:

        spark.stop()


# ============================================================
# 5. RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()