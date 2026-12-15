
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

CLEANED_DIR = PROJECT_DIR / "data" / "cleaned"
CURATED_DIR = PROJECT_DIR / "data" / "curated"

CITIES = ["New York", "London"]

# Number of output partitions for the joined review dataset
OUTPUT_PARTITIONS = 4


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

def create_spark_session():

    spark = (
        SparkSession.builder
        .appName("Hospitality Tourism Curated Data")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.default.parallelism", "4")
        .config("spark.sql.adaptive.enabled", "true")
        .config(
            "spark.sql.adaptive.coalescePartitions.enabled",
            "true"
        )
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


# ============================================================
# 3. BUILD CURATED REVIEW DATA
# ============================================================

def build_city_data(spark, city):

    print("\n" + "=" * 65)
    print(f"BUILDING CURATED DATA: {city.upper()}")
    print("=" * 65)

    # --------------------------------------------------------
    # A. READ CLEANED DATA
    # --------------------------------------------------------

    listings_path = CLEANED_DIR / city / "listings"
    reviews_path = CLEANED_DIR / city / "reviews"

    output_path = CURATED_DIR / city / "reviews_with_listings"

    if not listings_path.exists():
        raise FileNotFoundError(
            f"Listings dataset not found: {listings_path}"
        )

    if not reviews_path.exists():
        raise FileNotFoundError(
            f"Reviews dataset not found: {reviews_path}"
        )

    listings = spark.read.parquet(str(listings_path))
    reviews = spark.read.parquet(str(reviews_path))

    # --------------------------------------------------------
    # B. CLEAN REVIEW TEXT
    # --------------------------------------------------------

    print("\nFiltering reviews with valid text...")

    reviews = reviews.filter(
        col("comments").isNotNull()
        & (trim(col("comments")) != "")
    )

    # Keep only the fields required for sentiment analysis.
    reviews = reviews.select(
        col("listing_id"),
        col("id").alias("review_id"),
        col("date").alias("review_date"),
        trim(col("comments")).alias("review_text"),
        col("city")
    )

    # --------------------------------------------------------
    # C. SELECT LISTING INFORMATION
    # --------------------------------------------------------

    print("Selecting useful listing information...")

    listing_info = listings.select(
        col("listing_id"),
        col("name").alias("listing_name"),
        col("neighbourhood_cleansed"),
        col("property_type"),
        col("room_type"),
        col("accommodates"),
        col("price_amount"),
        col("currency"),
        col("review_scores_rating")
    )

    # --------------------------------------------------------
    # D. JOIN REVIEWS WITH LISTINGS
    # --------------------------------------------------------

    print("Joining reviews with listing information...")

    curated = reviews.join(
        listing_info,
        on="listing_id",
        how="left"
    )

    # Organize final columns.
    curated = curated.select(
        "listing_id",
        "review_id",
        "review_date",
        "review_text",
        "listing_name",
        "neighbourhood_cleansed",
        "property_type",
        "room_type",
        "accommodates",
        "price_amount",
        "currency",
        "review_scores_rating",
        "city"
    )

    # --------------------------------------------------------
    # E. CALCULATE MATCHING STATISTICS
    # --------------------------------------------------------

    print("\nCalculating review statistics...")

    total_reviews = curated.count()

    unmatched_reviews = curated.filter(
        col("listing_name").isNull()
    ).count()

    matched_reviews = total_reviews - unmatched_reviews

    print("\n" + "-" * 50)
    print(f"City: {city}")
    print(f"Total curated reviews: {total_reviews:,}")
    print(f"Matched reviews: {matched_reviews:,}")
    print(f"Unmatched reviews: {unmatched_reviews:,}")
    print("-" * 50)

    # --------------------------------------------------------
    # F. REDUCE OUTPUT PARTITIONS
    # --------------------------------------------------------

    print("\nPreparing output partitions...")

    curated = curated.coalesce(OUTPUT_PARTITIONS)

    # --------------------------------------------------------
    # G. SAVE CURATED DATA
    # --------------------------------------------------------

    print("\nSaving curated data as Parquet...")

    (
        curated.write
        .mode("overwrite")
        .option("compression", "snappy")
        .parquet(str(output_path))
    )

    print(f"\nSaved curated data to:\n{output_path}")

    # --------------------------------------------------------
    # H. VERIFY SAVED DATA
    # --------------------------------------------------------

    print("\nReading saved curated data for verification...")

    saved_data = spark.read.parquet(str(output_path))

    print(f"Verified records: {saved_data.count():,}")

    print("\nCURATED DATA SAMPLE:")

    saved_data.show(5, truncate=60)

    print(f"\n{city.upper()} CURATED DATA COMPLETED!")


# ============================================================
# 4. MAIN FUNCTION
# ============================================================

def main():

    spark = create_spark_session()

    try:

        for city in CITIES:

            build_city_data(spark, city)

        print("\n" + "=" * 65)
        print("ALL CURATED DATASETS CREATED SUCCESSFULLY!")
        print("=" * 65)

    except Exception as error:

        print("\nCURATED DATA BUILD FAILED!")
        print(f"Error: {error}")

        raise

    finally:

        spark.stop()


# ============================================================
# 5. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
