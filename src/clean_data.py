
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    lit,
    trim,
    lower,
    regexp_replace,
    when,
    coalesce,
    get_json_object
)


# ============================================================
# 1. PROJECT PATHS AND CITY CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_DIR / "data" / "raw"
CLEANED_DIR = PROJECT_DIR / "data" / "cleaned"

CITIES = {
    "New York": {
        "folder": "New York",
        "currency": "USD"
    },
    "London": {
        "folder": "London",
        "currency": "GBP"
    }
}


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

def create_spark_session():

    spark = (
        SparkSession.builder
        .appName("Hospitality Tourism Data Cleaning")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


# ============================================================
# 3. FIND DATASET FILE
# ============================================================

def find_dataset(city_folder, dataset_name):

    preferred_files = [
        city_folder / f"{dataset_name}.csv.gz",
        city_folder / f"{dataset_name}.csv"
    ]

    for file_path in preferred_files:

        if file_path.exists():
            return file_path

    files = sorted(
        city_folder.glob(f"{dataset_name}*.csv*"),
        key=lambda path: (
            0 if path.name.lower().endswith(".csv.gz") else 1,
            path.name.lower()
        )
    )

    if not files:

        raise FileNotFoundError(
            f"{dataset_name} file not found in {city_folder}"
        )

    return files[0]


# ============================================================
# 4. READ CSV DATASET
# ============================================================

def read_dataset(spark, file_path):

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .option("multiLine", True)
        .option("escape", '"')
        .option("mode", "PERMISSIVE")
        .csv(str(file_path))
    )

    return df


# ============================================================
# 5. CLEAN LISTINGS
# ============================================================

def clean_listings(df, city_name, currency):

    print("\nCleaning listings...")

    # Remove records without a listing ID.
    df = df.filter(col("id").isNotNull())

    # Keep only one record for each listing ID.
    df = df.dropDuplicates(["id"])

    # Standardize the listing ID column name.
    df = df.withColumnRenamed("id", "listing_id")

    # Keep useful columns that exist in this city's dataset.
    useful_columns = [
        "listing_id",
        "name",
        "neighbourhood_cleansed",
        "neighbourhood_group_cleansed",
        "latitude",
        "longitude",
        "property_type",
        "room_type",
        "accommodates",
        "bedrooms",
        "beds",
        "price",
        "price_quote_price_per_night",
        "number_of_reviews",
        "review_scores_rating",
        "minimum_nights",
        "maximum_nights"
    ]

    available_columns = [
        column for column in useful_columns
        if column in df.columns
    ]

    df = df.select(*available_columns)

    # Convert the listing price into a numeric value.
    # First remove currency symbols and commas.
    if "price" in df.columns:

        df = df.withColumn(
            "price_numeric",
            regexp_replace(
                col("price").cast("string"),
                r"[^0-9.]",
                ""
            ).cast("double")
        )

    else:

        df = df.withColumn(
            "price_numeric",
            lit(None).cast("double")
        )

    # London has a numeric quote price field.
    # Prefer that value when it is available.
    if "price_quote_price_per_night" in df.columns:

        df = df.withColumn(
            "price_amount",
            coalesce(
                col("price_quote_price_per_night").cast("double"),
                col("price_numeric")
            )
        )

    else:

        df = df.withColumn(
            "price_amount",
            col("price_numeric")
        )

    # Add city and currency information.
    df = df.withColumn("city", lit(city_name))

    df = df.withColumn(
        "currency",
        lit(currency)
    )

    return df


# ============================================================
# 6. CLEAN CALENDAR
# ============================================================

def clean_calendar(df, city_name):

    print("\nCleaning calendar...")

    # Remove rows without a listing ID or date.
    df = df.filter(
        col("listing_id").isNotNull()
        & col("date").isNotNull()
    )

    # A listing should have only one record per date.
    df = df.dropDuplicates([
        "listing_id",
        "date"
    ])

    # Convert t/f into true/false.
    df = df.withColumn(
        "is_available",
        when(
            lower(trim(col("available"))) == "t",
            True
        ).when(
            lower(trim(col("available"))) == "f",
            False
        ).otherwise(None)
    )

    # Add city information.
    df = df.withColumn(
        "city",
        lit(city_name)
    )

    return df


# ============================================================
# 7. CLEAN REVIEWS
# ============================================================

def clean_reviews(df, city_name):

    print("\nCleaning reviews...")

    # Remove reviews without an ID.
    df = df.filter(col("id").isNotNull())

    # Remove duplicate review IDs.
    df = df.dropDuplicates(["id"])

    # Remove empty or missing comments.
    df = df.filter(
        col("comments").isNotNull()
        & (trim(col("comments")) != "")
    )

    # Remove unnecessary spaces around review text.
    df = df.withColumn(
        "comments",
        trim(col("comments"))
    )

    # Add city information.
    df = df.withColumn(
        "city",
        lit(city_name)
    )

    return df


# ============================================================
# 8. SAVE CLEANED DATA
# ============================================================

def save_cleaned_data(df, city_name, dataset_name):

    output_path = (
        CLEANED_DIR
        / city_name
        / dataset_name
    )

    df.write \
        .mode("overwrite") \
        .option("compression", "snappy") \
        .parquet(str(output_path))

    print(f"Saved cleaned data to: {output_path}")


# ============================================================
# 9. PROCESS ONE CITY
# ============================================================

def process_city(spark, city_name, city_config):

    print("\n" + "=" * 70)
    print(f"PROCESSING CITY: {city_name.upper()}")
    print("=" * 70)

    city_folder = RAW_DIR / city_config["folder"]

    if not city_folder.exists():

        raise FileNotFoundError(
            f"City folder not found: {city_folder}"
        )

    currency = city_config["currency"]

    # --------------------------------------------------------
    # PROCESS LISTINGS
    # --------------------------------------------------------

    listings_file = find_dataset(
        city_folder,
        "listings"
    )

    listings = read_dataset(
        spark,
        listings_file
    )

    cleaned_listings = clean_listings(
        listings,
        city_name,
        currency
    )

    print(
        "Cleaned listings:",
        cleaned_listings.count()
    )

    save_cleaned_data(
        cleaned_listings,
        city_name,
        "listings"
    )

    # --------------------------------------------------------
    # PROCESS CALENDAR
    # --------------------------------------------------------

    calendar_file = find_dataset(
        city_folder,
        "calendar"
    )

    calendar = read_dataset(
        spark,
        calendar_file
    )

    cleaned_calendar = clean_calendar(
        calendar,
        city_name
    )

    print(
        "Cleaned calendar:",
        cleaned_calendar.count()
    )

    save_cleaned_data(
        cleaned_calendar,
        city_name,
        "calendar"
    )

    # --------------------------------------------------------
    # PROCESS REVIEWS
    # --------------------------------------------------------

    reviews_file = find_dataset(
        city_folder,
        "reviews"
    )

    reviews = read_dataset(
        spark,
        reviews_file
    )

    cleaned_reviews = clean_reviews(
        reviews,
        city_name
    )

    print(
        "Cleaned reviews:",
        cleaned_reviews.count()
    )

    save_cleaned_data(
        cleaned_reviews,
        city_name,
        "reviews"
    )

    print(
        f"\n{city_name} CLEANING COMPLETED!"
    )


# ============================================================
# 10. MAIN FUNCTION
# ============================================================

def main():

    spark = create_spark_session()

    try:

        for city_name, city_config in CITIES.items():

            process_city(
                spark,
                city_name,
                city_config
            )

        print("\n" + "=" * 70)
        print("ALL DATASETS CLEANED SUCCESSFULLY!")
        print("=" * 70)

    except Exception as error:

        print("\nDATA CLEANING FAILED!")
        print(error)

        raise

    finally:

        spark.stop()


# ============================================================
# 11. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
