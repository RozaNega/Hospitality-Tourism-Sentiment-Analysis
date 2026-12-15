
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

CLEANED_DIR = PROJECT_DIR / "data" / "cleaned"

CITIES = ["New York", "London"]

DATASETS = ["listings", "calendar", "reviews"]


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

def create_spark_session():

    spark = (
        SparkSession.builder
        .appName("Cleaned Data Validation")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


# ============================================================
# 3. VALIDATE ONE DATASET
# ============================================================

def validate_dataset(spark, city_name, dataset_name):

    print("\n" + "=" * 65)
    print(f"CITY: {city_name.upper()}")
    print(f"DATASET: {dataset_name.upper()}")
    print("=" * 65)

    file_path = (
        CLEANED_DIR
        / city_name
        / dataset_name
    )

    if not file_path.exists():

        print("ERROR: Dataset folder does not exist!")

        return

    # Read the saved Parquet dataset.
    df = spark.read.parquet(str(file_path))

    # Count records.
    total_records = df.count()

    print(f"\nTotal records: {total_records}")

    # Display columns.
    print("\nColumn names:")
    print(df.columns)

    # Display data types.
    print("\nData types:")
    df.printSchema()

    # Display sample records.
    print("\nSample records:")
    df.show(5, truncate=60)

    print("\nVALIDATION COMPLETED!")


# ============================================================
# 4. MAIN FUNCTION
# ============================================================

def main():

    spark = create_spark_session()

    try:

        for city_name in CITIES:

            for dataset_name in DATASETS:

                validate_dataset(
                    spark,
                    city_name,
                    dataset_name
                )

        print("\n" + "=" * 65)
        print("ALL CLEANED DATASETS VALIDATED!")
        print("=" * 65)

    finally:

        spark.stop()


# ============================================================
# 5. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
