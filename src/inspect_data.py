
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum, when, trim


# ============================================================
# 1. PROJECT PATHS AND CITY CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"

CITIES = {
    "New York": "New York",
    "London": "London"
}

DATASETS = ["listings", "calendar", "reviews"]


# ============================================================
# 2. CREATE SPARK SESSION
# ============================================================

def create_spark_session():

    spark = (
        SparkSession.builder
        .appName("Hospitality Tourism Data Inspection")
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

    # Prefer the standard detailed compressed dataset.
    preferred_files = [
        city_folder / f"{dataset_name}.csv.gz",
        city_folder / f"{dataset_name}.csv"
    ]

    for file_path in preferred_files:

        if file_path.exists():
            return file_path

    # Fallback for files with names such as listings (1).csv.gz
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
# 4. INSPECT ONE DATASET
# ============================================================

def inspect_dataset(spark, city_name, dataset_name, file_path):

    print("\n" + "=" * 70)
    print(f"CITY: {city_name.upper()}")
    print(f"DATASET: {dataset_name.upper()}")
    print("=" * 70)

    print(f"Selected file: {file_path.name}")

    # Read CSV file using Spark
    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .option("multiLine", True)
        .option("escape", '"')
        .option("mode", "PERMISSIVE")
        .csv(str(file_path))
    )

    # --------------------------------------------------------
    # RECORD COUNT
    # --------------------------------------------------------

    total_records = df.count()

    print(f"\nTotal records: {total_records}")

    if city_name == "New York":

        print(
            f"NEW YORK {dataset_name.upper()} RECORD COUNT: "
            f"{total_records}"
        )

    # --------------------------------------------------------
    # COLUMN COUNT
    # --------------------------------------------------------

    total_columns = len(df.columns)

    print(f"Total columns: {total_columns}")

    # --------------------------------------------------------
    # DUPLICATE RECORD CHECK
    # --------------------------------------------------------

    duplicate_records = (
        total_records - df.dropDuplicates().count()
    )

    print(f"Duplicate records: {duplicate_records}")

    # --------------------------------------------------------
    # NEW YORK LISTINGS CHECK
    # --------------------------------------------------------

    if city_name == "New York" and dataset_name == "listings":

        print("\nNEW YORK LISTINGS CHECK:")

        possible_location_columns = [
            "neighbourhood_cleansed",
            "neighbourhood_group_cleansed",
            "neighbourhood_group",
            "neighbourhood"
        ]

        location_columns = [
            column
            for column in possible_location_columns
            if column in df.columns
        ]

        selected_columns = [
            column
            for column in ["id", "name"]
            if column in df.columns
        ] + location_columns

        if selected_columns:

            df.select(*selected_columns).show(
                10,
                truncate=False
            )

    # --------------------------------------------------------
    # COLUMN NAMES
    # --------------------------------------------------------

    print("\nCOLUMN NAMES:")

    print(df.columns)

    # --------------------------------------------------------
    # DATA TYPES
    # --------------------------------------------------------

    print("\nDATA TYPES:")

    df.printSchema()

    # --------------------------------------------------------
    # MISSING VALUE CHECK
    # --------------------------------------------------------

    print("\nMISSING VALUES:")

    missing_values = df.select([

        sum(
            when(
                col(column).isNull(),
                1
            ).when(
                trim(col(column).cast("string")) == "",
                1
            ).otherwise(0)

        ).alias(column)

        for column in df.columns

    ])

    missing_values.show(truncate=False)

    # --------------------------------------------------------
    # SAMPLE RECORDS
    # --------------------------------------------------------

    print("\nSAMPLE RECORDS:")

    df.show(5, truncate=60)


# ============================================================
# 5. MAIN FUNCTION
# ============================================================

def main():

    spark = create_spark_session()

    try:

        for city_name, folder_name in CITIES.items():

            city_folder = RAW_DIR / folder_name

            if not city_folder.exists():

                print(
                    f"\nFolder not found: {city_folder}"
                )

                continue

            for dataset_name in DATASETS:

                try:

                    file_path = find_dataset(
                        city_folder,
                        dataset_name
                    )

                    inspect_dataset(
                        spark,
                        city_name,
                        dataset_name,
                        file_path
                    )

                except Exception as error:

                    print("\nDATASET INSPECTION FAILED!")

                    print(f"City: {city_name}")
                    print(f"Dataset: {dataset_name}")
                    print(f"Error: {error}")

                    continue

        print("\n" + "=" * 70)
        print("DATA INSPECTION COMPLETED!")
        print("=" * 70)

    finally:

        spark.stop()


# ============================================================
# 6. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
