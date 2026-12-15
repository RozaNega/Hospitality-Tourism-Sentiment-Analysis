
from pathlib import Path
from pyspark.sql import SparkSession

# Find the main project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Location of original downloaded datasets
RAW_DIR = PROJECT_DIR / "data" / "raw"

# City folder names
CITIES = {
    "New York": "New York",
    "London": "London"
}


def create_spark_session():
    """Create a local Spark session."""

    spark = (
        SparkSession.builder
        .appName("Hospitality Tourism Sentiment Analysis")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


def find_dataset(city_folder, dataset_name):
    """Find a downloaded CSV or compressed CSV file."""

    patterns = [
        f"{dataset_name}.csv.gz",
        f"{dataset_name}.csv",
        f"{dataset_name}*.csv.gz",
        f"{dataset_name}*.csv"
    ]

    for pattern in patterns:
        matches = list(city_folder.glob(pattern))

        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"Could not find {dataset_name} in {city_folder}"
    )


def load_city_data(spark, city_name, folder_name):
    """Load listings, calendar and reviews for a city."""

    city_folder = RAW_DIR / folder_name

    if not city_folder.exists():
        raise FileNotFoundError(
            f"City folder not found: {city_folder}"
        )

    print(f"\n{'=' * 50}")
    print(f"LOADING DATA: {city_name.upper()}")
    print(f"{'=' * 50}")

    datasets = {}

    for dataset_name in ["listings", "calendar", "reviews"]:

        file_path = find_dataset(city_folder, dataset_name)

        print(f"\nReading: {file_path.name}")

        df = (
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .option("mode", "PERMISSIVE")
            .csv(str(file_path))
        )

        datasets[dataset_name] = df

        print(f"Columns: {len(df.columns)}")

        print("\nSchema:")
        df.printSchema()

        print("\nFirst 5 records:")
        df.show(5, truncate=60)

    return datasets


def main():

    spark = create_spark_session()

    try:
        all_data = {}

        for city_name, folder_name in CITIES.items():

            all_data[city_name] = load_city_data(
                spark,
                city_name,
                folder_name
            )

        print("\nSUCCESS!")
        print("All six datasets were loaded successfully.")

    except Exception as error:
        print("\nDATA INGESTION FAILED!")
        print(error)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
